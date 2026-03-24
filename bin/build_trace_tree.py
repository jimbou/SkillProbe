from __future__ import annotations

import json
import hashlib
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ============================================================
# Utilities
# ============================================================

def stable_hash(obj: Any) -> str:
    s = json.dumps(obj, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def normalize_ws(text: Optional[str]) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text.strip())


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# ============================================================
# Event-level model
# ============================================================

@dataclass
class EventGraph:
    events: List[Dict[str, Any]]
    by_id: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    children: Dict[Optional[str], List[str]] = field(default_factory=dict)

    @staticmethod
    def from_jsonl(path: str | Path) -> "EventGraph":
        events = load_jsonl(path)
        graph = EventGraph(events=events)

        for e in events:
            if "id" in e:
                graph.by_id[e["id"]] = e

        for e in events:
            if "id" not in e:
                continue
            parent = e.get("parentId")
            graph.children.setdefault(parent, []).append(e["id"])

        return graph

    def get(self, eid: str) -> Dict[str, Any]:
        return self.by_id[eid]

    def get_children(self, eid: Optional[str]) -> List[Dict[str, Any]]:
        return [self.by_id[cid] for cid in self.children.get(eid, [])]


# ============================================================
# Canonical tool-step extracted from enriched.jsonl
# ============================================================

@dataclass
class ToolStep:
    execution_id: str
    tool_call_id: str
    user_message_id: Optional[str]
    assistant_before_id: str
    tool_result_id: str
    state_diff_id: Optional[str]
    assistant_after_id: Optional[str]

    provider: Optional[str]
    model: Optional[str]
    thinking_level: Optional[str]
    cwd: Optional[str]

    user_text: Optional[str]
    thought_before: Optional[str]
    action: Dict[str, Any]
    observation: Dict[str, Any]
    effects: Dict[str, Any]
    thought_after: Optional[str]
    final_text: Optional[str]

    timestamps: Dict[str, Optional[str]]


# ============================================================
# State / Transition graph
# ============================================================

@dataclass
class State:
    id: str
    prefix: List[Dict[str, Any]]
    executions: List[str] = field(default_factory=list)


@dataclass
class TransitionInstance:
    execution_id: str
    tool_call_id: str
    assistant_before_id: str
    tool_result_id: str
    state_diff_id: Optional[str]
    assistant_after_id: Optional[str]

    thought_before: Optional[str]
    reason_label: str
    guard_features: Dict[str, Any]
    observation: Dict[str, Any]
    effects: Dict[str, Any]
    thought_after: Optional[str]
    final_text: Optional[str]

    # Full raw trace preservation
    assistant_before_message_raw: Optional[Dict[str, Any]]
    assistant_after_message_raw: Optional[Dict[str, Any]]
    tool_result_message_raw: Optional[Dict[str, Any]]
    state_diff_raw: Optional[Dict[str, Any]]

    thinking_before_blocks: List[Dict[str, Any]]
    thinking_after_blocks: List[Dict[str, Any]]
    text_before_blocks: List[Dict[str, Any]]
    text_after_blocks: List[Dict[str, Any]]

    full_response_after: Optional[str]


@dataclass
class Transition:
    id: str
    source_state: str
    target_state: str
    action_schema: Dict[str, Any]
    representative_reason: str
    representative_guard: Dict[str, Any]
    instances: List[TransitionInstance] = field(default_factory=list)


@dataclass
class ExecutionRecord:
    id: str
    provider: Optional[str]
    model: Optional[str]
    thinking_level: Optional[str]
    cwd: Optional[str]
    prompt: Optional[str]
    visited_states: List[str] = field(default_factory=list)
    traversed_transitions: List[str] = field(default_factory=list)


@dataclass
class TraceTree:
    states: Dict[str, State] = field(default_factory=dict)
    transitions: Dict[str, Transition] = field(default_factory=dict)
    executions: Dict[str, ExecutionRecord] = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        def encode(obj):
            return asdict(obj)

        payload = {
            "states": {k: encode(v) for k, v in self.states.items()},
            "transitions": {k: encode(v) for k, v in self.transitions.items()},
            "executions": {k: encode(v) for k, v in self.executions.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


# ============================================================
# Extraction helpers
# ============================================================

def get_session_meta(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    meta = {
        "cwd": None,
        "provider": None,
        "model": None,
        "thinking_level": None,
    }
    for e in events:
        t = e.get("type")
        if t == "session":
            meta["cwd"] = e.get("cwd")
        elif t == "model_change":
            meta["provider"] = e.get("provider")
            meta["model"] = e.get("modelId")
        elif t == "thinking_level_change":
            meta["thinking_level"] = e.get("thinkingLevel")
    return meta


def message_role(event: Dict[str, Any]) -> Optional[str]:
    if event.get("type") != "message":
        return None
    return event.get("message", {}).get("role")


def get_text_blocks(event: Optional[Dict[str, Any]]) -> List[str]:
    if not event or event.get("type") != "message":
        return []
    out = []
    for c in event.get("message", {}).get("content", []):
        if c.get("type") == "text":
            out.append(c.get("text", ""))
    return out


def get_text(event: Optional[Dict[str, Any]]) -> Optional[str]:
    parts = get_text_blocks(event)
    text = "\n".join(parts).strip()
    return text or None


def get_thinking(event: Optional[Dict[str, Any]]) -> Optional[str]:
    if not event or event.get("type") != "message":
        return None
    out = []
    for c in event.get("message", {}).get("content", []):
        if c.get("type") == "thinking":
            out.append(c.get("thinking", ""))
    text = "\n".join(out).strip()
    return text or None

def get_content_blocks(event: Optional[Dict[str, Any]], block_type: str) -> List[Dict[str, Any]]:
    if not event or event.get("type") != "message":
        return []
    out = []
    for c in event.get("message", {}).get("content", []):
        if c.get("type") == block_type:
            out.append(c)
    return out


def get_all_thinking_blocks(event: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return get_content_blocks(event, "thinking")


def get_all_text_blocks(event: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return get_content_blocks(event, "text")

def get_toolcalls(event: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    if event.get("type") != "message":
        return out
    for c in event.get("message", {}).get("content", []):
        if c.get("type") == "toolCall":
            out.append({
                "id": c.get("id"),
                "name": c.get("name"),
                "arguments": c.get("arguments", {}),
            })
    return out


def find_user_ancestor(graph: EventGraph, assistant_before: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    cur = assistant_before
    while cur.get("parentId"):
        parent = graph.by_id.get(cur["parentId"])
        if not parent:
            return None
        if message_role(parent) == "user":
            return parent
        cur = parent
    return None


# ============================================================
# Reason / guard placeholders
# ============================================================

def distill_reason(thought_before: Optional[str], observation_text: Optional[str]) -> str:
    tb = normalize_ws(thought_before).lower()
    obs = normalize_ws(observation_text).lower()

    if "no such file" in obs or "cannot access" in obs or "doesn't exist" in tb:
        return "path_missing"
    if "grep" in tb or "similar" in tb or "spelled differently" in tb:
        return "recover_by_name_search"
    if "read the main readme" in tb:
        return "read_primary_documentation"
    if "explore" in tb or "list" in tb:
        return "inspect_repository"
    if "summarize" in tb:
        return "summarize_after_observation"
    return tb[:120] if tb else "unknown_reason"


def guard_features_for_step(
    user_text: Optional[str],
    thought_before: Optional[str],
    observation: Dict[str, Any],
    effects: Dict[str, Any],
) -> Dict[str, Any]:
    obs_text = normalize_ws(observation.get("rawText"))
    prompt = normalize_ws(user_text)
    thought = normalize_ws(thought_before)

    return {
        "prompt_mentions_abs_path": "/" in prompt,
        "observation_is_error": observation.get("isError", False),
        "obs_contains_not_found": "no such file" in obs_text.lower() or "cannot access" in obs_text.lower(),
        "thought_mentions_spelling_repair": "spelled differently" in thought.lower() or "similar" in thought.lower(),
        "files_added": effects.get("counts", {}).get("added", 0),
        "files_removed": effects.get("counts", {}).get("removed", 0),
        "files_modified": effects.get("counts", {}).get("modified", 0),
        "git_changed": effects.get("gitChanged", False),
        "env_changed": effects.get("envChanged", False),
    }


def guard_similarity(g1: Dict[str, Any], g2: Dict[str, Any]) -> float:
    keys = sorted(set(g1.keys()) | set(g2.keys()))
    if not keys:
        return 1.0
    matches = sum(1 for k in keys if g1.get(k) == g2.get(k))
    return matches / len(keys)


# ============================================================
# State abstraction
# ============================================================
from typing import Set

PATH_PATTERN = re.compile(
    r'(?P<path>'
    r'(?:/[A-Za-z0-9._~@%+=:,/-]+)'          # absolute path
    r'|(?:\./[A-Za-z0-9._~@%+=:,/-]+)'       # ./relative
    r'|(?:\.\./[A-Za-z0-9._~@%+=:,/-]+)'     # ../relative
    r')'
)

def replace_paths_in_string(
    text: str,
    path_slots: Dict[str, str],
    path_counter: List[int],
) -> str:
    def repl(match: re.Match) -> str:
        p = match.group("path")
        if p not in path_slots:
            path_slots[p] = f"PLACEHOLDER_{path_counter[0]}"
            path_counter[0] += 1
        return path_slots[p]

    return PATH_PATTERN.sub(repl, text)


def abstract_bash_command(
    command: str,
    path_slots: Dict[str, str],
    path_counter: List[int],
) -> Dict[str, Any]:
    replaced = replace_paths_in_string(command, path_slots, path_counter)
    return {
        "command_template": replaced
    }

def abstract_value(
    v: Any,
    generic_slots: Dict[str, str],
    generic_counter: List[int],
    path_slots: Dict[str, str],
    path_counter: List[int],
) -> Any:
    if isinstance(v, str):
        # For normal strings, keep them as-is unless they are path-like.
        if "/" in v or v.startswith("./") or v.startswith("../"):
            return replace_paths_in_string(v, path_slots, path_counter)
        return v

    if isinstance(v, dict):
        return {
            k: abstract_value(val, generic_slots, generic_counter, path_slots, path_counter)
            for k, val in v.items()
        }

    if isinstance(v, list):
        return [
            abstract_value(x, generic_slots, generic_counter, path_slots, path_counter)
            for x in v
        ]

    return v


def abstract_action(
    action: Dict[str, Any],
    generic_slots: Dict[str, str],
    generic_counter: List[int],
    path_slots: Dict[str, str],
    path_counter: List[int],
) -> Dict[str, Any]:
    tool_name = action["name"]
    arguments = action.get("arguments", {})

    if tool_name == "bash":
        command = arguments.get("command", "")
        return {
            "tool_type": "bash",
            "arg_schema": abstract_bash_command(command, path_slots, path_counter),
        }

    return {
        "tool_type": tool_name,
        "arg_schema": abstract_value(
            arguments,
            generic_slots,
            generic_counter,
            path_slots,
            path_counter,
        ),
    }


def abstract_prefix(actions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    generic_slots: Dict[str, str] = {}
    generic_counter = [1]

    path_slots: Dict[str, str] = {}
    path_counter = [1]

    return [
        abstract_action(a, generic_slots, generic_counter, path_slots, path_counter)
        for a in actions
    ]


def state_id_for_prefix(prefix: List[Dict[str, Any]]) -> str:
    return "state_" + stable_hash(prefix)


# ============================================================
# Canonical extraction from enriched.jsonl
# ============================================================

def extract_tool_steps(graph: EventGraph) -> List[ToolStep]:
    meta = get_session_meta(graph.events)
    steps: List[ToolStep] = []

    # build quick lookup from toolCallId -> assistant message that emitted it
    toolcall_owner: Dict[str, Dict[str, Any]] = {}
    for e in graph.events:
        if message_role(e) == "assistant":
            for tc in get_toolcalls(e):
                if tc["id"]:
                    toolcall_owner[tc["id"]] = e

    for e in graph.events:
        if message_role(e) != "toolResult":
            continue

        msg = e["message"]
        tool_call_id = msg.get("toolCallId")
        assistant_before = toolcall_owner.get(tool_call_id)
        if not assistant_before:
            continue

        user_ancestor = find_user_ancestor(graph, assistant_before)

        # optional state_diff child
        state_diff = None
        assistant_after = None

        children = graph.get_children(e["id"])
        for c in children:
            if c.get("type") == "state_diff" and c.get("toolCallId") == tool_call_id:
                state_diff = c
                break

        if state_diff:
            for c in graph.get_children(state_diff["id"]):
                if message_role(c) == "assistant":
                    assistant_after = c
                    break
        else:
            for c in children:
                if message_role(c) == "assistant":
                    assistant_after = c
                    break

        # find exact toolCall inside assistant_before
        action = None
        for tc in get_toolcalls(assistant_before):
            if tc["id"] == tool_call_id:
                action = tc
                break
        if not action:
            continue

        effects = {
            "effectSummary": None,
            "counts": {"added": 0, "removed": 0, "modified": 0},
            "filesAdded": [],
            "filesRemoved": [],
            "filesModified": [],
            "gitChanged": False,
            "envChanged": False,
        }

        if state_diff:
            effects = {
                "effectSummary": state_diff.get("summary"),
                "counts": state_diff.get("counts", {"added": 0, "removed": 0, "modified": 0}),
                "filesAdded": state_diff.get("filesAdded", []),
                "filesRemoved": state_diff.get("filesRemoved", []),
                "filesModified": state_diff.get("filesModified", []),
                "gitChanged": state_diff.get("gitChanged", False),
                "envChanged": state_diff.get("envChanged", False),
            }

        execution_id = "exec_" + stable_hash({
            "cwd": meta["cwd"],
            "provider": meta["provider"],
            "model": meta["model"],
            "first_user_id": user_ancestor["id"] if user_ancestor else None,
        })

        step = ToolStep(
            execution_id=execution_id,
            tool_call_id=tool_call_id,
            user_message_id=user_ancestor["id"] if user_ancestor else None,
            assistant_before_id=assistant_before["id"],
            tool_result_id=e["id"],
            state_diff_id=state_diff["id"] if state_diff else None,
            assistant_after_id=assistant_after["id"] if assistant_after else None,

            provider=meta["provider"],
            model=meta["model"],
            thinking_level=meta["thinking_level"],
            cwd=meta["cwd"],

            user_text=get_text(user_ancestor),
            thought_before=get_thinking(assistant_before),
            action=action,
            observation={
                "toolName": msg.get("toolName"),
                "isError": msg.get("isError", False),
                "rawText": get_text(e),
            },
            effects=effects,
            thought_after=get_thinking(assistant_after),
            final_text=get_text(assistant_after),

            timestamps={
                "user": user_ancestor.get("timestamp") if user_ancestor else None,
                "assistantToolCall": assistant_before.get("timestamp"),
                "toolResult": e.get("timestamp"),
                "stateDiff": state_diff.get("timestamp") if state_diff else None,
                "assistantFollowup": assistant_after.get("timestamp") if assistant_after else None,
            },
        )
        steps.append(step)

    return steps


# ============================================================
# Build TraceTree from canonical extracted steps
# ============================================================

def find_or_create_transition(
    tree: TraceTree,
    source_state: str,
    target_state: str,
    action_schema: Dict[str, Any],
    reason_label: str,
    guard: Dict[str, Any],
    epsilon: float = 0.8,
) -> str:
    candidates = [
        t for t in tree.transitions.values()
        if t.source_state == source_state
        and t.target_state == target_state
        and t.action_schema == action_schema
    ]

    for t in candidates:
        if guard_similarity(t.representative_guard, guard) >= epsilon:
            return t.id

    tid = "trans_" + stable_hash({
        "src": source_state,
        "dst": target_state,
        "action": action_schema,
        "reason": reason_label,
    })
    tree.transitions[tid] = Transition(
        id=tid,
        source_state=source_state,
        target_state=target_state,
        action_schema=action_schema,
        representative_reason=reason_label,
        representative_guard=guard,
        instances=[],
    )
    return tid


def build_trace_tree_from_enriched_jsonl(path: str | Path) -> TraceTree:
    graph = EventGraph.from_jsonl(path)
    steps = extract_tool_steps(graph)

    # group by execution
    steps_by_exec: Dict[str, List[ToolStep]] = {}
    for s in steps:
        steps_by_exec.setdefault(s.execution_id, []).append(s)

    # preserve session order
    event_index = {e["id"]: i for i, e in enumerate(graph.events) if "id" in e}
    for exec_id in steps_by_exec:
        steps_by_exec[exec_id].sort(key=lambda s: event_index.get(s.tool_result_id, 10**9))

    tree = TraceTree()

    for exec_id, exec_steps in steps_by_exec.items():
        first = exec_steps[0]
        execution = ExecutionRecord(
            id=exec_id,
            provider=first.provider,
            model=first.model,
            thinking_level=first.thinking_level,
            cwd=first.cwd,
            prompt=first.user_text,
        )
        tree.executions[exec_id] = execution

        concrete_actions: List[Dict[str, Any]] = []

        # root state = empty prefix
        prefix = abstract_prefix(concrete_actions)
        sid = state_id_for_prefix(prefix)
        tree.states.setdefault(sid, State(id=sid, prefix=prefix))
        tree.states[sid].executions.append(exec_id)
        execution.visited_states.append(sid)

        current_state = sid

        for step in exec_steps:
            concrete_actions.append(step.action)

            next_prefix = abstract_prefix(concrete_actions)
            next_sid = state_id_for_prefix(next_prefix)
            tree.states.setdefault(next_sid, State(id=next_sid, prefix=next_prefix))
            tree.states[next_sid].executions.append(exec_id)

            reason = distill_reason(step.thought_before, step.observation["rawText"])
            guard = guard_features_for_step(
                user_text=step.user_text or execution.prompt,
                thought_before=step.thought_before,
                observation=step.observation,
                effects=step.effects,
            )

            action_schema = abstract_action(step.action, {}, [1], {}, [1])

            tid = find_or_create_transition(
                tree=tree,
                source_state=current_state,
                target_state=next_sid,
                action_schema=action_schema,
                reason_label=reason,
                guard=guard,
            )

            tree.transitions[tid].instances.append(
                TransitionInstance(
                    execution_id=exec_id,
                    tool_call_id=step.tool_call_id,
                    assistant_before_id=step.assistant_before_id,
                    tool_result_id=step.tool_result_id,
                    state_diff_id=step.state_diff_id,
                    assistant_after_id=step.assistant_after_id,

                    thought_before=step.thought_before,
                    reason_label=reason,
                    guard_features=guard,
                    observation=step.observation,
                    effects=step.effects,
                    thought_after=step.thought_after,
                    final_text=step.final_text,

                    assistant_before_message_raw=graph.by_id.get(step.assistant_before_id),
                    assistant_after_message_raw=graph.by_id.get(step.assistant_after_id) if step.assistant_after_id else None,
                    tool_result_message_raw=graph.by_id.get(step.tool_result_id),
                    state_diff_raw=graph.by_id.get(step.state_diff_id) if step.state_diff_id else None,

                    thinking_before_blocks=get_all_thinking_blocks(graph.by_id.get(step.assistant_before_id)),
                    thinking_after_blocks=get_all_thinking_blocks(graph.by_id.get(step.assistant_after_id)) if step.assistant_after_id else [],
                    text_before_blocks=get_all_text_blocks(graph.by_id.get(step.assistant_before_id)),
                    text_after_blocks=get_all_text_blocks(graph.by_id.get(step.assistant_after_id)) if step.assistant_after_id else [],

                    full_response_after=get_text(graph.by_id.get(step.assistant_after_id)) if step.assistant_after_id else None,
                )
            )

            execution.traversed_transitions.append(tid)
            execution.visited_states.append(next_sid)
            current_state = next_sid

    return tree


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("enriched_jsonl", help="Path to raw.enriched.jsonl")
    parser.add_argument("--out", help="Output trace tree JSON path")
    args = parser.parse_args()

    tree = build_trace_tree_from_enriched_jsonl(args.enriched_jsonl)

    out = args.out or str(Path(args.enriched_jsonl).with_suffix(".trace_tree.json"))
    tree.save(out)

    print(out)
    print(f"states={len(tree.states)} transitions={len(tree.transitions)} executions={len(tree.executions)}")