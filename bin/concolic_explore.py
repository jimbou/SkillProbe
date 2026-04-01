"""Concolic exploration of agent trace trees.

Implements the SkillProbe concolic exploration loop:
1. Score states to select exploration targets
2. Hypothesize new transitions (negate/mutate/cross-pollinate/synthesize)
3. Collect path constraints (reasoning chain)
4. Generate mutated test cases (prompt + NL env → setup script)
5. Execute and merge results into the tree

Usage:
    python bin/concolic_explore.py \\
        --trace-tree ./trace_tree.json \\
        --store-dir ./test_cases \\
        --skill ~/.pi/agent/skills/my-skill \\
        --max-iterations 20
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_trace_tree import (
    TraceTree, State, Transition, TransitionInstance, ExecutionRecord,
    build_trace_tree_from_enriched_jsonl, stable_hash, guard_similarity,
)
from test_store import TestCaseStore, TestCaseRecord
from llm_client import chat_completion_json, chat_completion
from prompts import (
    guard_negation_prompt, guard_mutation_prompt,
    guard_cross_pollination_prompt, guard_synthesis_prompt,
    test_mutation_prompt, setup_script_generation_prompt,
    precondition_derivation_prompt, precondition_validation_prompt,
)
from verify_execution import (
    load_or_derive_contracts, derive_success_criteria,
    verify_execution, SuccessCriteria, VerificationResult,
)


# ============================================================
# Data structures
# ============================================================

@dataclass
class ScoredState:
    state_id: str
    score: float
    breakdown: Dict[str, float] = field(default_factory=dict)


@dataclass
class TransitionHypothesis:
    source_state: str
    strategy: str                              # "negate"|"mutate"|"cross_pollinate"|"synthesize"
    base_transition_id: Optional[str]          # transition being negated/mutated
    hypothesized_guard: Dict[str, Any]         # new guard characteristics
    hypothesized_prompt_chars: List[str] = field(default_factory=list)
    hypothesized_env_chars: List[str] = field(default_factory=list)
    explanation: str = ""


@dataclass
class PathConstraint:
    transition_id: str
    guard: Dict[str, Any]
    reasoning: str                             # thought_before for this transition
    polarity: str                              # "satisfy" | "violate"


@dataclass
class ExplorationHistory:
    iterations: List[Dict[str, Any]] = field(default_factory=list)
    negated_transitions: Set[str] = field(default_factory=set)
    mutated_transitions: Dict[str, int] = field(default_factory=dict)
    recent_new_states: List[str] = field(default_factory=list)

    def record_iteration(self, data: Dict[str, Any]):
        self.iterations.append(data)

    def save(self, path: str):
        payload = {
            "iterations": self.iterations,
            "negated_transitions": list(self.negated_transitions),
            "mutated_transitions": self.mutated_transitions,
            "recent_new_states": self.recent_new_states,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @staticmethod
    def load(path: str) -> "ExplorationHistory":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        h = ExplorationHistory()
        h.iterations = data.get("iterations", [])
        h.negated_transitions = set(data.get("negated_transitions", []))
        h.mutated_transitions = data.get("mutated_transitions", {})
        h.recent_new_states = data.get("recent_new_states", [])
        return h


# ============================================================
# Default weights
# ============================================================

DEFAULT_WEIGHTS = {
    "fan": 3.0,
    "visit": 2.0,
    "depth": 1.0,
    "error": 2.0,
    "fresh": 1.5,
    "diversity": 1.0,
}


# ============================================================
# State scoring
# ============================================================

def _outgoing_transitions(tree: TraceTree, state_id: str) -> List[Transition]:
    return [t for t in tree.transitions.values() if t.source_state == state_id]


def _error_proximity(tree: TraceTree, state_id: str) -> float:
    outgoing = _outgoing_transitions(tree, state_id)
    if not outgoing:
        return 0.0
    error_count = 0
    for t in outgoing:
        guard = t.representative_guard
        if guard.get("observation_is_error", False):
            error_count += 1
            continue
        env_chars = guard.get("_environment_characteristics", [])
        if any("error" in c.lower() or "fail" in c.lower() for c in env_chars):
            error_count += 1
            continue
        # Check instances for errors
        for inst in t.instances:
            if inst.observation.get("isError", False):
                error_count += 1
                break
    return error_count / len(outgoing)


def _guard_gap(tree: TraceTree, state_id: str) -> float:
    outgoing = _outgoing_transitions(tree, state_id)
    if not outgoing:
        return 1.0  # no outgoing = maximum gap (unexplored)
    # Count distinct guard clusters by comparing guards pairwise
    clusters = []
    for t in outgoing:
        merged = False
        for cluster in clusters:
            if guard_similarity(t.representative_guard, cluster[0].representative_guard) >= 0.8:
                cluster.append(t)
                merged = True
                break
        if not merged:
            clusters.append([t])
    return 1.0 - (len(clusters) / (len(outgoing) + 1))


def score_states(
    tree: TraceTree,
    weights: Dict[str, float] = DEFAULT_WEIGHTS,
    recent_state_ids: Optional[Set[str]] = None,
) -> List[ScoredState]:
    """Score all states and return sorted descending by score."""
    if recent_state_ids is None:
        recent_state_ids = set()

    scored = []
    for sid, state in tree.states.items():
        fan_out = len(_outgoing_transitions(tree, sid))
        visit_count = len(state.executions)
        depth = len(state.prefix)
        error_prox = _error_proximity(tree, sid)
        fresh = 1.0 if sid in recent_state_ids else 0.0
        gap = _guard_gap(tree, sid)

        breakdown = {
            "fan": weights["fan"] / (1 + fan_out),
            "visit": weights["visit"] / (1 + visit_count),
            "depth": weights["depth"] / (1 + depth),
            "error": weights["error"] * error_prox,
            "fresh": weights["fresh"] * fresh,
            "diversity": weights["diversity"] * gap,
        }
        total = sum(breakdown.values())
        scored.append(ScoredState(state_id=sid, score=total, breakdown=breakdown))

    scored.sort(key=lambda s: s.score, reverse=True)
    return scored


def select_state(
    scored: List[ScoredState],
    top_k: int = 5,
    strategy: str = "weighted",
) -> str:
    if not scored:
        raise ValueError("No states to select from")

    if strategy == "random":
        return random.choice(scored).state_id

    if strategy == "greedy":
        return scored[0].state_id

    # weighted random from top-k
    candidates = scored[:min(top_k, len(scored))]
    total = sum(s.score for s in candidates)
    if total <= 0:
        return random.choice(candidates).state_id
    r = random.uniform(0, total)
    cumulative = 0.0
    for s in candidates:
        cumulative += s.score
        if cumulative >= r:
            return s.state_id
    return candidates[-1].state_id


# ============================================================
# Transition hypothesis generation
# ============================================================

def _transition_to_dict(t: Transition) -> Dict[str, Any]:
    """Convert a Transition to a dict for prompt formatting."""
    return {
        "representative_reason": t.representative_reason,
        "representative_guard": t.representative_guard,
        "action_schema": t.action_schema,
    }


def negate_guard(
    tree: TraceTree,
    state: State,
    transition: Transition,
    existing_outgoing: List[Transition],
) -> Optional[TransitionHypothesis]:
    """Negate an existing transition's guard via LLM."""
    messages = guard_negation_prompt(
        state_prefix=state.prefix,
        transition=_transition_to_dict(transition),
        existing_outgoing=[_transition_to_dict(t) for t in existing_outgoing if t.id != transition.id],
    )
    try:
        result = chat_completion_json(messages)
        guard = dict(result.get("negated_test_features", {}))
        guard["_prompt_characteristics"] = result.get("negated_prompt_characteristics", [])
        guard["_environment_characteristics"] = result.get("negated_environment_characteristics", [])
        guard["_combined_explanation"] = result.get("explanation", "")

        return TransitionHypothesis(
            source_state=state.id,
            strategy="negate",
            base_transition_id=transition.id,
            hypothesized_guard=guard,
            hypothesized_prompt_chars=result.get("negated_prompt_characteristics", []),
            hypothesized_env_chars=result.get("negated_environment_characteristics", []),
            explanation=result.get("explanation", ""),
        )
    except Exception as e:
        print(f"  [negate] LLM call failed: {e}")
        return None


def mutate_guard(
    tree: TraceTree,
    state: State,
    transition: Transition,
    mutation_target: str = "auto",
) -> Optional[TransitionHypothesis]:
    """Mutate one characteristic of a transition's guard via LLM."""
    messages = guard_mutation_prompt(
        state_prefix=state.prefix,
        transition=_transition_to_dict(transition),
        mutation_target=mutation_target,
    )
    try:
        result = chat_completion_json(messages)
        guard = dict(result.get("mutated_test_features", {}))
        guard["_prompt_characteristics"] = result.get("mutated_prompt_characteristics", [])
        guard["_environment_characteristics"] = result.get("mutated_environment_characteristics", [])
        guard["_combined_explanation"] = result.get("explanation", "")

        return TransitionHypothesis(
            source_state=state.id,
            strategy="mutate",
            base_transition_id=transition.id,
            hypothesized_guard=guard,
            hypothesized_prompt_chars=result.get("mutated_prompt_characteristics", []),
            hypothesized_env_chars=result.get("mutated_environment_characteristics", []),
            explanation=result.get("explanation", ""),
        )
    except Exception as e:
        print(f"  [mutate] LLM call failed: {e}")
        return None


def cross_pollinate_guard(
    tree: TraceTree,
    state: State,
    existing_outgoing: List[Transition],
) -> Optional[TransitionHypothesis]:
    """Find a guard from another state and adapt it to the current state."""
    # Find candidate donor guards from other states
    existing_guard_reasons = {t.representative_reason for t in existing_outgoing}
    candidates = []
    for t in tree.transitions.values():
        if t.source_state == state.id:
            continue
        if t.representative_reason in existing_guard_reasons:
            continue
        candidates.append(t)

    if not candidates:
        return None

    # Pick a random donor
    donor = random.choice(candidates)
    donor_state = tree.states.get(donor.source_state)
    if not donor_state:
        return None

    messages = guard_cross_pollination_prompt(
        target_state_prefix=state.prefix,
        target_existing_guards=[t.representative_guard for t in existing_outgoing],
        donor_guard=donor.representative_guard,
        donor_state_prefix=donor_state.prefix,
    )
    try:
        result = chat_completion_json(messages)
        if not result.get("applicable", False):
            return None

        guard = dict(result.get("adapted_test_features", {}))
        guard["_prompt_characteristics"] = result.get("adapted_prompt_characteristics", [])
        guard["_environment_characteristics"] = result.get("adapted_environment_characteristics", [])
        guard["_combined_explanation"] = result.get("explanation", "")

        return TransitionHypothesis(
            source_state=state.id,
            strategy="cross_pollinate",
            base_transition_id=donor.id,
            hypothesized_guard=guard,
            hypothesized_prompt_chars=result.get("adapted_prompt_characteristics", []),
            hypothesized_env_chars=result.get("adapted_environment_characteristics", []),
            explanation=result.get("explanation", ""),
        )
    except Exception as e:
        print(f"  [cross_pollinate] LLM call failed: {e}")
        return None


def synthesize_hypotheses(
    tree: TraceTree,
    state: State,
    existing_outgoing: List[Transition],
) -> List[TransitionHypothesis]:
    """Generate entirely new hypotheses via LLM."""
    messages = guard_synthesis_prompt(
        state_prefix=state.prefix,
        existing_transitions=[_transition_to_dict(t) for t in existing_outgoing],
    )
    try:
        result = chat_completion_json(messages)
        hypotheses = []
        for h in result.get("hypotheses", []):
            guard = dict(h.get("test_features", {}))
            guard["_prompt_characteristics"] = h.get("prompt_characteristics", [])
            guard["_environment_characteristics"] = h.get("environment_characteristics", [])
            guard["_combined_explanation"] = h.get("explanation", "")

            hypotheses.append(TransitionHypothesis(
                source_state=state.id,
                strategy="synthesize",
                base_transition_id=None,
                hypothesized_guard=guard,
                hypothesized_prompt_chars=h.get("prompt_characteristics", []),
                hypothesized_env_chars=h.get("environment_characteristics", []),
                explanation=h.get("explanation", ""),
            ))
        return hypotheses
    except Exception as e:
        print(f"  [synthesize] LLM call failed: {e}")
        return []


def generate_hypotheses(
    tree: TraceTree,
    state_id: str,
    history: ExplorationHistory,
    max_hypotheses: int = 3,
    strategy: str = "auto",
) -> List[TransitionHypothesis]:
    """Generate candidate transition hypotheses for a state."""
    state = tree.states[state_id]
    outgoing = _outgoing_transitions(tree, state_id)
    hypotheses: List[TransitionHypothesis] = []

    if strategy == "random":
        # Ablation baseline: random mutation of a random outgoing transition
        if outgoing:
            t = random.choice(outgoing)
            h = mutate_guard(tree, state, t, "auto")
            if h:
                hypotheses.append(h)
        else:
            hypotheses.extend(synthesize_hypotheses(tree, state, []))
        return hypotheses[:max_hypotheses]

    if strategy == "negate" and outgoing:
        for t in outgoing:
            if t.id not in history.negated_transitions:
                h = negate_guard(tree, state, t, outgoing)
                if h:
                    hypotheses.append(h)
                    history.negated_transitions.add(t.id)
                if len(hypotheses) >= max_hypotheses:
                    return hypotheses
        return hypotheses

    if strategy == "mutate" and outgoing:
        for t in outgoing:
            h = mutate_guard(tree, state, t, "auto")
            if h:
                hypotheses.append(h)
            if len(hypotheses) >= max_hypotheses:
                return hypotheses
        return hypotheses

    if strategy == "cross_pollinate":
        h = cross_pollinate_guard(tree, state, outgoing)
        if h:
            hypotheses.append(h)
        return hypotheses

    if strategy == "synthesize":
        return synthesize_hypotheses(tree, state, outgoing)[:max_hypotheses]

    # auto strategy: try in priority order
    # 1. Negate un-negated outgoing transitions (fewest instances first)
    un_negated = [t for t in outgoing if t.id not in history.negated_transitions]
    un_negated.sort(key=lambda t: len(t.instances))
    for t in un_negated:
        if len(hypotheses) >= max_hypotheses:
            return hypotheses
        h = negate_guard(tree, state, t, outgoing)
        if h:
            hypotheses.append(h)
            history.negated_transitions.add(t.id)

    # 2. Mutate the least-mutated outgoing transition
    if len(hypotheses) < max_hypotheses and outgoing:
        least_mutated = min(outgoing, key=lambda t: history.mutated_transitions.get(t.id, 0))
        mutation_count = history.mutated_transitions.get(least_mutated.id, 0)
        if mutation_count < 3:  # cap mutations per transition
            h = mutate_guard(tree, state, least_mutated, "auto")
            if h:
                hypotheses.append(h)
                history.mutated_transitions[least_mutated.id] = mutation_count + 1

    # 3. Cross-pollinate
    if len(hypotheses) < max_hypotheses:
        h = cross_pollinate_guard(tree, state, outgoing)
        if h:
            hypotheses.append(h)

    # 4. Synthesize
    if len(hypotheses) < max_hypotheses:
        synth = synthesize_hypotheses(tree, state, outgoing)
        remaining = max_hypotheses - len(hypotheses)
        hypotheses.extend(synth[:remaining])

    return hypotheses[:max_hypotheses]


# ============================================================
# Path constraint accumulation
# ============================================================

def collect_path_constraints(
    tree: TraceTree,
    target_state_id: str,
    execution_id: str,
    hypothesis: TransitionHypothesis,
) -> List[PathConstraint]:
    """Collect guard constraints along the path from root to target_state.

    Uses the execution's traversed_transitions to trace the path.
    """
    execution = tree.executions[execution_id]
    constraints: List[PathConstraint] = []

    # Walk the execution's transitions until we reach the target state
    for tid in execution.traversed_transitions:
        t = tree.transitions.get(tid)
        if not t:
            continue

        # Find the instance for this execution
        reasoning = ""
        for inst in t.instances:
            if inst.execution_id == execution_id:
                reasoning = inst.thought_before or ""
                break

        constraints.append(PathConstraint(
            transition_id=tid,
            guard=t.representative_guard,
            reasoning=reasoning,
            polarity="satisfy",
        ))

        if t.target_state == target_state_id:
            break

    # Add the hypothesis guard as satisfy
    constraints.append(PathConstraint(
        transition_id="hypothesis",
        guard=hypothesis.hypothesized_guard,
        reasoning=hypothesis.explanation,
        polarity="satisfy",
    ))

    # Add the base transition guard as violate (if negating/mutating)
    if hypothesis.base_transition_id and hypothesis.base_transition_id in tree.transitions:
        base_t = tree.transitions[hypothesis.base_transition_id]
        constraints.append(PathConstraint(
            transition_id=hypothesis.base_transition_id,
            guard=base_t.representative_guard,
            reasoning=base_t.representative_reason,
            polarity="violate",
        ))

    return constraints


def build_path_reasoning(
    tree: TraceTree,
    target_state_id: str,
    execution_id: str,
) -> List[Dict[str, Any]]:
    """Build the ordered reasoning chain from root to target_state."""
    execution = tree.executions[execution_id]
    reasoning_chain = []
    step_num = 0

    for tid in execution.traversed_transitions:
        t = tree.transitions.get(tid)
        if not t:
            continue
        step_num += 1

        # Find reasoning for this execution's instance
        thought = ""
        for inst in t.instances:
            if inst.execution_id == execution_id:
                thought = inst.thought_before or ""
                break

        guard = t.representative_guard
        guard_summary = guard.get("_combined_explanation", t.representative_reason)

        tool_type = t.action_schema.get("tool_type", "unknown")
        arg_schema = t.action_schema.get("arg_schema", {})
        if tool_type == "bash":
            action_str = f"bash({arg_schema.get('command_template', '')[:80]})"
        else:
            action_str = f"{tool_type}(...)"

        reasoning_chain.append({
            "step": step_num,
            "reasoning": thought,
            "action": action_str,
            "guard_summary": guard_summary,
        })

        if t.target_state == target_state_id:
            break

    return reasoning_chain


# ============================================================
# Test case generation (two-phase)
# ============================================================

def generate_mutated_test(
    donor_tc: TestCaseRecord,
    path_reasoning: List[Dict[str, Any]],
    hypothesis: TransitionHypothesis,
    base_transition: Optional[Transition],
    preconditions: Optional[str] = None,
) -> Tuple[str, str]:
    """Phase 1: Generate new (prompt, NL env description) via LLM.

    If preconditions are provided, they are injected into the prompt so the LLM
    generates tests that respect them from the start.

    Returns (new_prompt, new_env_description).
    """
    base_t_dict = {}
    if base_transition:
        base_t_dict = _transition_to_dict(base_transition)

    messages = test_mutation_prompt(
        donor_prompt=donor_tc.prompt,
        donor_env_description=donor_tc.env_description,
        path_reasoning=path_reasoning,
        hypothesis_guard=hypothesis.hypothesized_guard,
        hypothesis_explanation=hypothesis.explanation,
        base_transition=base_t_dict,
        preconditions=preconditions,
    )

    result = chat_completion_json(messages)
    new_prompt = result.get("prompt", donor_tc.prompt)
    new_env = result.get("env_description", donor_tc.env_description)
    reasoning = result.get("reasoning", "")
    confidence = result.get("confidence", 0.0)

    print(f"  [test_mutation] confidence={confidence:.2f}: {reasoning[:120]}")
    return new_prompt, new_env


def generate_setup_script(
    env_description: str,
    base_setup: Optional[str] = None,
) -> str:
    """Phase 2: Generate bash setup script from NL environment description."""
    messages = setup_script_generation_prompt(env_description, base_setup)

    # This prompt returns raw text, not JSON
    result = chat_completion(messages)
    script = result.strip()

    # Ensure it starts with shebang
    if not script.startswith("#!/"):
        script = "#!/bin/bash\nset -e\n\n" + script

    return script


# ============================================================
# Skill preconditions
# ============================================================

PRECONDITIONS_FILENAME = "preconditions.md"


def _find_skill_doc(skill_path: str) -> Optional[str]:
    """Find and read the skill's SKILL.md documentation."""
    skill_dir = Path(skill_path)
    for name in ["SKILL.md", "skill.md", "README.md"]:
        doc_path = skill_dir / name
        if doc_path.exists():
            return doc_path.read_text(encoding="utf-8")
    return None


def _preconditions_path(skill_path: str) -> Path:
    return Path(skill_path) / PRECONDITIONS_FILENAME


def load_or_derive_preconditions(skill_path: str) -> str:
    """Load existing preconditions or derive them from the skill documentation.

    Stores the result as preconditions.md next to the skill's SKILL.md.
    Returns the preconditions as a string (the content of preconditions.md).
    """
    prec_path = _preconditions_path(skill_path)

    # Check if preconditions already exist
    if prec_path.exists():
        content = prec_path.read_text(encoding="utf-8")
        if content.strip():
            print(f"  [preconditions] Loaded from {prec_path}")
            return content

    # Derive from skill documentation
    skill_doc = _find_skill_doc(skill_path)
    if not skill_doc:
        print(f"  [preconditions] No skill documentation found in {skill_path}, skipping")
        return ""

    print(f"  [preconditions] Deriving from skill documentation...")
    messages = precondition_derivation_prompt(skill_doc)
    try:
        result = chat_completion_json(messages)
    except Exception as e:
        print(f"  [preconditions] LLM call failed: {e}")
        return ""

    # Format as readable markdown
    lines = ["# Skill Preconditions\n"]
    summary = result.get("summary", "")
    if summary:
        lines.append(f"{summary}\n")

    preconditions = result.get("preconditions", [])
    for p in preconditions:
        severity = p.get("severity", "warning").upper()
        category = p.get("category", "general")
        desc = p.get("description", "")
        pid = p.get("id", "")
        lines.append(f"- **[{severity}]** ({category}) `{pid}`: {desc}")

    content = "\n".join(lines) + "\n"

    # Save
    prec_path.write_text(content, encoding="utf-8")
    print(f"  [preconditions] Saved {len(preconditions)} preconditions to {prec_path}")

    return content


def validate_test_preconditions(
    preconditions: str,
    prompt: str,
    env_description: str,
) -> Tuple[bool, List[Dict[str, Any]], str]:
    """Validate a generated test case against skill preconditions.

    Returns (is_valid, violations, summary).
    is_valid is False only if a critical precondition is violated.
    """
    if not preconditions.strip():
        return True, [], "No preconditions to check"

    messages = precondition_validation_prompt(preconditions, prompt, env_description)
    try:
        result = chat_completion_json(messages)
        is_valid = result.get("valid", True)
        violations = result.get("violations", [])
        summary = result.get("summary", "")
        return is_valid, violations, summary
    except Exception as e:
        print(f"  [validate] LLM call failed: {e}")
        return True, [], "Validation skipped (LLM error)"


# ============================================================
# Test execution (with in-container verification)
# ============================================================

def execute_test_case(
    setup_script_path: str,
    prompt: str,
    skill_path: str,
    output_dir: str,
    model: str = "closeai/glm-5",
    image: str = "pi-trace:latest",
    skill_cmd: Optional[str] = None,
) -> bool:
    """Run a test case via run-test-case.sh. Returns True on success."""
    script = str(Path(__file__).resolve().parent / "run-test-case.sh")
    cmd = [
        script,
        "--setup-script", setup_script_path,
        "--prompt", prompt,
        "--skill", skill_path,
        "--output-dir", output_dir,
        "--model", model,
        "--image", image,
    ]
    if skill_cmd:
        cmd.extend(["--skill-cmd", skill_cmd])

    print(f"  [execute] Running test case...")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if result.returncode != 0:
            print(f"  [execute] Failed (rc={result.returncode}): {result.stderr[:200]}")
            return False
        print(f"  [execute] Success")
        return True
    except subprocess.TimeoutExpired:
        print(f"  [execute] Timeout (10 min)")
        return False
    except Exception as e:
        print(f"  [execute] Error: {e}")
        return False


def execute_and_verify(
    setup_script_path: str,
    prompt: str,
    env_description: str,
    skill_path: str,
    output_dir: str,
    model: str = "closeai/glm-5",
    image: str = "pi-trace:latest",
    skill_cmd: Optional[str] = None,
    criteria: Optional[SuccessCriteria] = None,
) -> Tuple[bool, Optional[VerificationResult]]:
    """Run a test case and verify the execution in the same Docker container.

    Instead of using --rm, keeps the container alive for verification checks,
    then cleans up.

    Returns (execution_succeeded, verification_result).
    """
    import time

    container_name = f"pi-verify-{int(time.time())}-{os.getpid()}"

    # Derive success criteria before execution if not provided
    if criteria is None:
        try:
            criteria = derive_success_criteria(skill_path, prompt, env_description)
        except Exception as e:
            print(f"  [criteria] Failed to derive: {e}")
            criteria = None

    # Build the inner command (same as run-test-case.sh but we control the container)
    trace_args = f"--print --model {model} --skill /skill"
    if skill_cmd:
        trace_args += f" --skill-cmd '{skill_cmd}'"
        if prompt:
            trace_args += f" -- '{prompt}'"
    else:
        trace_args += f" -- '{prompt}'"

    inner_cmd = (
        "set -e"
        "; echo '=== Setting up environment ==='"
        "; bash /test/setup.sh"
        "; echo '=== Running pi-trace-run ==='"
        f"; pi-trace-run {trace_args}"
        "; echo '=== Copying results ==='"
        "; cp -r /home/agent/.pi/agent/.pi-traces/runs/* /output/ 2>/dev/null || true"
    )

    os.makedirs(output_dir, exist_ok=True)

    # Run container WITHOUT --rm so we can exec checks after
    docker_cmd = [
        "docker", "run",
        "--name", container_name,
        "-e", f"CLOSE_API_KEY={os.environ.get('CLOSE_API_KEY', '')}",
        "-v", f"{os.path.realpath(setup_script_path)}:/test/setup.sh:ro",
        "-v", f"{os.path.realpath(skill_path)}:/skill:ro",
        "-v", f"{os.path.expanduser('~/.pi/agent/models.json')}:/home/agent/.pi/agent/models.json:ro",
        "-v", f"{os.path.expanduser('~/.pi/agent/auth.json')}:/home/agent/.pi/agent/auth.json:ro",
        "-v", f"{os.path.expanduser('~/.pi/agent/settings.json')}:/home/agent/.pi/agent/settings.json:ro",
        "-v", f"{os.path.realpath(output_dir)}:/output",
        image,
        "-c", inner_cmd,
    ]

    print(f"  [execute] Running test case (container={container_name})...")
    exec_success = False
    verification = None

    try:
        result = subprocess.run(docker_cmd, capture_output=True, text=True, timeout=600)
        exec_success = result.returncode == 0

        if not exec_success:
            print(f"  [execute] Failed (rc={result.returncode}): {result.stderr[:200]}")
        else:
            print(f"  [execute] Success")

        # Run verification checks in the container (even if execution had issues)
        if criteria and criteria.executable_checks:
            print(f"  [verify] Running {len(criteria.executable_checks)} checks in container...")
            from verify_execution import run_checks_in_container, judge_execution
            check_results = run_checks_in_container(criteria.executable_checks, container_name)

            # Collect effects from output
            effects = _collect_effects_from_output(output_dir)

            # Get agent output
            agent_output = None
            stdout_path = Path(output_dir)
            for p in stdout_path.rglob("pi.stdout.txt"):
                agent_output = p.read_text(encoding="utf-8")[:2000]
                break

            verification = judge_execution(criteria, effects, check_results, agent_output)
        elif criteria:
            # No executable checks, do LLM-only judgment
            effects = _collect_effects_from_output(output_dir)
            agent_output = None
            for p in Path(output_dir).rglob("pi.stdout.txt"):
                agent_output = p.read_text(encoding="utf-8")[:2000]
                break
            from verify_execution import judge_execution
            verification = judge_execution(criteria, effects, [], agent_output)

    except subprocess.TimeoutExpired:
        print(f"  [execute] Timeout (10 min)")
    except Exception as e:
        print(f"  [execute] Error: {e}")
    finally:
        # Clean up the container
        subprocess.run(["docker", "rm", "-f", container_name],
                       capture_output=True, timeout=30)

    return exec_success, verification


def _collect_effects_from_output(output_dir: str) -> Dict[str, Any]:
    """Collect execution effects from run output directory."""
    effects: Dict[str, Any] = {
        "counts": {"added": 0, "removed": 0, "modified": 0},
        "filesAdded": [], "filesRemoved": [], "filesModified": [],
        "gitChanged": False,
    }
    for p in Path(output_dir).rglob("raw.enriched.steps.json"):
        try:
            with open(p, "r", encoding="utf-8") as f:
                steps = json.load(f)
            for step in steps:
                se = step.get("effects", {})
                for key in ["filesAdded", "filesRemoved", "filesModified"]:
                    effects[key].extend(se.get(key, []))
                sc = se.get("counts", {})
                effects["counts"]["added"] += sc.get("added", 0)
                effects["counts"]["removed"] += sc.get("removed", 0)
                effects["counts"]["modified"] += sc.get("modified", 0)
                if se.get("gitChanged"):
                    effects["gitChanged"] = True
        except Exception:
            pass
        break
    return effects


# ============================================================
# Select donor test case
# ============================================================

def select_donor_test(
    store: TestCaseStore,
    tree: TraceTree,
    state_id: str,
) -> Optional[TestCaseRecord]:
    """Select the best donor test case that reached the target state.

    Prefers test cases with shortest path to the target state.
    """
    candidates = store.find_by_state(state_id)
    if not candidates:
        return None

    # Prefer the one with the shortest path to the target state
    def path_length(tc: TestCaseRecord) -> int:
        if not tc.visited_states:
            return 999
        try:
            return tc.visited_states.index(state_id)
        except ValueError:
            return 999

    candidates.sort(key=path_length)
    return candidates[0]


# ============================================================
# Main exploration loop
# ============================================================

def run_exploration_loop(
    tree: TraceTree,
    store: TestCaseStore,
    skill_path: str,
    trace_tree_path: str,
    output_dir: str,
    max_iterations: int = 50,
    top_k: int = 5,
    max_hypotheses: int = 3,
    state_selection: str = "weighted",
    hypothesis_strategy: str = "auto",
    weights: Dict[str, float] = DEFAULT_WEIGHTS,
    model: str = "closeai/glm-5",
    image: str = "pi-trace:latest",
    skill_cmd: Optional[str] = None,
    history: Optional[ExplorationHistory] = None,
    freshness_window: int = 10,
) -> Tuple[TraceTree, ExplorationHistory]:
    """Main concolic exploration loop."""
    if history is None:
        history = ExplorationHistory()

    history_path = os.path.join(output_dir, "exploration_history.json")
    os.makedirs(output_dir, exist_ok=True)

    # Load or derive skill preconditions and contracts (once per exploration run)
    preconditions = load_or_derive_preconditions(skill_path)
    contracts = load_or_derive_contracts(skill_path)

    for iteration in range(max_iterations):
        print(f"\n{'='*60}")
        print(f"Iteration {iteration + 1}/{max_iterations}")
        print(f"  Tree: {len(tree.states)} states, {len(tree.transitions)} transitions, {len(tree.executions)} executions")

        # 1. Score states
        recent = set(history.recent_new_states[-freshness_window:])
        scored = score_states(tree, weights, recent)

        if not scored:
            print("  No states to explore. Stopping.")
            break

        # 2. Select state
        state_id = select_state(scored, top_k, state_selection)
        state = tree.states[state_id]
        state_score = next((s for s in scored if s.state_id == state_id), None)

        print(f"  Selected state: {state_id}")
        print(f"    depth={len(state.prefix)}  visits={len(state.executions)}  "
              f"fan_out={len(_outgoing_transitions(tree, state_id))}")
        if state_score:
            print(f"    score={state_score.score:.3f}  breakdown={state_score.breakdown}")

        # 3. Generate hypotheses
        print(f"  Generating hypotheses (strategy={hypothesis_strategy})...")
        hypotheses = generate_hypotheses(
            tree, state_id, history,
            max_hypotheses=max_hypotheses,
            strategy=hypothesis_strategy,
        )

        if not hypotheses:
            print("  No hypotheses generated. Skipping state.")
            continue

        print(f"  Generated {len(hypotheses)} hypothesis(es)")

        for h_idx, hypothesis in enumerate(hypotheses):
            print(f"\n  --- Hypothesis {h_idx + 1}/{len(hypotheses)} ---")
            print(f"    strategy={hypothesis.strategy}  base_transition={hypothesis.base_transition_id}")
            print(f"    prompt_chars={hypothesis.hypothesized_prompt_chars}")
            print(f"    env_chars={hypothesis.hypothesized_env_chars}")
            print(f"    explanation: {hypothesis.explanation[:120]}")

            # 3a. Find donor test case
            donor = select_donor_test(store, tree, state_id)
            if not donor:
                print("    No donor test case found for this state. Skipping.")
                continue

            print(f"    Donor: {donor.id} (prompt={donor.prompt[:60]})")

            # 3b. Build path reasoning chain
            if not donor.execution_id or donor.execution_id not in tree.executions:
                print("    Donor has no linked execution. Skipping.")
                continue

            path_reasoning = build_path_reasoning(tree, state_id, donor.execution_id)
            print(f"    Path: {len(path_reasoning)} steps to target state")

            # 3c. Phase 1: Generate new (prompt, NL env description)
            base_transition = None
            if hypothesis.base_transition_id and hypothesis.base_transition_id in tree.transitions:
                base_transition = tree.transitions[hypothesis.base_transition_id]

            try:
                new_prompt, new_env = generate_mutated_test(
                    donor_tc=donor,
                    path_reasoning=path_reasoning,
                    hypothesis=hypothesis,
                    base_transition=base_transition,
                    preconditions=preconditions,
                )
            except Exception as e:
                print(f"    Test mutation failed: {e}")
                continue

            # 3c.1. Validate against skill preconditions
            is_valid, violations, val_summary = validate_test_preconditions(
                preconditions, new_prompt, new_env,
            )
            if violations:
                for v in violations:
                    sev = v.get("severity", "warning")
                    print(f"    [{sev}] {v.get('precondition_id', '?')}: {v.get('explanation', '')}")
            if not is_valid:
                print(f"    Test REJECTED: {val_summary}")
                continue
            if violations:
                print(f"    Test has warnings but is valid: {val_summary}")

            # 3d. Phase 2: Generate setup script
            try:
                donor_setup = store.get_setup_script(donor.id)
                new_setup = generate_setup_script(new_env, base_setup=donor_setup)
            except Exception as e:
                print(f"    Setup script generation failed: {e}")
                continue

            # 3e. Save to test store
            tc = store.add_generated(
                prompt=new_prompt,
                env_description=new_env,
                setup_script=new_setup,
                parent_tc_id=donor.id,
                hypothesis=asdict(hypothesis),
                iteration=iteration,
            )
            print(f"    Saved test case: {tc.id}")

            # 3f. Derive success criteria before execution
            try:
                criteria = derive_success_criteria(skill_path, new_prompt, new_env)
                criteria_path = str(store.store_dir / tc.id / "criteria.json")
                criteria.save(criteria_path)
            except Exception as e:
                print(f"    Success criteria derivation failed: {e}")
                criteria = None

            # 3g. Execute and verify in same container
            tc_output_dir = str(store.store_dir / tc.id / "output")
            setup_path = str(store.store_dir / tc.setup_script_path)

            success, verification = execute_and_verify(
                setup_script_path=setup_path,
                prompt=new_prompt,
                env_description=new_env,
                skill_path=skill_path,
                output_dir=tc_output_dir,
                model=model,
                image=image,
                skill_cmd=skill_cmd,
                criteria=criteria,
            )

            # Save verification result
            if verification:
                verify_path = str(store.store_dir / tc.id / "verification.json")
                verification.save(verify_path)

            if not success:
                print(f"    Execution failed. Test case saved but no trace to merge.")
                continue

            # 3h. Process results and merge into tree
            enriched_path = os.path.join(tc_output_dir, "raw.enriched.jsonl")
            # Look for enriched jsonl in subdirectories (run-test-case.sh copies run dirs)
            if not os.path.exists(enriched_path):
                # Search in output subdirectories
                for entry in Path(tc_output_dir).iterdir():
                    candidate = entry / "raw.enriched.jsonl"
                    if candidate.exists():
                        enriched_path = str(candidate)
                        break

            if not os.path.exists(enriched_path):
                print(f"    No enriched JSONL found in output. Skipping merge.")
                continue

            states_before = set(tree.states.keys())
            tree = build_trace_tree_from_enriched_jsonl(enriched_path, tree=tree)
            new_states = set(tree.states.keys()) - states_before

            # 3i. Link execution to test case
            # Find the new execution ID
            new_exec_ids = set(tree.executions.keys()) - {
                tc_rec.execution_id for tc_rec in store.list_all() if tc_rec.execution_id
            }
            if new_exec_ids:
                new_exec_id = new_exec_ids.pop()
                store.link_execution(tc.id, new_exec_id, tree)
                print(f"    Linked execution: {new_exec_id}")

            if new_states:
                print(f"    Discovered {len(new_states)} new state(s)!")
                history.recent_new_states.extend(new_states)
            else:
                print(f"    No new states discovered (existing path)")

            # Record iteration (including verification verdict)
            iteration_data = {
                "iteration": iteration,
                "state_id": state_id,
                "hypothesis": asdict(hypothesis),
                "test_case_id": tc.id,
                "new_states": list(new_states),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            if verification:
                iteration_data["verification"] = {
                    "verdict": verification.verdict,
                    "confidence": verification.confidence,
                    "summary": verification.summary,
                    "issues": verification.issues,
                }
            history.record_iteration(iteration_data)

        # 4. Checkpoint
        tree.save(trace_tree_path)
        history.save(history_path)
        print(f"\n  Checkpoint saved. Tree: {len(tree.states)} states, {len(tree.transitions)} transitions")

        # Trim freshness window
        history.recent_new_states = history.recent_new_states[-freshness_window:]

    return tree, history


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Concolic exploration of agent trace tree")
    parser.add_argument("trace_tree", help="Path to existing trace_tree.json")
    parser.add_argument("--store-dir", required=True, help="Path to test case store directory")
    parser.add_argument("--skill", required=True, help="Path to skill directory")
    parser.add_argument("--output-dir", help="Output directory for exploration artifacts")
    parser.add_argument("--max-iterations", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-hypotheses", type=int, default=3)
    parser.add_argument("--strategy", choices=["auto", "negate", "mutate", "cross_pollinate", "synthesize", "random"],
                        default="auto")
    parser.add_argument("--state-selection", choices=["weighted", "greedy", "random"], default="weighted")
    parser.add_argument("--model", default="closeai/glm-5")
    parser.add_argument("--image", default="pi-trace:latest")
    parser.add_argument("--skill-cmd", help="Skill command override")
    parser.add_argument("--resume", help="Path to exploration_history.json to resume from")
    parser.add_argument("--freshness-window", type=int, default=10)
    # Weight overrides
    parser.add_argument("--w-fan", type=float)
    parser.add_argument("--w-visit", type=float)
    parser.add_argument("--w-depth", type=float)
    parser.add_argument("--w-error", type=float)
    parser.add_argument("--w-fresh", type=float)
    parser.add_argument("--w-diversity", type=float)

    args = parser.parse_args()

    # Load tree
    print(f"Loading trace tree: {args.trace_tree}")
    tree = TraceTree.load(args.trace_tree)
    print(f"  states={len(tree.states)} transitions={len(tree.transitions)} executions={len(tree.executions)}")

    # Load store
    store = TestCaseStore(args.store_dir)
    print(f"Loaded test case store: {len(store.records)} test cases")

    # Output dir
    out_dir = args.output_dir or os.path.join(args.store_dir, "exploration_output")

    # Weights
    weights = dict(DEFAULT_WEIGHTS)
    if args.w_fan is not None: weights["fan"] = args.w_fan
    if args.w_visit is not None: weights["visit"] = args.w_visit
    if args.w_depth is not None: weights["depth"] = args.w_depth
    if args.w_error is not None: weights["error"] = args.w_error
    if args.w_fresh is not None: weights["fresh"] = args.w_fresh
    if args.w_diversity is not None: weights["diversity"] = args.w_diversity

    # Resume history
    history = None
    if args.resume:
        print(f"Resuming from: {args.resume}")
        history = ExplorationHistory.load(args.resume)
        print(f"  {len(history.iterations)} previous iterations")

    # Run
    tree, history = run_exploration_loop(
        tree=tree,
        store=store,
        skill_path=args.skill,
        trace_tree_path=args.trace_tree,
        output_dir=out_dir,
        max_iterations=args.max_iterations,
        top_k=args.top_k,
        max_hypotheses=args.max_hypotheses,
        state_selection=args.state_selection,
        hypothesis_strategy=args.strategy,
        weights=weights,
        model=args.model,
        image=args.image,
        skill_cmd=args.skill_cmd,
        history=history,
        freshness_window=args.freshness_window,
    )

    print(f"\nExploration complete.")
    print(f"  Final tree: {len(tree.states)} states, {len(tree.transitions)} transitions")
    print(f"  Total iterations: {len(history.iterations)}")
    total_new = sum(len(it.get("new_states", [])) for it in history.iterations)
    print(f"  Total new states discovered: {total_new}")
