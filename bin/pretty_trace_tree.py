from __future__ import annotations

import json
import argparse


# ============================================================
# Helpers
# ============================================================

def short(x: str, n: int = 80) -> str:
    if not x:
        return ""
    x = x.replace("\n", " ")
    return x[:n] + ("..." if len(x) > n else "")


def fmt_action(action_schema: dict) -> str:
    tool = action_schema.get("tool_type")
    arg_schema = action_schema.get("arg_schema", {})

    if tool == "bash":
        cmd = arg_schema.get("command_template", "")
        return f"bash[{cmd}]"

    return f"{tool}({json.dumps(arg_schema, ensure_ascii=False)})"


def fmt_guard(g: dict) -> str:
    active = [k for k, v in g.items() if v]
    return ", ".join(active) if active else "∅"


def fmt_effects(eff: dict) -> str:
    counts = eff.get("counts", {})
    added = counts.get("added", 0)
    removed = counts.get("removed", 0)
    modified = counts.get("modified", 0)

    parts = []
    if added or removed or modified:
        parts.append(f"+{added} -{removed} ~{modified}")
    if eff.get("gitChanged"):
        parts.append("git_changed")
    if eff.get("envChanged"):
        parts.append("env_changed")

    return ", ".join(parts) if parts else "∅"


# ============================================================
# Pretty print
# ============================================================

def print_execution(tree: dict, exec_id: str):
    exec_rec = tree["executions"][exec_id]

    print("\n" + "=" * 100)
    print(f"EXECUTION: {exec_id}")
    print("=" * 100)

    print(f"model={exec_rec.get('model')}  provider={exec_rec.get('provider')}")
    print(f"cwd={exec_rec.get('cwd')}")
    print(f"prompt: {short(exec_rec.get('prompt'))}")
    print()

    states = exec_rec["visited_states"]
    transitions = exec_rec["traversed_transitions"]

    for i in range(len(transitions)):
        s = states[i]
        t_id = transitions[i]
        t = tree["transitions"][t_id]

        print(f"[STATE {i}] {s}")

        inst = t["instances"][0]  # representative instance for display

        print(f"  └─ action : {fmt_action(t['action_schema'])}")
        print(f"     reason : {t['representative_reason']}")
        print(f"     guard  : {fmt_guard(t['representative_guard'])}")

        if inst.get("thought_before"):
            print(f"     thought: {short(inst['thought_before'], 140)}")

        obs = inst.get("observation", {})
        if obs.get("isError"):
            print(f"     obs    : ERROR → {short(obs.get('rawText', ''), 160)}")
        else:
            print(f"     obs    : {short(obs.get('rawText', ''), 160)}")

        eff = inst.get("effects", {})
        print(f"     effects: {fmt_effects(eff)}")

        if inst.get("thought_after"):
            print(f"     after  : {short(inst['thought_after'], 140)}")

        if inst.get("final_text"):
            print(f"     reply  : {short(inst['final_text'], 140)}")

        print()

    print(f"[FINAL STATE] {states[-1]}")


def print_states(tree: dict):
    print("\n" + "=" * 100)
    print("STATES")
    print("=" * 100)

    for sid, s in tree["states"].items():
        prefix = s["prefix"]
        actions = [fmt_action(a) for a in prefix]

        print(f"{sid}")
        print(f"  prefix    : {' → '.join(actions) if actions else '∅'}")
        print(f"  executions: {len(s['executions'])}")
        print()


def print_transitions(tree: dict):
    print("\n" + "=" * 100)
    print("TRANSITIONS")
    print("=" * 100)

    for tid, t in tree["transitions"].items():
        print(f"{tid}")
        print(f"  {t['source_state']} → {t['target_state']}")
        print(f"  action    : {fmt_action(t['action_schema'])}")
        print(f"  reason    : {t['representative_reason']}")
        print(f"  guard     : {fmt_guard(t['representative_guard'])}")
        print(f"  instances : {len(t['instances'])}")
        print()


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace_tree_json")
    parser.add_argument("--mode", choices=["exec", "states", "transitions", "all"], default="exec")
    parser.add_argument("--exec-id", help="specific execution id")
    args = parser.parse_args()

    with open(args.trace_tree_json, "r", encoding="utf-8") as f:
        tree = json.load(f)

    if args.mode in ("states", "all"):
        print_states(tree)

    if args.mode in ("transitions", "all"):
        print_transitions(tree)

    if args.mode in ("exec", "all"):
        if args.exec_id:
            print_execution(tree, args.exec_id)
        else:
            for eid in tree["executions"]:
                print_execution(tree, eid)