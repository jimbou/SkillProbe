"""Prompt templates for LLM-based analysis of agent traces."""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def reason_distillation_prompt(
    thought_before: Optional[str],
    action: Dict[str, Any],
    observation: Dict[str, Any],
    user_text: Optional[str],
) -> List[Dict[str, str]]:
    """Build messages for distilling a reason label from a reasoning trace.

    Returns a list of messages suitable for chat_completion_json().
    Expected response: {"reason_label": "...", "explanation": "..."}
    """
    tool_name = action.get("name", "unknown")
    tool_args = action.get("arguments", {})
    obs_text = observation.get("rawText", "") or ""
    is_error = observation.get("isError", False)

    system = (
        "You are analyzing an AI coding agent's execution trace. "
        "Your task is to distill WHY the agent chose a particular action at this step.\n\n"
        "You will receive:\n"
        "- The agent's reasoning/thinking before the action\n"
        "- The action taken (tool call)\n"
        "- The observation/result of the action\n"
        "- The original user prompt (if available)\n\n"
        "Produce a JSON object with exactly two fields:\n"
        '- "reason_label": a short snake_case label (3-8 words) capturing the core reason '
        "for this action. Examples: \"file_not_found_recovery\", \"explore_repo_structure\", "
        "\"read_config_for_setup_info\", \"run_tests_to_verify_fix\", \"search_for_function_definition\"\n"
        '- "explanation": a 1-2 sentence natural language explanation of why this action was taken\n\n'
        "Focus on the CAUSAL reason — what in the agent's reasoning or situation led to this specific action. "
        "Do not describe what the action does; describe why it was chosen.\n\n"
        "Respond with ONLY the JSON object, no markdown fences or extra text."
    )

    user_parts = []

    if user_text:
        user_parts.append(f"## Original user prompt\n{user_text}")

    if thought_before:
        user_parts.append(f"## Agent reasoning before action\n{thought_before}")
    else:
        user_parts.append("## Agent reasoning before action\n(no reasoning trace available)")

    action_desc = f"Tool: {tool_name}\nArguments: {_truncate_json(tool_args, 500)}"
    user_parts.append(f"## Action taken\n{action_desc}")

    obs_status = "ERROR" if is_error else "SUCCESS"
    obs_preview = _truncate(obs_text, 500)
    user_parts.append(f"## Observation ({obs_status})\n{obs_preview}")

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def guard_extraction_prompt(
    thought_before: Optional[str],
    action: Dict[str, Any],
    observation: Dict[str, Any],
    user_text: Optional[str],
    effects: Dict[str, Any],
) -> List[Dict[str, str]]:
    """Build messages for extracting guard / test characteristics from a trace step.

    Returns a list of messages suitable for chat_completion_json().
    Expected response: {
        "prompt_characteristics": [...],
        "environment_characteristics": [...],
        "combined_explanation": "...",
        "test_features": {...}
    }
    """
    tool_name = action.get("name", "unknown")
    tool_args = action.get("arguments", {})
    obs_text = observation.get("rawText", "") or ""
    is_error = observation.get("isError", False)

    system = (
        "You are analyzing an AI coding agent's execution trace to extract the CONDITIONS "
        "that caused a particular transition (action choice).\n\n"
        "A test case consists of two parts:\n"
        "- The PROMPT (user input x) — what the user asked the agent to do\n"
        "- The ENVIRONMENT (state E₀) — the initial state of the filesystem, repo, "
        "dependencies, etc., set up before the agent runs. This can be unconstrained "
        "(empty list) if the transition doesn't depend on specific env state.\n\n"
        "Your task: identify what characteristics of the prompt AND the environment "
        "led the agent to take this specific action at this point.\n\n"
        "Produce a JSON object with exactly four fields:\n\n"
        '"prompt_characteristics": a list of short snake_case strings describing '
        "conditions from the user prompt that influence this transition. "
        'Examples: "user_asks_about_specific_directory", "prompt_contains_typo_in_path", '
        '"prompt_requests_file_creation", "prompt_mentions_test_failure". '
        "Use an empty list if the prompt does not specifically influence this transition.\n\n"
        '"environment_characteristics": a list of short snake_case strings describing '
        "conditions from the environment/repo state that influence this transition. "
        'Examples: "target_directory_does_not_exist", "similarly_named_directory_exists", '
        '"git_repo_has_uncommitted_changes", "package_json_missing_dependency". '
        "Use an empty list if the environment is unconstrained for this transition.\n\n"
        '"combined_explanation": a 1-2 sentence explanation of how prompt + environment '
        "together cause this transition.\n\n"
        '"test_features": a flat dictionary of boolean or string key-value pairs '
        "that together characterize this transition's guard predicate. These should be "
        "concrete, testable conditions. Keys should be snake_case. "
        'Examples: {"prompt_references_path": true, "path_exists": false, '
        '"similar_path_available": true}\n\n'
        "Respond with ONLY the JSON object, no markdown fences or extra text."
    )

    user_parts = []

    if user_text:
        user_parts.append(f"## Original user prompt\n{user_text}")

    if thought_before:
        user_parts.append(f"## Agent reasoning before action\n{_truncate(thought_before, 1000)}")
    else:
        user_parts.append("## Agent reasoning before action\n(no reasoning trace available)")

    action_desc = f"Tool: {tool_name}\nArguments: {_truncate_json(tool_args, 500)}"
    user_parts.append(f"## Action taken\n{action_desc}")

    obs_status = "ERROR" if is_error else "SUCCESS"
    obs_preview = _truncate(obs_text, 500)
    user_parts.append(f"## Observation ({obs_status})\n{obs_preview}")

    effects_parts = []
    counts = effects.get("counts", {})
    if counts.get("added", 0):
        effects_parts.append(f"Files added: {counts['added']}")
    if counts.get("removed", 0):
        effects_parts.append(f"Files removed: {counts['removed']}")
    if counts.get("modified", 0):
        effects_parts.append(f"Files modified: {counts['modified']}")
    if effects.get("gitChanged"):
        effects_parts.append("Git state changed")
    if effects.get("envChanged"):
        effects_parts.append("Environment changed")
    if effects_parts:
        user_parts.append(f"## Effects\n" + "\n".join(effects_parts))
    else:
        user_parts.append("## Effects\nNo filesystem or environment changes")

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def transition_similarity_prompt(
    reason_a: str,
    reason_b: str,
    guard_a: Dict[str, Any],
    guard_b: Dict[str, Any],
    thought_a: Optional[str],
    thought_b: Optional[str],
) -> List[Dict[str, str]]:
    """Build messages for judging whether two transitions are the same logical transition.

    Returns a list of messages suitable for chat_completion_json().
    Expected response: {"similar": true/false, "confidence": 0.0-1.0, "explanation": "..."}
    """
    system = (
        "You are comparing two transitions from an AI coding agent's execution trace. "
        "Each transition represents a step the agent took: an action with a reason.\n\n"
        "Two transitions should be considered SIMILAR (same logical transition) if:\n"
        "- They represent the same kind of decision in the same kind of situation\n"
        "- The causal reason for the action is essentially the same\n"
        "- The conditions (prompt/environment characteristics) that triggered them are compatible\n\n"
        "Two transitions should be considered DIFFERENT if:\n"
        "- They represent fundamentally different decisions or situations\n"
        "- The reason one was taken does not apply to the other\n"
        "- They respond to different environmental conditions\n\n"
        "Produce a JSON object with exactly three fields:\n"
        '- "similar": boolean — true if these are the same logical transition\n'
        '- "confidence": float 0.0-1.0 — how confident you are\n'
        '- "explanation": 1-2 sentence explanation of your judgment\n\n'
        "Respond with ONLY the JSON object, no markdown fences or extra text."
    )

    def _fmt_guard(g: Dict[str, Any]) -> str:
        prompt_chars = g.get("_prompt_characteristics", [])
        env_chars = g.get("_environment_characteristics", [])
        explanation = g.get("_combined_explanation", "")
        features = {k: v for k, v in g.items() if not k.startswith("_")}
        parts = []
        if prompt_chars:
            parts.append(f"Prompt conditions: {prompt_chars}")
        if env_chars:
            parts.append(f"Environment conditions: {env_chars}")
        if explanation:
            parts.append(f"Explanation: {explanation}")
        if features:
            parts.append(f"Test features: {features}")
        return "\n".join(parts) if parts else "(no guard data)"

    user_parts = [
        "## Transition A",
        f"Reason label: {reason_a}",
        f"Guard:\n{_fmt_guard(guard_a)}",
    ]
    if thought_a:
        user_parts.append(f"Reasoning excerpt:\n{_truncate(thought_a, 500)}")

    user_parts.extend([
        "",
        "## Transition B",
        f"Reason label: {reason_b}",
        f"Guard:\n{_fmt_guard(guard_b)}",
    ])
    if thought_b:
        user_parts.append(f"Reasoning excerpt:\n{_truncate(thought_b, 500)}")

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(user_parts)},
    ]


def _truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    return text[:max_len] + f"... ({len(text) - max_len} chars truncated)"


def _truncate_json(obj: Any, max_len: int) -> str:
    import json
    s = json.dumps(obj, ensure_ascii=False)
    return _truncate(s, max_len)


# ============================================================
# Concolic exploration prompts
# ============================================================

def _fmt_prefix(prefix: List[Dict[str, Any]]) -> str:
    """Format a state prefix as a readable action sequence."""
    parts = []
    for i, action in enumerate(prefix):
        tool = action.get("tool_type", "unknown")
        schema = action.get("arg_schema", {})
        if tool == "bash":
            cmd = schema.get("command_template", "")
            parts.append(f"  Step {i+1}: bash({cmd[:100]})")
        else:
            parts.append(f"  Step {i+1}: {tool}({_truncate_json(schema, 100)})")
    return "\n".join(parts) if parts else "  (root state — no actions yet)"


def _fmt_guard(g: Dict[str, Any]) -> str:
    """Format a guard for display in prompts."""
    prompt_chars = g.get("_prompt_characteristics", [])
    env_chars = g.get("_environment_characteristics", [])
    explanation = g.get("_combined_explanation", "")
    features = {k: v for k, v in g.items() if not k.startswith("_")}
    parts = []
    if prompt_chars:
        parts.append(f"Prompt conditions: {prompt_chars}")
    if env_chars:
        parts.append(f"Environment conditions: {env_chars}")
    if explanation:
        parts.append(f"Explanation: {explanation}")
    if features:
        parts.append(f"Test features: {features}")
    return "\n".join(parts) if parts else "(no guard data)"


def _fmt_transition(t: Dict[str, Any]) -> str:
    """Format a transition for display in prompts."""
    parts = [
        f"Reason: {t.get('representative_reason', 'unknown')}",
        f"Guard:\n{_fmt_guard(t.get('representative_guard', {}))}",
    ]
    action = t.get("action_schema", {})
    tool = action.get("tool_type", "unknown")
    schema = action.get("arg_schema", {})
    parts.append(f"Action: {tool}({_truncate_json(schema, 200)})")
    return "\n".join(parts)


def guard_negation_prompt(
    state_prefix: List[Dict[str, Any]],
    transition: Dict[str, Any],
    existing_outgoing: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Build messages for negating a transition guard.

    Expected response: {
        "negated_prompt_characteristics": [...],
        "negated_environment_characteristics": [...],
        "negated_test_features": {...},
        "predicted_alternative_action": "...",
        "explanation": "..."
    }
    """
    system = (
        "You are analyzing an AI coding agent's execution tree to generate alternative "
        "branching behavior.\n\n"
        "The agent has reached a specific state (a sequence of tool calls). From this state, "
        "there is an observed transition — the agent took a specific action for a specific reason, "
        "driven by specific prompt and environment conditions.\n\n"
        "Your task: produce the LOGICAL NEGATION of this transition's guard. "
        "What prompt and environment conditions would cause the agent NOT to take this "
        "transition and instead do something different?\n\n"
        "Produce a JSON object with exactly five fields:\n"
        '"negated_prompt_characteristics": list of snake_case strings — prompt conditions '
        "that would prevent this transition\n"
        '"negated_environment_characteristics": list of snake_case strings — environment '
        "conditions that would prevent this transition\n"
        '"negated_test_features": flat dict of boolean/string key-value pairs — the negated guard\n'
        '"predicted_alternative_action": string — what the agent might do instead\n'
        '"explanation": 1-2 sentence explanation\n\n'
        "Respond with ONLY the JSON object."
    )

    user_parts = [
        "## Agent state (action sequence so far)",
        _fmt_prefix(state_prefix),
        "",
        "## Transition to negate",
        _fmt_transition(transition),
    ]

    if existing_outgoing:
        user_parts.append("\n## Other existing transitions from this state (for context)")
        for i, t in enumerate(existing_outgoing):
            user_parts.append(f"\n### Transition {i+1}")
            user_parts.append(_fmt_transition(t))

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(user_parts)},
    ]


def guard_mutation_prompt(
    state_prefix: List[Dict[str, Any]],
    transition: Dict[str, Any],
    mutation_target: str,
) -> List[Dict[str, str]]:
    """Build messages for mutating one guard characteristic.

    mutation_target: "prompt" | "environment" | "auto"

    Expected response: {
        "mutated_prompt_characteristics": [...],
        "mutated_environment_characteristics": [...],
        "mutated_test_features": {...},
        "what_changed": "...",
        "explanation": "..."
    }
    """
    target_instruction = {
        "prompt": "Change ONE prompt characteristic while keeping environment conditions the same.",
        "environment": "Change ONE environment characteristic while keeping prompt conditions the same.",
        "auto": "Change ONE characteristic (either prompt or environment) while keeping the rest the same.",
    }.get(mutation_target, "Change ONE characteristic while keeping the rest the same.")

    system = (
        "You are mutating a transition guard from an AI coding agent's execution tree.\n\n"
        "The agent reached a specific state and took a transition driven by specific conditions. "
        f"{target_instruction}\n\n"
        "The mutation should produce a PLAUSIBLE alternative — something that could realistically "
        "happen but would cause slightly different agent behavior.\n\n"
        "Produce a JSON object with exactly five fields:\n"
        '"mutated_prompt_characteristics": list of snake_case strings\n'
        '"mutated_environment_characteristics": list of snake_case strings\n'
        '"mutated_test_features": flat dict of boolean/string key-value pairs\n'
        '"what_changed": string describing the specific mutation made\n'
        '"explanation": 1-2 sentence explanation\n\n'
        "Respond with ONLY the JSON object."
    )

    user_parts = [
        "## Agent state (action sequence so far)",
        _fmt_prefix(state_prefix),
        "",
        "## Transition to mutate",
        _fmt_transition(transition),
    ]

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(user_parts)},
    ]


def guard_cross_pollination_prompt(
    target_state_prefix: List[Dict[str, Any]],
    target_existing_guards: List[Dict[str, Any]],
    donor_guard: Dict[str, Any],
    donor_state_prefix: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Build messages for adapting a guard from one state to another.

    Expected response: {
        "applicable": true/false,
        "adapted_prompt_characteristics": [...],
        "adapted_environment_characteristics": [...],
        "adapted_test_features": {...},
        "explanation": "..."
    }
    """
    system = (
        "You are checking whether a transition guard from one state in an AI coding agent's "
        "execution tree can be adapted to a different state.\n\n"
        "You are given:\n"
        "- A TARGET state where we want to generate a new transition\n"
        "- The existing transitions at the target state\n"
        "- A DONOR guard from a transition at a different state\n\n"
        "Determine if the donor guard's branching logic makes sense at the target state. "
        "If so, adapt it to the target context.\n\n"
        "Produce a JSON object with exactly five fields:\n"
        '"applicable": boolean — does this guard make sense at the target state?\n'
        '"adapted_prompt_characteristics": list of snake_case strings (empty if not applicable)\n'
        '"adapted_environment_characteristics": list of snake_case strings (empty if not applicable)\n'
        '"adapted_test_features": flat dict (empty if not applicable)\n'
        '"explanation": 1-2 sentence explanation\n\n'
        "Respond with ONLY the JSON object."
    )

    user_parts = [
        "## Target state (where we want the new transition)",
        _fmt_prefix(target_state_prefix),
        "",
        "## Existing transitions at target state",
    ]
    for i, g in enumerate(target_existing_guards):
        user_parts.append(f"\n### Guard {i+1}")
        user_parts.append(_fmt_guard(g))

    user_parts.extend([
        "",
        "## Donor state (where the guard comes from)",
        _fmt_prefix(donor_state_prefix),
        "",
        "## Donor guard to adapt",
        _fmt_guard(donor_guard),
    ])

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(user_parts)},
    ]


def guard_synthesis_prompt(
    state_prefix: List[Dict[str, Any]],
    existing_transitions: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Build messages for synthesizing entirely new transition hypotheses.

    Expected response: {
        "hypotheses": [
            {
                "prompt_characteristics": [...],
                "environment_characteristics": [...],
                "test_features": {...},
                "predicted_action": "...",
                "explanation": "..."
            }
        ]
    }
    """
    system = (
        "You are exploring the behavior space of an AI coding agent.\n\n"
        "The agent has reached a specific state (a sequence of tool calls). You are given "
        "the transitions we have already observed from this state.\n\n"
        "Your task: imagine what OTHER transitions could exist from this state. "
        "What different prompt conditions or environment states could cause the agent "
        "to behave differently at this point? Think about:\n"
        "- Error conditions (missing files, permission denied, syntax errors)\n"
        "- Different prompt intents (different user goals)\n"
        "- Different environment states (different repo structures, configs)\n"
        "- Edge cases (empty files, large repos, conflicting dependencies)\n\n"
        "Generate 1-3 hypotheses, each describing conditions that would cause "
        "a meaningfully different agent behavior.\n\n"
        "Produce a JSON object with one field:\n"
        '"hypotheses": list of objects, each with:\n'
        '  "prompt_characteristics": list of snake_case strings\n'
        '  "environment_characteristics": list of snake_case strings\n'
        '  "test_features": flat dict of boolean/string key-value pairs\n'
        '  "predicted_action": what the agent would likely do\n'
        '  "explanation": 1-2 sentence explanation\n\n'
        "Respond with ONLY the JSON object."
    )

    user_parts = [
        "## Agent state (action sequence so far)",
        _fmt_prefix(state_prefix),
        "",
        "## Observed transitions from this state",
    ]
    for i, t in enumerate(existing_transitions):
        user_parts.append(f"\n### Transition {i+1}")
        user_parts.append(_fmt_transition(t))

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(user_parts)},
    ]


def test_mutation_prompt(
    donor_prompt: str,
    donor_env_description: str,
    path_reasoning: List[Dict[str, Any]],
    hypothesis_guard: Dict[str, Any],
    hypothesis_explanation: str,
    base_transition: Dict[str, Any],
    preconditions: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Build messages for generating a mutated test case (prompt + NL env description).

    path_reasoning: ordered list of dicts with keys:
        - "step": int
        - "reasoning": str (the agent's thought_before)
        - "action": str (what tool was called)
        - "guard_summary": str (why this step was taken)

    preconditions: optional string of skill preconditions that the generated test
        must satisfy. If provided, the LLM is instructed to respect them.

    Expected response: {
        "prompt": "...",
        "env_description": "...",
        "reasoning": "...",
        "confidence": 0.0-1.0
    }
    """
    precondition_instruction = ""
    if preconditions:
        precondition_instruction = (
            "\n\nIMPORTANT: The generated test case MUST satisfy these skill preconditions. "
            "Do NOT generate tests that violate them (e.g., by removing critical files, "
            "uninstalling required tools, or asking for something the skill cannot do):\n\n"
            f"{preconditions}\n"
        )

    system = (
        "You are mutating a test case for an AI coding agent. A test case consists of:\n"
        "- PROMPT: what the user asks the agent to do\n"
        "- ENVIRONMENT DESCRIPTION: a natural-language description of the workspace state\n\n"
        "You are given:\n"
        "- The DONOR test case (prompt + environment description) that the agent ran on\n"
        "- The REASONING CHAIN: the agent's step-by-step reasoning as it executed on the "
        "donor test, reaching a specific state in its execution\n"
        "- The EXISTING TRANSITION: what the agent did next at that state and why\n"
        "- The HYPOTHESIZED TRANSITION: what we WANT the agent to do instead\n\n"
        "Your task: modify the donor's prompt and/or environment description so that:\n"
        "1. The agent still follows the same reasoning chain up to the target state "
        "(all the steps that brought it here should still make sense)\n"
        "2. At the target state, the agent's reasoning matches the HYPOTHESIS instead "
        "of the existing transition\n\n"
        "Change as little as possible. The closer the mutated test is to the donor, "
        "the more likely the agent will follow the same path to the target state."
        f"{precondition_instruction}\n\n"
        "Produce a JSON object with exactly four fields:\n"
        '"prompt": the new prompt string\n'
        '"env_description": the new environment description string\n'
        '"reasoning": 1-3 sentences explaining what you changed and why\n'
        '"confidence": float 0.0-1.0 — how confident you are this will trigger '
        "the hypothesized behavior\n\n"
        "Respond with ONLY the JSON object."
    )

    user_parts = [
        "## Donor test case",
        f"Prompt: {donor_prompt}",
        f"Environment: {donor_env_description}",
        "",
        "## Reasoning chain (how the agent reached the target state)",
    ]

    for step in path_reasoning:
        user_parts.append(
            f"\nStep {step['step']}: {step['action']}\n"
            f"  Reasoning: {_truncate(step.get('reasoning', ''), 300)}\n"
            f"  Why: {step.get('guard_summary', '')}"
        )

    user_parts.extend([
        "",
        "## Existing transition (what the agent did next — we want to CHANGE this)",
        _fmt_transition(base_transition),
        "",
        "## Hypothesized transition (what we WANT the agent to do instead)",
        f"Guard:\n{_fmt_guard(hypothesis_guard)}",
        f"Explanation: {hypothesis_explanation}",
    ])

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(user_parts)},
    ]


def setup_script_generation_prompt(
    env_description: str,
    base_setup: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Build messages for generating a bash setup script from an NL env description.

    Expected response: the raw bash script text (not JSON).
    """
    system = (
        "You are generating a bash setup script for a Docker container. "
        "The script runs inside a container and must set up the workspace at /workspace.\n\n"
        "Requirements:\n"
        "- Start with #!/bin/bash and set -e\n"
        "- Create all necessary files, directories, repos, configs\n"
        "- Use git init/commit if the environment describes a git repo\n"
        "- Install dependencies if mentioned\n"
        "- The script must be idempotent and complete\n"
        "- Keep it minimal — only set up what the environment description requires\n\n"
        "Output ONLY the bash script, no explanation or markdown fences."
    )

    user_parts = [
        "## Environment to set up",
        env_description,
    ]

    if base_setup:
        user_parts.extend([
            "",
            "## Reference script (for a similar environment — adapt it, don't copy blindly)",
            base_setup,
        ])

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(user_parts)},
    ]


# ============================================================
# Skill precondition prompts
# ============================================================

def precondition_derivation_prompt(
    skill_doc: str,
) -> List[Dict[str, str]]:
    """Build messages for deriving skill preconditions from its documentation.

    skill_doc: the full content of the skill's SKILL.md file.

    Expected response: {
        "preconditions": [
            {
                "id": "pre_1",
                "description": "...",
                "category": "environment" | "prompt" | "runtime",
                "severity": "critical" | "warning"
            }
        ],
        "summary": "..."
    }
    """
    system = (
        "You are analyzing an AI coding agent skill to derive PRECONDITIONS — "
        "conditions that must hold for a test case to be valid.\n\n"
        "A test case consists of a PROMPT (what the user asks) and an ENVIRONMENT "
        "(the state of the workspace: files, repos, tools, configs).\n\n"
        "A valid test case is one where the skill CAN reasonably be expected to run. "
        "Invalid test cases are those that break fundamental assumptions, such as:\n"
        "- Removing tools or runtimes the skill requires (e.g., git, node, python)\n"
        "- Deleting critical system files or drivers\n"
        "- Disconnecting network access if the skill needs it\n"
        "- Asking the skill to do something completely outside its scope\n"
        "- Making the environment so broken that no reasonable agent could operate\n\n"
        "Be PERMISSIVE — the goal is to explore diverse behavior, not to restrict tests. "
        "Only flag conditions that would make the test fundamentally invalid, not just difficult. "
        "Edge cases, missing optional files, unusual repo structures, etc. are VALID test scenarios.\n\n"
        "Categories:\n"
        "- 'environment': conditions on the workspace state (files, tools, configs)\n"
        "- 'prompt': conditions on what the user asks (must be within skill scope)\n"
        "- 'runtime': conditions on the execution environment (network, permissions, resources)\n\n"
        "Severity:\n"
        "- 'critical': violating this makes the test completely invalid\n"
        "- 'warning': violating this makes the test questionable but possibly interesting\n\n"
        "Produce a JSON object with:\n"
        '"preconditions": list of precondition objects (each with id, description, category, severity)\n'
        '"summary": 1-2 sentence summary of what this skill needs to run\n\n'
        "Respond with ONLY the JSON object."
    )

    user_parts = [
        "## Skill documentation",
        skill_doc,
    ]

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(user_parts)},
    ]


def precondition_validation_prompt(
    preconditions: str,
    prompt: str,
    env_description: str,
) -> List[Dict[str, str]]:
    """Build messages for validating a test case against skill preconditions.

    Expected response: {
        "valid": true/false,
        "violations": [
            {
                "precondition_id": "pre_1",
                "explanation": "...",
                "severity": "critical" | "warning"
            }
        ],
        "summary": "..."
    }
    """
    system = (
        "You are validating whether a test case satisfies the preconditions of an "
        "AI coding agent skill.\n\n"
        "A test case consists of a PROMPT and an ENVIRONMENT DESCRIPTION. "
        "You are given a set of preconditions that must hold for the test to be valid.\n\n"
        "Check each precondition and report any violations. "
        "A test is INVALID if any critical precondition is violated. "
        "A test with only warning-level violations is still valid but flagged.\n\n"
        "Be PERMISSIVE — unusual or challenging test cases are fine as long as they "
        "don't fundamentally break the skill's ability to run. Edge cases and difficult "
        "scenarios are exactly what we want to explore.\n\n"
        "Produce a JSON object with:\n"
        '"valid": boolean — true if no critical violations\n'
        '"violations": list of violation objects (precondition_id, explanation, severity)\n'
        '"summary": 1-sentence summary\n\n'
        "Respond with ONLY the JSON object."
    )

    user_parts = [
        "## Skill preconditions",
        preconditions,
        "",
        "## Test case to validate",
        f"Prompt: {prompt}",
        f"Environment: {env_description}",
    ]

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(user_parts)},
    ]


# ============================================================
# Execution contract / verification prompts
# ============================================================

def contract_derivation_prompt(
    skill_doc: str,
) -> List[Dict[str, str]]:
    """Build messages for deriving skill-level execution contracts from documentation.

    Contracts define what a successful execution looks like for this skill in general.

    Expected response: {
        "artifact_types": ["code_modification", "new_file", "text_output", ...],
        "invariants": [
            {"id": "inv_1", "description": "...", "severity": "critical"|"warning"}
        ],
        "generic_checks": [
            {
                "id": "chk_1",
                "description": "...",
                "command": "shell command to run",
                "check_type": "compilation"|"lint"|"test"|"existence"|"custom"
            }
        ],
        "summary": "..."
    }
    """
    system = (
        "You are analyzing an AI coding agent skill to derive EXECUTION CONTRACTS — "
        "conditions that define what a successful execution looks like.\n\n"
        "A skill takes a prompt and an environment and produces artifacts (code changes, "
        "new files, text output, git commits, etc.). You need to define:\n\n"
        "1. ARTIFACT TYPES: what kinds of output does this skill typically produce?\n"
        "   Examples: code_modification, new_file, text_output, git_commit, "
        "config_change, test_file, documentation\n\n"
        "2. INVARIANTS: properties that must ALWAYS hold after a successful execution.\n"
        "   Examples: 'must not delete files not mentioned in the prompt', "
        "'modified code must be syntactically valid', 'must produce at least one artifact'\n"
        "   Severity: 'critical' (violation = definite failure) or 'warning' (suspicious)\n\n"
        "3. GENERIC CHECKS: concrete shell commands that can verify correctness.\n"
        "   These run inside the same Docker container after the skill finishes.\n"
        "   The working directory is /workspace.\n"
        "   Examples:\n"
        "   - compilation: 'python -m py_compile *.py' or 'npx tsc --noEmit'\n"
        "   - lint: 'python -m flake8 --select=E9,F63,F7,F82' (syntax errors only)\n"
        "   - test: 'pytest --tb=short -q' or 'npm test'\n"
        "   - existence: 'test -f README.md'\n"
        "   Only include checks that are GENERALLY applicable to this skill, not "
        "   test-case-specific ones. Use PLACEHOLDER for paths that vary per test.\n\n"
        "Be practical — only include checks that can actually run in a standard "
        "development container with common tools installed.\n\n"
        "Produce a JSON object with the four fields described above.\n"
        "Respond with ONLY the JSON object."
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"## Skill documentation\n{skill_doc}"},
    ]


def success_criteria_prompt(
    skill_doc: str,
    contracts: str,
    prompt: str,
    env_description: str,
) -> List[Dict[str, str]]:
    """Build messages for deriving test-case-specific success criteria.

    Given a specific (prompt, env), derive what a successful execution should produce
    and how to verify it.

    Expected response: {
        "expected_artifacts": [
            {"description": "...", "likely_path": "...", "type": "..."}
        ],
        "success_description": "...",
        "executable_checks": [
            {
                "description": "...",
                "command": "shell command",
                "expected_outcome": "exit code 0" | "output contains X" | ...
            }
        ],
        "failure_indicators": ["...", "..."]
    }
    """
    system = (
        "You are defining SUCCESS CRITERIA for a specific test case of an AI coding agent skill.\n\n"
        "You are given:\n"
        "- The SKILL documentation (what the skill does)\n"
        "- The skill's general CONTRACTS (artifact types, invariants, generic checks)\n"
        "- A specific TEST CASE: prompt + environment description\n\n"
        "Your task: define what a SUCCESSFUL execution looks like for this specific test case.\n\n"
        "Produce a JSON object with:\n\n"
        '"expected_artifacts": list of artifacts the skill should produce.\n'
        "  Each has: description, likely_path (best guess, or 'unknown'), type.\n"
        "  Don't over-specify paths — the agent may name files differently.\n\n"
        '"success_description": 1-3 sentence NL description of what success looks like.\n\n'
        '"executable_checks": list of concrete shell commands to verify success.\n'
        "  Each has: description, command (valid bash, runs in /workspace), expected_outcome.\n"
        "  These run in the SAME Docker container after the skill finishes.\n"
        "  Include checks for:\n"
        "  - Artifact existence (files created/modified)\n"
        "  - Syntactic validity (compilation, lint)\n"
        "  - Functional correctness (run tests if applicable)\n"
        "  - Semantic checks (grep for expected content if predictable)\n"
        "  Be practical — only checks that can actually run.\n\n"
        '"failure_indicators": list of strings that would indicate failure if found\n'
        "  in the agent's output or artifacts (e.g., 'error', 'traceback', 'FAIL').\n\n"
        "Respond with ONLY the JSON object."
    )

    user_parts = [
        "## Skill documentation",
        _truncate(skill_doc, 1500),
        "",
        "## Skill contracts",
        contracts,
        "",
        "## Test case",
        f"Prompt: {prompt}",
        f"Environment: {env_description}",
    ]

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(user_parts)},
    ]


def verification_judgment_prompt(
    success_criteria: str,
    execution_effects: Dict[str, Any],
    check_results: List[Dict[str, Any]],
    agent_output: Optional[str],
) -> List[Dict[str, str]]:
    """Build messages for LLM-based judgment of execution success.

    After checks have been run, the LLM makes a final judgment considering
    all evidence.

    Expected response: {
        "verdict": "pass" | "fail" | "partial" | "inconclusive",
        "confidence": 0.0-1.0,
        "artifacts_produced": ["..."],
        "issues": ["..."],
        "summary": "..."
    }
    """
    system = (
        "You are judging whether an AI coding agent skill execution was SUCCESSFUL.\n\n"
        "You are given:\n"
        "- SUCCESS CRITERIA: what was expected\n"
        "- EXECUTION EFFECTS: what files were created/modified/deleted\n"
        "- CHECK RESULTS: output of executable verification commands\n"
        "- AGENT OUTPUT: the agent's final text response (if any)\n\n"
        "Verdicts:\n"
        "- 'pass': execution clearly succeeded, artifacts are correct\n"
        "- 'fail': execution clearly failed, critical issues found\n"
        "- 'partial': some success criteria met but not all\n"
        "- 'inconclusive': cannot determine from available evidence\n\n"
        "Produce a JSON object with:\n"
        '"verdict": one of the four verdicts above\n'
        '"confidence": float 0.0-1.0\n'
        '"artifacts_produced": list of artifacts that were actually produced\n'
        '"issues": list of problems found (empty if pass)\n'
        '"summary": 1-2 sentence summary of the judgment\n\n'
        "Respond with ONLY the JSON object."
    )

    effects_parts = []
    counts = execution_effects.get("counts", {})
    if counts.get("added", 0):
        effects_parts.append(f"Files added ({counts['added']}): {execution_effects.get('filesAdded', [])}")
    if counts.get("removed", 0):
        effects_parts.append(f"Files removed ({counts['removed']}): {execution_effects.get('filesRemoved', [])}")
    if counts.get("modified", 0):
        effects_parts.append(f"Files modified ({counts['modified']}): {execution_effects.get('filesModified', [])}")
    if execution_effects.get("gitChanged"):
        effects_parts.append("Git state changed")
    effects_text = "\n".join(effects_parts) if effects_parts else "No filesystem changes detected"

    check_parts = []
    for cr in check_results:
        status = "PASS" if cr.get("passed") else "FAIL"
        check_parts.append(
            f"[{status}] {cr.get('description', '')}\n"
            f"  Command: {cr.get('command', '')}\n"
            f"  Output: {_truncate(cr.get('output', ''), 300)}"
        )
    checks_text = "\n\n".join(check_parts) if check_parts else "No executable checks were run"

    user_parts = [
        "## Success criteria",
        success_criteria,
        "",
        "## Execution effects",
        effects_text,
        "",
        "## Check results",
        checks_text,
    ]

    if agent_output:
        user_parts.extend([
            "",
            "## Agent output",
            _truncate(agent_output, 1000),
        ])

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(user_parts)},
    ]
