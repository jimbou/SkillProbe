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
