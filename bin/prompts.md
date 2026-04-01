# prompts.py — LLM Prompt Templates

## Overview

Central library of all LLM prompt templates used across the SkillProbe pipeline. Each function builds a `[{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]` message list suitable for `chat_completion_json()` or `chat_completion()`.

---

## Prompt Categories

### Trace Analysis

Used by `build_trace_tree.py` during tree construction.

| Function | Input | Output | Purpose |
|----------|-------|--------|---------|
| `reason_distillation_prompt` | thought, action, observation, user_text | `{reason_label, explanation}` | Distill WHY the agent chose an action |
| `guard_extraction_prompt` | thought, action, observation, user_text, effects | `{prompt_characteristics, environment_characteristics, test_features, combined_explanation}` | Extract guard conditions for a transition |
| `transition_similarity_prompt` | reason_a/b, guard_a/b, thought_a/b | `{similar, confidence, explanation}` | Judge if two transitions are the same |

### Concolic Exploration

Used by `concolic_explore.py` during hypothesis generation and test mutation.

| Function | Input | Output | Purpose |
|----------|-------|--------|---------|
| `guard_negation_prompt` | prefix, transition, existing_outgoing | `{negated_test_features, negated_prompt_characteristics, negated_environment_characteristics, predicted_alternative_action}` | Generate the logical opposite of a guard |
| `guard_mutation_prompt` | prefix, transition, mutation_target | `{mutated_test_features, what_changed}` | Change one characteristic of a guard |
| `guard_cross_pollination_prompt` | target_prefix, target_guards, donor_guard, donor_prefix | `{applicable, adapted_test_features}` | Adapt a guard from another state |
| `guard_synthesis_prompt` | prefix, existing_transitions | `{hypotheses: [{test_features, predicted_action, ...}]}` | Imagine new transitions |
| `test_mutation_prompt` | donor_prompt, donor_env, path_reasoning, hypothesis, base_transition, preconditions | `{prompt, env_description, reasoning, confidence}` | Mutate a test case to trigger a hypothesized branch |
| `setup_script_generation_prompt` | env_description, base_setup | raw bash script (not JSON) | Generate a Docker setup script from NL env description |

### Preconditions

Used by `concolic_explore.py` for input validation.

| Function | Input | Output | Purpose |
|----------|-------|--------|---------|
| `precondition_derivation_prompt` | skill_doc | `{preconditions: [{id, description, category, severity}], summary}` | Derive validity rules from SKILL.md |
| `precondition_validation_prompt` | preconditions, prompt, env_description | `{valid, violations, summary}` | Check a test case against preconditions |

### Contracts & Verification

Used by `verify_execution.py` for output validation.

| Function | Input | Output | Purpose |
|----------|-------|--------|---------|
| `contract_derivation_prompt` | skill_doc | `{artifact_types, invariants, generic_checks, summary}` | Derive success rules from SKILL.md |
| `success_criteria_prompt` | skill_doc, contracts, prompt, env_description | `{expected_artifacts, success_description, executable_checks, failure_indicators}` | Define per-test success expectations |
| `verification_judgment_prompt` | success_criteria, execution_effects, check_results, agent_output | `{verdict, confidence, artifacts_produced, issues, summary}` | Judge execution success |

---

## Helper Functions

| Function | Purpose |
|----------|---------|
| `_truncate(text, max_len)` | Truncate text with `... (N chars truncated)` suffix |
| `_truncate_json(obj, max_len)` | JSON-serialize and truncate |
| `_fmt_prefix(prefix)` | Format a state prefix as readable action sequence |
| `_fmt_guard(guard)` | Format a guard dict for display |
| `_fmt_transition(transition)` | Format a transition dict for display |

---

## Design Principles

- **All prompts end with "Respond with ONLY the JSON object"** (except `setup_script_generation_prompt` which returns raw bash)
- **System message** defines the task and output format
- **User message** provides the specific data
- **Truncation** is applied to prevent exceeding context limits — thoughts/observations are truncated to 300-1000 chars
- **Guard formatting** separates `_`-prefixed metadata (prompt/env characteristics, explanation) from top-level test features
