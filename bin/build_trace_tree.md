

# Trace Tree Builder (`build_trace_tree.py`)

## Overview

`build_trace_tree.py` constructs a **canonical execution trace tree** from a `pi` agent session (`enriched.jsonl`).

The output is a structured graph consisting of:

* **States** → abstract prefixes of tool calls
* **Transitions** → reasoning-driven steps between states
* **Executions** → concrete runs mapped onto the graph

This implements the formal model:

* ( S = \langle \alpha_1, \dots, \alpha_k \rangle )
* ( T = (S, \phi, o, S') )

where:

* ( \alpha_i ) = abstract tool calls
* ( \phi ) = guard (derived from reasoning + observation)
* ( o ) = observation + environment effects

---

## Input

### Required

```
enriched.jsonl
```

This is the **canonical trace output** from your `pi-trace-run` pipeline.

It contains:

* user messages
* assistant reasoning (`thinking`)
* tool calls
* tool results
* `state_diff` events (filesystem / git / env changes)

---

## Output

The script produces:

```
<session>.trace_tree.json
```

Structure:

```json
{
  "states": { ... },
  "transitions": { ... },
  "executions": { ... }
}
```

---

## Core Concepts

### 1. State

A state is an **abstract prefix of tool calls**.

```python
State:
    id: str
    prefix: List[AbstractAction]
```

Example:

```json
[
  {"tool_type": "bash", "arg_schema": {"command": {"slot": "VAR_1"}}},
  {"tool_type": "read", "arg_schema": {"path": {"slot": "VAR_2"}}}
]
```

#### Key properties:

* arguments are **abstracted into slots** (`VAR_1`, `VAR_2`)
* preserves **positional consistency**
* ignores concrete file names

---

### 2. Transition

A transition connects two states:

```python
Transition:
    source_state
    target_state
    action_schema
    representative_reason
    representative_guard
    instances[]
```

Each transition aggregates multiple concrete executions.

---

### 3. Transition Instance

A single observed execution of a transition:

```python
TransitionInstance:
    thought_before
    reason_label
    guard_features
    observation
    effects
    thought_after
    final_text
```

This is the **ground truth data** for learning guards.

---

### 4. Execution

A full run of the agent:

```python
ExecutionRecord:
    id
    prompt
    visited_states[]
    traversed_transitions[]
```

---

## Pipeline

### Step 1 — Load Event Graph

```python
EventGraph.from_jsonl(...)
```

Builds:

* `id → event`
* `parent → children`

This reconstructs the full session tree.

---

### Step 2 — Extract Tool Steps

Function:

```python
extract_tool_steps(graph)
```

Reconstructs canonical steps from raw events:

Each step corresponds to:

```
assistant (thinking + toolCall)
→ toolResult
→ optional state_diff
→ optional assistant follow-up
```

Important:

* Multiple tool calls in one assistant message are handled correctly
* Each toolCall → toolResult pair becomes one step

---

### Step 3 — Build States

For each execution:

1. Start with empty prefix
2. Append tool calls sequentially
3. Abstract arguments
4. hash → state id

```python
state_id = hash(abstract_prefix)
```

---

### Step 4 — Build Transitions

For each step:

```
S  --(action, reason, guard)-->  S'
```

Where:

#### Action schema

Abstracted tool call:

```json
{
  "tool_type": "bash",
  "arg_schema": {...}
}
```

#### Reason (φ)

Derived from reasoning + observation via LLM-based distillation:

```python
distill_reason(thought_before, observation_text, action, observation, user_text)
```

By default, this calls `closeai/deepseek-chat` to read the full reasoning trace and produce a structured reason label. The LLM returns:

```json
{"reason_label": "explore_repo_structure", "explanation": "The agent needed to understand..."}
```

Examples of LLM-generated labels:

* `initial_repo_structure_exploration`
* `handle_nonexistent_directory_alternative_search`
* `understand_project_purpose_and_scope`
* `run_tests_to_verify_fix`

A heuristic fallback (`distill_reason_heuristic`) is used when:
* `--no-llm` flag is passed
* the LLM call fails (timeout, rate limit, etc.)

Results are cached by `hash(thought_before, action_name)` to avoid redundant calls for identical reasoning traces.

#### Guard features (φ)

Extracted via LLM by default. The guard captures what characteristics of the prompt and environment caused this transition:

```json
{
  "prompt_references_path": true,
  "path_exists": false,
  "similar_path_available": true,
  "_prompt_characteristics": ["user_provides_absolute_path", "prompt_contains_typo_in_path"],
  "_environment_characteristics": ["target_directory_does_not_exist", "similarly_named_directory_exists"],
  "_combined_explanation": "The prompt references a nonexistent path with a typo..."
}
```

Top-level keys (without `_` prefix) are test features used for similarity comparison.
Keys with `_` prefix store rich metadata for downstream use (test generation, hypothesis).

With `--no-llm`, a simpler heuristic produces boolean features like `observation_is_error`, `obs_contains_not_found`.

---

### Step 5 — Merge Transitions

Transitions are merged if:

```python
same source state
same target state
same action schema
similar guard (>= ε)
```

Similarity:

```python
guard_similarity(g1, g2)
```

(Currently equality ratio on test feature keys, skipping `_`-prefixed metadata keys. Semantic similarity is a planned future improvement.)

---

## Why `enriched.jsonl` is used

This is critical.

### `enriched.jsonl` preserves:

* full event ordering
* parent-child relationships
* multi-tool emissions from a single reasoning step
* state_diff insertion
* exact reasoning blocks

### `steps.json` loses:

* grouping of tool calls
* causal structure
* branching possibilities

→ Therefore:

```
enriched.jsonl = canonical source
steps.json     = derived view
```

---

## Running the Script

### With LLM-based reason distillation (default)

Requires `CLOSE_API_KEY` environment variable to be set.

```bash
.venv/bin/python build_trace_tree.py \
  /path/to/raw.enriched.jsonl \
  --out trace_tree.json
```

### Without LLM (heuristic fallback)

```bash
.venv/bin/python build_trace_tree.py \
  --no-llm \
  /path/to/raw.enriched.jsonl \
  --out trace_tree.json
```

Output:

```
trace_tree.json
states=...
transitions=...
executions=...
```

---

## Design Decisions

### 1. Abstract states instead of concrete traces

Prevents explosion of:

* file paths
* prompt variations

---

### 2. Guard = LLM-extracted test characteristics

Guards decompose into prompt and environment characteristics:

* `_prompt_characteristics` — what about the user input drives this transition
* `_environment_characteristics` — what about the repo/filesystem state drives it (can be empty = unconstrained)
* `test_features` — flat comparable dict for similarity and merging

---

### 3. Transitions store full instances

Important for:

* learning guards
* generating counterfactuals
* debugging

---

### 4. No similarity learning yet

Currently:

```python
guard_similarity = simple equality ratio
```

Planned:

* embedding-based similarity
* learned equivalence classes

---

## Dependencies

* `openai` Python package (installed in `.venv/`)
* `CLOSE_API_KEY` environment variable (for LLM calls via closeai)
* Sibling modules: `llm_client.py`, `prompts.py` (in `bin/`)

---

## Limitations (Current)

1. **Guard similarity is shallow**

   * equality ratio on test feature keys
   * no semantic similarity (embedding or LLM-as-judge) yet

2. **No cross-run merging yet**

   * tree is built per execution set
   * incremental update not implemented

3. **No branch hypothesis generation yet**

---

### 2. Add incremental update

```python
load tree
insert new execution
merge transitions
```

---

### 3. Add branch hypothesis generation

* invert guards
* mutate assumptions
* reuse guards from other transitions

---

### 4. Add concolic test generator

Solve:

[
\phi_2(x,E) = 1 \land \phi_1(x,E) = 0
]

---

## Summary

This script converts raw agent traces into:

```
Execution traces → Abstract states → Transition graph
```

It is the **foundation layer** for:

* structural agent evaluation
* behavioral equivalence
* concolic workflow exploration

---
