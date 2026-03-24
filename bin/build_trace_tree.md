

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

Derived from reasoning + observation:

```python
distill_reason(...)
```

Examples:

* `path_missing`
* `recover_by_name_search`
* `inspect_repository`

#### Guard features

Structured predicate inputs:

```python
{
  "observation_is_error": true,
  "obs_contains_not_found": true,
  "files_modified": 0,
  ...
}
```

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

(Currently simple equality ratio — placeholder)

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

```bash
python build_trace_tree.py \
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

### 2. Guard = structured features

Instead of raw text:

* enables clustering
* supports concolic solving later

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

## Limitations (Current)

1. **Reason extraction is heuristic**

   * based on keyword matching
   * should be replaced with LLM-based distillation

2. **Guard features are shallow**

   * no semantic understanding of environment yet

3. **No cross-run merging yet**

   * tree is built per execution set
   * incremental update not implemented

4. **No branch hypothesis generation yet**

---

## Next Steps (Recommended)

### 1. Improve guard extraction

* map reasoning → structured predicates
* use LLM or rule templates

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
