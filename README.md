
# pi-trace-tools

A lightweight toolkit for tracing and analyzing LLM agent executions.

This repository provides a pipeline that transforms raw session logs from the `pi` coding agent into structured representations of agent behavior, including reasoning traces, tool calls, environment effects, and abstract state-transition trees.

---

## Overview

The pipeline converts a raw execution:

```

user → assistant → tool → observation → response

```

into structured artifacts:

```

raw session
→ enriched session (with environment diffs)
→ step-level trace
→ state-transition tree

````

This enables analysis of:
- reasoning patterns
- tool usage
- environment interactions
- behavioral equivalence across runs

---

## Pipeline

### 1. Run traced agent

```bash
pi-trace-run --print -- "your prompt"
````

This produces:

* raw session
* enriched session
* extracted steps

---

### 2. Enrich session

```bash
python bin/enrich_session.py session.jsonl
```

Adds:

* `state_diff` events
* filesystem / environment changes

---

### 3. Extract steps

```bash
python bin/extract_steps.py session.enriched.jsonl
```

Produces structured steps:

```
(context, action, observation, effects, response)
```

---

### 4. Build trace tree

```bash
python bin/build_trace_tree.py session.steps.json
```

Constructs:

* abstract states (tool sequences)
* transitions (reason + outcome)
* execution traces

---

### 5. Pretty print

```bash
python bin/pretty_trace_tree.py trace_tree.json
```

---

## Structure

```
bin/            # core scripts
extensions/     # pi extensions (environment tracing)
skills/         # optional agent skills
```

---

## Key Concepts

### State

A state is an abstract prefix of tool calls:

```
S = ⟨α₁, α₂, ..., αₖ⟩
```

where each α is a tool invocation schema.

---

### Transition

A transition captures why the agent moves between states:

```
T = (S, φ, o, S')
```

* φ: guard (reason)
* o: observation / outcome

---

### Step

Each step corresponds to one tool interaction:

```
Step = (thought_before, action, observation, effects, thought_after)
```

---

## Use Cases

* analyzing agent reasoning behavior
* comparing execution traces across runs
* identifying failure patterns
* building concolic-style test generation for agents
* evaluating tool usage strategies

---

## Notes

* Designed for research and experimentation
* Works with reasoning-enabled models (e.g., GLM-5, Qwen)
* Assumes `pi` agent environment

---

## Future Work

* guard extraction and normalization
* transition merging via similarity
* automated test generation (concolic exploration)
* visualization of trace trees


---
