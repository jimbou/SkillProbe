
# `enrich_session.py` — Documentation

## Overview

`enrich_session.py` enriches a raw **agent session trace (`.jsonl`)** by injecting **state-diff events** after each tool execution.

These diffs capture:

* filesystem changes (added / removed / modified files)
* environment or git changes (if present)
* a short human-readable summary

It also rewires the execution graph so that:

* assistant messages depend on the **diff**, not just the raw tool output

---

## Input

### 1. Session file (required)

A `.jsonl` file containing agent events:

```bash
python enrich_session.py session.jsonl
```

Each line is a JSON object, typically:

* `message` (user / assistant / toolResult)
* `model_change`, etc.

---

### 2. Diff directory (implicit)

The script reads diffs from:

```bash
~/.pi/agent/.pi-traces/
```

Files must follow the pattern:

```
diff-<tool_call_id>.json
```

Each diff file corresponds to a tool call.

---

## Output

Produces:

```bash
session.enriched.jsonl
```

This file:

* contains all original events
* plus injected `state_diff` events
* plus updated parent relationships

---

## Processing Pipeline

### Step 1 — Load diffs

```python
diffs[tool_call_id] = diff_json
```

All diff files are indexed by:

```
tool_call_id = filename without "diff-" and ".json"
```

---

### Step 2 — Scan session

The script iterates over all entries.

Whenever it finds:

```json
"type": "message",
"role": "toolResult"
```

it:

1. extracts `toolCallId`
2. checks if a diff exists
3. if yes → injects a `state_diff` entry

---

### Step 3 — Create `state_diff`

Each diff becomes:

```json
{
  "type": "state_diff",
  "id": "diff-<toolCallId>",
  "parentId": "<toolResult message id>",
  "timestamp": "<same as toolResult>",
  "toolCallId": "...",
  "toolName": "...",
  "cwd": "...",
  "command": "...",
  "summary": "...",
  "counts": { "added": 0, "removed": 0, "modified": 0 },
  "filesAdded": [...],
  "filesRemoved": [...],
  "filesModified": [...],
  "gitChanged": false,
  "envChanged": false,
  "git": ...,
  "env": ...
}
```

---

### Step 4 — Summary generation

A human-readable summary is computed:

| Case          | Example                           |
| ------------- | --------------------------------- |
| Only added    | `Added file1, file2`              |
| Only removed  | `Removed file1`                   |
| Only modified | `Modified file1`                  |
| Mixed         | `Changed 3 file(s): file1, file2` |
| None          | `No file changes`                 |

---

### Step 5 — Rewiring graph

Originally:

```
toolResult → assistant
```

After enrichment:

```
toolResult → state_diff → assistant
```

This is done by:

```python
if previous entry is state_diff:
    assistant.parentId = state_diff.id
```

---

## Why this matters (conceptually)

This transforms your trace from:

```
action → observation → reasoning
```

into:

```
action → observation → environment change → reasoning
```

This is **critical** for:

* state-based reasoning (your Hoare-style framing)
* causal analysis of tool effects
* learning guards / transitions
* building execution graphs (like your trace tree)

---

## Example Transformation

### Before

```json
toolResult (ls)
assistant (next step)
```

### After

```json
toolResult (ls)
state_diff (No file changes)
assistant (next step)
```

---

## Key Design Choices

### 1. Diff is attached to toolResult

* `parentId = toolResult.id`
* preserves causal ordering

### 2. Timestamp reuse

```python
diff_timestamp = entry["timestamp"]
```

* ensures no artificial ordering artifacts

### 3. Non-destructive

* original trace is preserved
* enrichment is additive

---

## Limitations / Things to Improve

### 1. Missing diffs

If no diff file exists:

* nothing is injected
* silent fallback

You may want:

```python
else:
    inject "unknown change"
```

---

### 2. Summary is heuristic

Currently:

* only first 3 files shown
* no semantic grouping

---

### 3. No normalization

Paths are raw → should ideally reuse your:

* `PLACEHOLDER_X` system

---

### 4. No merging across tools

Each tool call produces an independent diff:

* no higher-level state aggregation

---

## Suggested Extensions (relevant to your research)

### A. Semantic diff types

Instead of:

```json
"summary": "Modified file1"
```

you could infer:

* "compiled project"
* "updated config"
* "ran test suite"

---

### B. State abstraction

Map diffs to symbolic effects:

```
FS_clean → FS_modified
Repo_loaded → Repo_indexed
```

---

### C. Guard learning

You now have:

```
(tool, observation, diff) → next action
```

This is exactly what you need for:

* transition clustering
* guard inference

---

## TL;DR

This script:

* **injects environment state transitions into your trace**
* **connects tool effects to reasoning steps**
* **turns raw logs into structured execution graphs**

