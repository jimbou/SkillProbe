
# 📄 `extract_steps.py` — Documentation

## 🎯 Purpose

Convert a **raw session trace (`.jsonl`)** into a structured list of **execution steps**.

> Each step = one **tool interaction cycle**:
>
> ```
> (user → assistant → tool → observation → effects → assistant)
> ```

Output:

```
session.jsonl → session.steps.json
```

---

# 🧠 Conceptual Model

The script extracts:

[
\text{Step} = (\text{context}, \text{action}, \text{observation}, \text{effects}, \text{response})
]

Where:

* **context** = user + assistant reasoning before tool
* **action** = tool call
* **observation** = tool output
* **effects** = filesystem/env changes
* **response** = assistant after tool

---

# ⚙️ How it works (pipeline)

## 1. Load session

```python
entries = []
by_id = {}
```

* Reads `.jsonl` line-by-line
* Builds:

  * ordered list (`entries`)
  * id → object map (`by_id`)

---

## 2. Extract global metadata

```python
provider
model
thinking_level
cwd
```

Collected from:

* `"model_change"`
* `"thinking_level_change"`
* `"session"`

These are attached to **every step**.

---

## 3. Core logic: detect steps

The key trigger:

```python
if entry["type"] == "message" and role == "toolResult"
```

👉 Every **toolResult = one step**

---

## 4. Build step by linking messages

For each toolResult:

### (A) Assistant BEFORE (tool call)

```python
assistant_before = parent(toolResult)
```

Contains:

* reasoning (`thinking`)
* tool calls

---

### (B) User (optional)

```python
user_entry = parent(assistant_before)
```

Only if role == `"user"`

---

### (C) State diff (optional)

```python
state_diff = child(toolResult)
```

Represents:

* file changes
* environment changes

---

### (D) Assistant AFTER

Two cases:

#### With state_diff:

```
toolResult → state_diff → assistant
```

#### Without:

```
toolResult → assistant
```

---

# 🧩 Step structure (output)

Each step looks like:

```json
{
  "stepId": "...",
  "status": "success | tool_error",

  "provider": "...",
  "model": "...",
  "thinkingLevel": "...",
  "cwd": "...",

  "userText": "...",
  "thoughtBefore": "...",

  "action": {
    "id": "...",
    "name": "bash",
    "arguments": {...}
  },

  "observation": {
    "toolName": "...",
    "isError": false,
    "rawText": "..."
  },

  "effects": {...},

  "thoughtAfter": "...",
  "finalText": "..."
}
```

---

# 🔍 Field-by-field meaning

## 🔹 `stepId`

```python
tool_call_id
```

Unique ID of the tool call.

---

## 🔹 `status`

```python
"tool_error" if isError else "success"
```

---

## 🔹 `action`

Extracted from assistant BEFORE:

```python
get_tool_call(...)
```

Includes:

* tool name
* arguments (raw)

---

## 🔹 `thoughtBefore`

From assistant BEFORE:

```python
"type": "thinking"
```

This is the **reasoning that led to the action**.

---

## 🔹 `observation`

From toolResult:

```python
{
  "toolName": ...,
  "isError": ...,
  "rawText": ...
}
```

---

## 🔹 `effects`

From `state_diff` (if exists):

```python
{
  "counts": {added, removed, modified},
  "filesAdded": [...],
  "gitChanged": ...
}
```

If no diff → empty.

---

## 🔹 `thoughtAfter`

From assistant AFTER:

* reasoning after seeing observation

---

## 🔹 `finalText`

From assistant AFTER:

* actual user-facing output

---

# 🧰 Helper functions

## `get_text_from_message`

Extracts:

```python
"type": "text"
```

→ human-readable response

---

## `get_thinking_text`

Extracts:

```python
"type": "thinking"
```

→ reasoning trace

---

## `get_tool_call`

Extracts:

```python
"type": "toolCall"
```

→ action

---

## `empty_effects`

Default when no diff exists.

---

# 🔁 Important design choices

## 1. Step = toolResult-centered

This is key:

> You define steps around **environment interaction**, not assistant messages.

---

## 2. Only ONE tool per step

Even if assistant calls multiple tools:

```json
toolCall A
toolCall B
toolCall C
```

Each toolResult → separate step.

---

## 3. State diff is optional

The pipeline supports:

* pure reasoning steps
* environment-changing steps

---

## 4. Full reasoning preserved

You keep:

```python
thinking_before
thinking_after
```

So this script already supports your goal:

> full reasoning trace + full response

---

# ⚠️ Limitations (important)

## 1. O(N²) scan

```python
for candidate in entries:
```

Used repeatedly → inefficient for large traces.

---

## 2. Only first matching state_diff

```python
break
```

Assumes 1 diff per tool → OK but implicit.

---

## 3. Tool call matching is shallow

```python
get_tool_call(...)
```

* does not normalize arguments
* no placeholder logic here

---

## 4. No grouping into trajectories

Output is flat:

```json
[step1, step2, step3]
```

No explicit linking beyond IDs.

---

# 🧠 How this fits your pipeline

This script is:

```
session.jsonl
   ↓
extract_steps.py
   ↓
steps.json   ← (THIS)
   ↓
trace_tree builder
   ↓
trace_tree.json
```

So:

> **steps = raw transitions**
>
> **tree = compressed abstraction**

---

# 🚀 What you might want next

If you want to push this further (and you probably should):

## 1. Normalize actions (like you did later)

→ integrate placeholder mapping here

## 2. Add:

```python
"fullAssistantBefore": ...
"fullAssistantAfter": ...
```

(not just text/thinking split)

## 3. Add step ordering / trajectory ID

## 4. Precompute:

* action signature
* observation type
* reasoning label (early)

---
