
# Usage

### 1. Print execution trace (best default)

```bash
python pretty_trace_tree.py trace_tree.json
```

---

### 2. Print only states

```bash
python pretty_trace_tree.py trace_tree.json --mode states
```

---

### 3. Print only transitions

```bash
python pretty_trace_tree.py trace_tree.json --mode transitions
```

---

### 4. Print everything

```bash
python pretty_trace_tree.py trace_tree.json --mode all
```

---

### 5. Print a single execution

```bash
python pretty_trace_tree.py trace_tree.json --exec-id exec_xxx
```

---

# Example Output (what you’ll see)

```
================================================================================
EXECUTION: exec_a1b2c3
================================================================================
model=glm-5  provider=closeai
cwd=/home/jim/pi-mono
prompt: what is the repo /home/jim/cottonttail

[STATE 0] state_abc123
  └─ action: bash(...)
     reason: initial_repo_structure_exploration
     guard : observation_is_error, obs_contains_not_found
     thought: The user wants to know about the repository...
     observation: ERROR → No such file or directory

[STATE 1] state_def456
  └─ action: bash(...)
     reason: handle_nonexistent_directory_alternative_search
     guard : thought_mentions_spelling_repair
     observation: cottontail

[STATE 2] state_ghi789
  └─ action: bash(...)
     reason: explore_correct_repo_directory_structure
     guard : ∅
     observation: total 3284420 ...

[FINAL STATE] state_xyz000

Final response:
Summary: Cottontail is an LLM-powered concolic execution engine...
```

---

# Why this is important (for your research)

This pretty print lets you **visually validate**:

* state abstraction correctness
* transition grouping
* guard extraction quality
* reasoning → action alignment

You’ll quickly spot:

* bad merges
* missing diffs
* wrong state abstraction
* noisy guards

---

# Next (highly recommended)

The next thing you’ll want is:

### 1. Graph visualization (DOT / Graphviz)

→ visualize the state graph

### 2. Diff-aware visualization

→ highlight transitions that modify environment

### 3. Guard clustering view

→ see equivalence classes

