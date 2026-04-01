# SkillProbe Architecture

A guide for newcomers: how the system works, what each piece does, and where to make changes.

---

## What is SkillProbe?

SkillProbe tests AI coding agent **skills** (reusable task modules like "fix a bug", "inspect a repo", "refactor code"). It does this by:

1. Running a skill on a test case (prompt + environment) and capturing a detailed trace
2. Abstracting the trace into a **state-transition tree** where states = tool-call sequences and transitions = the agent's reasoning for each step
3. **Concolic exploration**: systematically generating new test cases to discover new agent behaviors by hypothesizing "what if the agent reasoned differently at this point?"
4. **Verifying** whether each execution succeeded or failed

The system is analogous to concolic testing in traditional software, but operates on natural-language reasoning instead of machine code.

---

## The Big Picture

```
                          SKILL (SKILL.md)
                               |
                    +----------+----------+
                    |                     |
              preconditions.md      contracts.md
              (input validity)     (output validity)
                    |                     |
                    v                     v
    +=======================================+
    |        CONCOLIC EXPLORATION LOOP      |
    |                                       |
    |  1. Score states in trace tree        |
    |  2. Select under-explored state       |
    |  3. Hypothesize new transition        |
    |     (negate/mutate/synthesize)        |
    |  4. Generate mutated test case        |
    |     (prompt + NL env description)     |
    |  5. Validate against preconditions    |
    |  6. Generate setup script from NL env |
    |  7. Derive success criteria           |
    |  8. Execute in Docker                 |
    |  9. Run verification checks           |
    | 10. Merge trace into tree             |
    |                                       |
    +==============+========================+
                   |
                   v
    +--------------------------------------+
    |          TRACE PIPELINE              |
    |                                      |
    |  pi-trace-run (orchestrator)         |
    |       |                              |
    |       v                              |
    |  raw.jsonl (agent session)           |
    |       |                              |
    |       v                              |
    |  enrich_session.py                   |
    |  (add filesystem diffs)              |
    |       |                              |
    |       v                              |
    |  raw.enriched.jsonl                  |
    |       |                              |
    |       v                              |
    |  extract_steps.py                    |
    |  (flatten into steps)                |
    |       |                              |
    |       v                              |
    |  raw.enriched.steps.json             |
    |       |                              |
    |       v                              |
    |  build_trace_tree.py                 |
    |  (abstract into state machine)       |
    |       |                              |
    |       v                              |
    |  trace_tree.json                     |
    +--------------------------------------+
```

---

## Module Map

Each module has a `.py` file and a `.md` documentation file in `bin/`.

### Trace Pipeline (run once per execution)

| Module | What it does | When to change it |
|--------|-------------|-------------------|
| `pi-trace-run` | Bash orchestrator. Runs the agent, captures session, calls enrich + extract. | Adding new trace artifacts, changing how the agent is invoked |
| `enrich_session.py` | Injects `state_diff` events into the raw session (filesystem changes after each tool call) | Capturing new types of environment state (e.g., network, memory) |
| `extract_steps.py` | Flattens the enriched session into a list of canonical steps: (thought, action, observation, effects, response) | Changing step granularity or adding new step fields |
| `build_trace_tree.py` | Abstracts steps into a state-transition tree. States = tool-call prefixes, transitions = reasoning-labeled edges with guard conditions. Supports cross-run merging. | Changing state abstraction, transition merging logic, guard similarity |
| `pretty_trace_tree.py` | Prints a trace tree in human-readable form | Display formatting |

### LLM Infrastructure

| Module | What it does | When to change it |
|--------|-------------|-------------------|
| `llm_client.py` | Thin wrapper around OpenAI-compatible API (closeai/deepseek-chat). Provides `chat_completion()` (raw text) and `chat_completion_json()` (parsed JSON). Retry logic built in. | Changing LLM provider, adding new models, adjusting retry/timeout |
| `prompts.py` | All LLM prompt templates. Each function builds a `[{role, content}]` message list. | Adding new LLM-powered analysis steps, tuning prompt quality |

### Test Case Management

| Module | What it does | When to change it |
|--------|-------------|-------------------|
| `test_store.py` | Registry of test cases: (prompt, NL env description, setup script). Tracks which states each test triggers. CLI for seeding and querying. | Changing test case schema, adding new metadata fields |
| `run-test-case.sh` | Runs a test case in an isolated Docker container. Mounts skill, setup script, and agent config. | Changing Docker setup, adding container capabilities, modifying artifact collection |

### Concolic Exploration

| Module | What it does | When to change it |
|--------|-------------|-------------------|
| `concolic_explore.py` | The exploration engine. Scores states, generates transition hypotheses, mutates test cases, executes, verifies, and merges results. | Changing scoring weights, adding hypothesis strategies, modifying the loop |

### Verification

| Module | What it does | When to change it |
|--------|-------------|-------------------|
| `verify_execution.py` | Three-layer verification: skill contracts, test-case success criteria, post-execution checks + LLM judgment. | Adding new check types, changing verdict logic, adjusting contract derivation |

---

## Key Data Structures

### Test Case

A test case is a triple stored in the test case store:

```
(prompt, NL environment description, setup script)
```

- **prompt**: what the user asks the agent to do
- **NL env description**: natural-language description of the workspace (e.g., "Python repo with main.py, no README, git initialized")
- **setup script**: bash script that realizes the environment in Docker (LLM-generated from the NL description)

### State

An abstracted prefix of tool calls:

```
State = [action_1, action_2, ..., action_k]
```

Each action is abstracted: concrete paths replaced with `PLACEHOLDER_N`, preserving structural equivalence across runs.

### Transition

An edge between states carrying reasoning:

```
Transition = (source_state, target_state, action_schema, guard, reason)
```

- **guard**: predicate over (prompt, environment) explaining WHY this transition was taken
  - `_prompt_characteristics`: what about the prompt drove this
  - `_environment_characteristics`: what about the environment drove this
  - top-level boolean test features for similarity comparison
- **reason**: distilled label like `"explore_repo_structure"` or `"file_not_found_recovery"`

### Trace Tree

The merged state machine across all executions:

```json
{
  "states": { "state_xxx": { "prefix": [...], "executions": [...] } },
  "transitions": { "trans_yyy": { "source_state": "...", "guard": {...}, ... } },
  "executions": { "exec_zzz": { "prompt": "...", "visited_states": [...] } }
}
```

---

## Per-Skill Files

Each skill directory accumulates derived artifacts:

```
skills/my-helper/
  SKILL.md              # skill documentation (written by humans)
  preconditions.md      # auto-derived: what makes a valid test case
  contracts.md          # auto-derived: what a successful execution looks like
```

Both `preconditions.md` and `contracts.md` are derived lazily on first use and cached for subsequent runs.

---

## Per-Test-Case Files

Each test case in the store has its own directory:

```
test_cases/tc_iter2_hyp0/
  prompt.txt            # the prompt
  env_description.txt   # NL description of the environment
  setup.sh              # bash script (generated from NL description)
  criteria.json         # success criteria (derived before execution)
  verification.json     # verification result (after execution)
  manifest.json         # metadata (parent test, hypothesis, execution ID)
  output/               # pi-trace-run artifacts
    raw.jsonl
    raw.enriched.jsonl
    raw.enriched.steps.json
    pi.stdout.txt
```

---

## Prompt Templates Reference

All in `bin/prompts.py`. Each function returns a `[{role, content}]` message list.

### Trace Analysis (used by build_trace_tree.py)

| Function | Purpose | Returns |
|----------|---------|---------|
| `reason_distillation_prompt` | Why did the agent take this action? | `{reason_label, explanation}` |
| `guard_extraction_prompt` | What prompt/env conditions caused this? | `{prompt_characteristics, environment_characteristics, test_features}` |
| `transition_similarity_prompt` | Are these two transitions the same? | `{similar, confidence, explanation}` |

### Concolic Exploration (used by concolic_explore.py)

| Function | Purpose | Returns |
|----------|---------|---------|
| `guard_negation_prompt` | Flip a guard to its opposite | `{negated_test_features, predicted_alternative_action}` |
| `guard_mutation_prompt` | Change one characteristic | `{mutated_test_features, what_changed}` |
| `guard_cross_pollination_prompt` | Adapt a guard from another state | `{applicable, adapted_test_features}` |
| `guard_synthesis_prompt` | Imagine new transitions | `{hypotheses: [...]}` |
| `test_mutation_prompt` | Mutate donor test for new hypothesis | `{prompt, env_description, reasoning, confidence}` |
| `setup_script_generation_prompt` | NL env description to bash | raw bash script |

### Preconditions & Contracts (used by concolic_explore.py and verify_execution.py)

| Function | Purpose | Returns |
|----------|---------|---------|
| `precondition_derivation_prompt` | Derive input validity rules from SKILL.md | `{preconditions: [...]}` |
| `precondition_validation_prompt` | Check test case against preconditions | `{valid, violations}` |
| `contract_derivation_prompt` | Derive output validity rules from SKILL.md | `{artifact_types, invariants, generic_checks}` |
| `success_criteria_prompt` | Define per-test success expectations | `{expected_artifacts, executable_checks}` |
| `verification_judgment_prompt` | Judge execution against evidence | `{verdict, confidence, issues}` |

---

## Common Tasks

### "I want to add a new hypothesis strategy"

1. Add the strategy function in `concolic_explore.py` (follow `negate_guard` pattern)
2. Add a prompt template in `prompts.py`
3. Wire it into `generate_hypotheses()` in `concolic_explore.py`
4. Add the strategy name to the CLI `--strategy` choices

### "I want to change how states are abstracted"

Edit `abstract_action()` and `abstract_prefix()` in `build_trace_tree.py`. This affects state identity — changing it will make old trace trees incompatible.

### "I want to add a new type of verification check"

1. Add the check type in the `contract_derivation_prompt` in `prompts.py`
2. If it needs special execution logic, add a handler in `verify_execution.py`

### "I want to change the scoring formula"

Edit `score_states()` in `concolic_explore.py`. The weights are configurable via CLI (`--w-fan`, `--w-visit`, etc.).

### "I want to support a new LLM provider"

Edit `llm_client.py`. The client uses the OpenAI-compatible API format, so any provider with that interface works by changing `LLM_BASE_URL` and `CLOSE_API_KEY`.

### "I want to change what the agent runs on"

Edit `run-test-case.sh` for Docker execution, or `pi-trace-run` for local execution.

### "I want to add new fields to trace transitions"

1. Add the field to `TransitionInstance` in `build_trace_tree.py`
2. Populate it in `build_trace_tree_from_enriched_jsonl()`
3. Handle it in `TraceTree.load()` for backward compatibility

---

## Environment Variables

| Variable | Purpose | Default |
|----------|---------|---------|
| `CLOSE_API_KEY` | API key for LLM calls (closeai) | (required) |
| `LLM_BASE_URL` | Override LLM API endpoint | `https://api.openai-proxy.org/v1` |
| `LLM_MODEL` | Override LLM model | `deepseek-chat` |
| `PI_BIN` | Path to the `pi` agent binary | `pi` |
| `TRACE_BASE_DIR` | Where pi-trace-run stores run artifacts | `~/.pi/agent/.pi-traces/runs` |
