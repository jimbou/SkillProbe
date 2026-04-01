# concolic_explore.py — Concolic Exploration Engine

## Overview

Implements the SkillProbe concolic exploration loop: systematically generates new test cases to expand the agent trace tree by hypothesizing new transitions at under-explored states, generating mutated tests, executing them, and merging results.

---

## Pipeline

```
Load/derive skill preconditions (once)
→ Score states → Select state → Hypothesize transitions → Collect path constraints
→ Phase 1: Mutate (prompt, NL env) [preconditions injected into prompt]
→ Validate against preconditions → Phase 2: Generate setup script
→ Execute in Docker → Merge trace → Checkpoint
```

Each iteration may generate multiple hypotheses for a single state, producing multiple new test cases.

---

## State Scoring

All states in the trace tree are scored using a weighted combination of signals:

```
score(s) = w_fan / (1 + fan_out)
         + w_visit / (1 + visit_count)
         + w_depth / (1 + depth)
         + w_error * error_proximity
         + w_fresh * freshness
         + w_diversity * guard_gap
```

### Signals

| Signal | Formula | Intuition |
|--------|---------|-----------|
| `fan_out` | Number of outgoing transitions | Fewer edges = less explored |
| `visit_count` | `len(state.executions)` | Fewer visits = less tested |
| `depth` | `len(state.prefix)` | Shallower = cheaper to reach |
| `error_proximity` | Fraction of outgoing transitions with error guards | Near errors = interesting |
| `freshness` | 1.0 if discovered in last N iterations | Frontier bonus |
| `guard_gap` | `1 - (distinct_guard_clusters / (fan_out + 1))` | Low diversity = more to discover |

### Default Weights

```python
fan=3.0, visit=2.0, depth=1.0, error=2.0, fresh=1.5, diversity=1.0
```

All weights are overridable via `--w-fan`, `--w-visit`, etc.

### Selection Strategy

| Strategy | Behavior |
|----------|----------|
| `weighted` (default) | Weighted random sampling from top-k scored states |
| `greedy` | Always pick the highest-scored state |
| `random` | Uniform random (ablation baseline) |

---

## Transition Hypothesis Generation

From the selected state, the engine generates candidate new transitions using four strategies.

### Strategy Priority (under `--strategy auto`)

1. **Negate** — Flip an existing outgoing transition's guard. Targets the transition with the fewest instances (least confirmed). Tracked in history to avoid re-negating.

2. **Mutate** — Change one characteristic (prompt or environment) while preserving the rest. Targets the least-mutated transition. Capped at 3 mutations per transition.

3. **Cross-pollinate** — Find a guard from a different state's outgoing transition and adapt it. LLM judges whether the borrowed guard makes sense at the current state.

4. **Synthesize** — Open-ended LLM generation: "given this state prefix and existing transitions, what other transitions could exist?" Most creative but least constrained.

### TransitionHypothesis

```python
@dataclass
class TransitionHypothesis:
    source_state: str
    strategy: str           # "negate"|"mutate"|"cross_pollinate"|"synthesize"
    base_transition_id: str?  # transition being negated/mutated
    hypothesized_guard: dict  # new guard characteristics
    hypothesized_prompt_chars: list[str]
    hypothesized_env_chars: list[str]
    explanation: str
```

---

## Path Constraint Accumulation

To generate a test that reaches a target state and takes a new transition, we collect the **reasoning chain** — all transition guards and agent reasoning along the path from root to the target state.

```python
constraints = collect_path_constraints(tree, target_state_id, execution_id, hypothesis)
```

Each constraint has a **polarity**:
- `"satisfy"` — guards on the path to the target state (must hold for the agent to reach this state)
- `"violate"` — the base transition's guard (must NOT hold, to force the agent onto a different branch)

The path is traced using the donor execution's `traversed_transitions` list.

---

## Skill Preconditions

Before the exploration loop starts, preconditions are loaded or derived for the skill being tested. These define what makes a test case fundamentally valid.

### How it works

1. **Check for existing preconditions**: looks for `preconditions.md` in the skill directory (next to `SKILL.md`)
2. **Derive if missing**: reads `SKILL.md` and asks the LLM to derive preconditions
3. **Store for reuse**: saves as `preconditions.md` so subsequent runs skip derivation

### Precondition categories

| Category | Examples |
|----------|----------|
| `environment` | Required tools installed (git, python), filesystem not corrupted |
| `prompt` | Request must be within the skill's scope |
| `runtime` | Network access if needed, sufficient permissions |

### Severity levels

- **critical** — violating this makes the test completely invalid (rejected before execution)
- **warning** — violating this is questionable but potentially interesting (test proceeds with a warning)

### Integration into the loop

Preconditions are used in two places:

1. **Injected into the test mutation prompt** — so the LLM generates valid tests from the start
2. **Post-generation validation** — the generated test is checked against preconditions before spending resources on Docker execution. Tests with critical violations are rejected.

### Example preconditions.md

```markdown
# Skill Preconditions

This skill inspects repository structure and suggests edits. It requires a workspace with files to inspect.

- **[CRITICAL]** (runtime) `pre_1`: The agent runtime (bash, file tools) must be functional
- **[CRITICAL]** (environment) `pre_2`: The workspace must contain at least one file or directory to inspect
- **[WARNING]** (prompt) `pre_3`: The prompt should ask for something related to code inspection or editing
```

---

## Two-Phase Test Generation

### Phase 1: Mutate prompt + NL environment description

The LLM receives:
- The **donor test case** (prompt + NL env description)
- The **reasoning chain** — ordered step-by-step reasoning along the path to the target state
- The **existing transition** — what the agent did next (to be changed)
- The **hypothesis** — what we want the agent to do instead
- The **skill preconditions** (if available) — constraints the test must respect

The LLM produces a minimally-mutated `(prompt, env_description)` pair that satisfies preconditions.

### Phase 1.5: Validate against preconditions

The generated `(prompt, env_description)` is validated against skill preconditions:
- **Critical violation** → test is rejected, no execution
- **Warning violations** → test proceeds with warnings logged
- **No violations** → test proceeds normally

### Phase 2: Generate setup script

The LLM receives:
- The new NL environment description
- The donor's setup script (as a reference to adapt)

The LLM produces a bash setup script that realizes the new environment.

This three-step approach (generate → validate → realize) keeps mutation at the semantic level, catches invalid tests before Docker execution, and only drops to bash at the end.

---

## Exploration History

Tracks state across iterations:

| Field | Purpose |
|-------|---------|
| `iterations` | Full log of each iteration (state, hypothesis, results) |
| `negated_transitions` | Set of transition IDs already negated |
| `mutated_transitions` | Map of transition ID → mutation count |
| `recent_new_states` | Rolling window for freshness scoring |

Serialized to `exploration_history.json`. Supports `--resume` for continuing exploration.

---

## CLI

```bash
# Basic exploration
python bin/concolic_explore.py ./trace_tree.json \
  --store-dir ./test_cases \
  --skill ~/.pi/agent/skills/my-skill \
  --max-iterations 20

# Full options
python bin/concolic_explore.py ./trace_tree.json \
  --store-dir ./test_cases \
  --skill ~/.pi/agent/skills/my-skill \
  --output-dir ./exploration_output \
  --max-iterations 50 \
  --top-k 5 \
  --max-hypotheses 3 \
  --strategy auto \
  --state-selection weighted \
  --model closeai/glm-5 \
  --image pi-trace:latest \
  --skill-cmd "my-skill inspect this repo" \
  --freshness-window 10 \
  --w-fan 3.0 --w-visit 2.0 --w-depth 1.0 \
  --w-error 2.0 --w-fresh 1.5 --w-diversity 1.0

# Resume from checkpoint
python bin/concolic_explore.py ./trace_tree.json \
  --store-dir ./test_cases \
  --skill ~/.pi/agent/skills/my-skill \
  --resume ./exploration_output/exploration_history.json

# Ablation: random baseline
python bin/concolic_explore.py ./trace_tree.json \
  --store-dir ./test_cases \
  --skill ~/.pi/agent/skills/my-skill \
  --strategy random --state-selection random
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `trace_tree` | (required) | Path to existing `trace_tree.json` |
| `--store-dir` | (required) | Path to test case store directory |
| `--skill` | (required) | Path to skill directory (mounted in Docker) |
| `--output-dir` | `<store>/exploration_output` | Where to save history and artifacts |
| `--max-iterations` | 50 | Maximum exploration iterations |
| `--top-k` | 5 | Number of top-scored states to sample from |
| `--max-hypotheses` | 3 | Max hypotheses per state per iteration |
| `--strategy` | `auto` | Hypothesis strategy: `auto`, `negate`, `mutate`, `cross_pollinate`, `synthesize`, `random` |
| `--state-selection` | `weighted` | State selection: `weighted`, `greedy`, `random` |
| `--model` | `closeai/glm-5` | Model for agent execution |
| `--image` | `pi-trace:latest` | Docker image |
| `--skill-cmd` | (none) | Skill command override |
| `--resume` | (none) | Path to `exploration_history.json` |
| `--freshness-window` | 10 | How many recent iterations count for freshness |
| `--w-*` | (see defaults) | Weight overrides for scoring signals |

---

## Ablation Support

Maps directly to proposal ablations:

| Ablation | CLI flags |
|----------|-----------|
| Random guard selection | `--strategy random` |
| Random state selection | `--state-selection random` |
| No branch hypothesis | `--strategy random --max-hypotheses 1` |
| No prompt mutation | (flag on test_mutation_prompt — prompt-only mode) |
| No environment mutation | (flag on test_mutation_prompt — env-only mode) |

---

## Dependencies

- `build_trace_tree.py` — data structures (`TraceTree`, `State`, `Transition`, etc.), `build_trace_tree_from_enriched_jsonl` for merging
- `test_store.py` — test case storage and donor lookup
- `verify_execution.py` — skill contracts, success criteria derivation, post-execution verification
- `llm_client.py` — `chat_completion_json` and `chat_completion` for LLM calls
- `prompts.py` — prompt templates for guard negation/mutation/synthesis, test generation, preconditions, contracts, and verification
- `run-test-case.sh` — Docker-based test execution

---

## Output

Each iteration produces:

1. **Updated trace tree** — merged with new execution (saved to `trace_tree.json`)
2. **New test case** — stored in `<store_dir>/tc_iter<N>_hyp<M>/` with `criteria.json` and `verification.json`
3. **Exploration history** — saved to `<output_dir>/exploration_history.json` (includes verification verdicts)
4. **Console log** — state scores, hypotheses, mutations, verification results, new states discovered
