# verify_execution.py — Execution Verification

## Overview

Three-layer verification system for SkillProbe that determines whether a skill execution succeeded. Works with any skill and any artifact type by deriving expectations before execution and verifying them after.

---

## Three Layers

### Layer 1: Skill-level contracts (`contracts.md`)

Derived once per skill from `SKILL.md`. Defines general expectations:

- **Artifact types** — what the skill typically produces (code_modification, new_file, text_output, etc.)
- **Invariants** — properties that must always hold (e.g., "modified code must be syntactically valid")
- **Generic checks** — shell commands applicable to any execution of this skill

Stored as `contracts.md` next to `SKILL.md`:

```
skills/my-helper/
  SKILL.md
  preconditions.md     # input validity (from concolic_explore)
  contracts.md         # output validity (from verify_execution)
```

### Layer 2: Test-case-specific success criteria

Derived per test case before execution. Given `(prompt, env, contracts)`, produces:

- **Expected artifacts** — what should be produced (with likely paths)
- **Success description** — NL description of what success looks like
- **Executable checks** — concrete shell commands to verify this specific test case
- **Failure indicators** — strings that indicate failure in agent output

### Layer 3: Post-execution verification

After the skill runs (in the same Docker container):

1. Run executable checks from Layer 2 in the container
2. Collect execution effects (files added/modified/deleted from state diffs)
3. LLM judges all evidence → verdict

---

## Verdicts

| Verdict | Meaning |
|---------|---------|
| `pass` | Execution clearly succeeded, artifacts are correct |
| `fail` | Execution clearly failed, critical issues found |
| `partial` | Some success criteria met but not all |
| `inconclusive` | Cannot determine from available evidence |

---

## Integration with Exploration Loop

In `concolic_explore.py`, verification runs as part of each iteration:

```
1. Derive success criteria (before execution)
2. Execute skill in Docker container (container stays alive)
3. Run verification checks in same container (docker exec)
4. LLM judges results
5. Save verification result alongside test case
6. Clean up container
```

The exploration history records the verdict for each iteration, enabling analysis of pass/fail rates across exploration strategies.

---

## File Layout per Test Case

```
tc_iter1_hyp0/
  prompt.txt
  env_description.txt
  setup.sh
  criteria.json        # success criteria (derived before execution)
  verification.json    # verification result (after execution)
  manifest.json
  output/              # execution artifacts
```

---

## CLI

```bash
# Derive contracts for a skill (one-time)
python bin/verify_execution.py derive-contracts \
  --skill ./skills/my-helper

# Derive success criteria for a specific test case
python bin/verify_execution.py derive-criteria \
  --skill ./skills/my-helper \
  --prompt "inspect this repo" \
  --env-description "Python repo with main.py" \
  --out ./criteria.json

# Verify a completed execution
python bin/verify_execution.py verify \
  --skill ./skills/my-helper \
  --prompt "inspect this repo" \
  --env-description "Python repo with main.py" \
  --run-dir ./test_cases/tc_seed_0/output/2026-... \
  --working-dir /path/to/workspace \
  --out ./verification.json
```

---

## contracts.md Format

Human-readable markdown with embedded JSON for machine parsing:

```markdown
# Execution Contracts

This skill inspects repos and suggests edits.

## Artifact Types

- text_output
- code_modification

## Invariants

- **[CRITICAL]** `inv_1`: Modified code must be syntactically valid
- **[WARNING]** `inv_2`: Should produce at least one actionable suggestion

## Generic Checks

- `chk_1` (lint): Check Python syntax
  ```bash
  python -m py_compile *.py
  ```

<!-- contracts-json
{ ... raw JSON ... }
contracts-json -->
```

---

## Dependencies

- `llm_client.py` — for LLM calls
- `prompts.py` — `contract_derivation_prompt`, `success_criteria_prompt`, `verification_judgment_prompt`
- Docker — for in-container check execution
