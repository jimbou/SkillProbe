
# Documentation for `pi-trace-run`

## Overview

`pi-trace-run` is a wrapper around the `pi` coding agent that:

* runs `pi` with a tracing extension
* captures the session JSONL file produced by `pi`
* copies it into a dedicated run directory
* enriches it with `state_diff` events
* extracts step-level traces
* stores all resulting artifacts together

It is intended to make each run reproducible and easier to analyze.

---

## Main purpose

Instead of manually doing:

1. run `pi`
2. find the session file
3. copy it somewhere
4. run `enrich_session.py`
5. run `extract_steps.py`

the wrapper does all of that automatically.

---

## Default paths

By default, the script uses:

* `pi` executable:

  ```bash
  PI_BIN=pi
  ```

* tracing extension:

  ```bash
  ~/.pi/agent/extensions/env-snapshot.ts
  ```

* enrich script:

  ```bash
  ~/.pi/agent/bin/enrich_session.py
  ```

* extract script:

  ```bash
  ~/.pi/agent/bin/extract_steps.py
  ```

* output base directory:

  ```bash
  ~/.pi/agent/.pi-traces/runs
  ```

* default model:

  ```bash
  closeai/glm-5
  ```

These defaults are set at the top of the script. 

---

## Supported modes

The script supports two modes.

### 1. Interactive mode

Starts `pi` normally and lets you interact with it manually.

Use:

```bash
pi-trace-run --interactive
```

or just omit `--print`, since interactive is the default.

In this mode, the wrapper waits until `pi` exits, then processes the session file.

---

### 2. Print mode

Runs `pi` once using `-p`, so it exits automatically after completing the prompt.

Use:

```bash
pi-trace-run --print -- "summarize this repo"
```

This is useful for batch experiments and reproducible one-shot runs.

---

## Skill support

The wrapper supports both loading skills and invoking a skill as the initial command.

### Load skill paths

```bash
--skill PATH
```

This flag is repeatable and adds one or more skill files/directories to Pi.

Example:

```bash
pi-trace-run --skill ~/.pi/agent/skills/my-helper --interactive
```

### Disable normal skill discovery

```bash
--no-skills
```

This disables Pi’s usual skill discovery and keeps only explicitly supplied `--skill` paths.

### Invoke a skill as the initial prompt

```bash
--skill-cmd "my-helper inspect this repo"
```

This is converted internally into:

```text
/skill:my-helper inspect this repo
```

So the first word must be the skill name. That behavior is explicit in the script where `INITIAL_PROMPT` is rewritten with `/skill:`. 

---

## Other options

### Choose a model

```bash
--model MODEL
```

Example:

```bash
pi-trace-run --model closeai/glm-5
```

### Override the extension

```bash
--ext PATH
```

### Override enrichment script

```bash
--enrich PATH
```

### Override step extractor

```bash
--extract PATH
```

### Override trace output base directory

```bash
--trace-dir PATH
```

### Name the run

```bash
--name NAME
```

This affects the run directory name.

### Explicit session file

```bash
--session PATH
```

Normally the wrapper auto-detects the session file, but you can override it.

### Keep temp files

```bash
--keep-temp
```

Prevents cleanup of temporary session listings.

---

## How run directories are created

Each run gets a unique output directory:

```text
~/.pi/agent/.pi-traces/runs/<timestamp>_<optional-name>_<uuid>/
```

This is built from:

* UTC timestamp
* sanitized run name
* generated UUID

The script writes a `manifest.json` there before and after the run. 

---

## What the wrapper does internally

### 1. Validate dependencies

It checks for:

* `pi`
* `python3`
* `find`
* `comm`
* `sort`

using `need_cmd()`.

### 2. Record existing session files

Before running `pi`, it saves the list of current `.jsonl` session files under:

```bash
~/.pi/agent/sessions
```

### 3. Build the initial prompt

If `--skill-cmd` is used, it rewrites the prompt into `/skill:...`.

### 4. Run `pi`

It changes into the current working directory and runs `pi` with:

* extension
* model
* optional skill settings
* prompt or print mode

The stdout is captured into:

```bash
pi.stdout.txt
```

### 5. Detect the session file

After `pi` finishes, it compares the list of session files before and after.

If no new one appears, it falls back to the most recently modified `.jsonl`.

### 6. Copy and process artifacts

It copies the detected session to:

```bash
raw.jsonl
```

Then runs:

```bash
python3 enrich_session.py raw.jsonl
python3 extract_steps.py raw.enriched.jsonl
```

### 7. Write final manifest

The manifest is updated with:

* session path
* copied raw trace
* enriched trace
* steps JSON
* stdout log

All of this is visible in the script’s final `manifest.json` generation. 

---

## Artifacts produced

For each run, you get:

### `raw.jsonl`

The copied original Pi session.

### `raw.enriched.jsonl`

The session enriched with `state_diff` events.

### `raw.enriched.steps.json`

The flattened per-step trace representation.

### `pi.stdout.txt`

Captured output from running `pi`.

### `manifest.json`

Metadata for the run and pointers to all produced files.

---

## Typical usage patterns

### Interactive repo inspection

```bash
pi-trace-run --interactive --skill ~/.pi/agent/skills/my-helper
```

### One-shot skill execution

```bash
pi-trace-run --print \
  --no-skills \
  --skill ~/.pi/agent/skills/my-helper \
  --skill-cmd "my-helper inspect /home/jim/cottontail"
```

### Custom model

```bash
pi-trace-run --print --model closeai/qwen3.5-plus -- "summarize this codebase"
```

---

## Notes and caveats

### Skill command format matters

This is correct:

```bash
--skill-cmd "my-helper inspect repo"
```

This is wrong:

```bash
--skill-cmd "inspect repo"
```

because the wrapper prefixes the whole string with `/skill:`.

### Interactive mode does not auto-finish

If you use `--interactive`, the wrapper waits until `pi` exits.

### Session detection is heuristic

Normally it works well, but if Pi reuses or appends to an existing session file, the fallback is “most recently modified file.”

---

## Summary

`pi-trace-run` is your orchestration layer for turning a Pi run into a reproducible trace bundle:

```text
pi run
→ raw session
→ enriched session
→ flattened steps
→ manifest + logs
```

and it already integrates:

* extension loading
* skill control
* model selection
* artifact management 

