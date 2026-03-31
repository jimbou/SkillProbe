#!/usr/bin/env bash
# run-test-case.sh — Execute a single test case inside a Docker container.
#
# Usage:
#   run-test-case.sh \
#     --setup-script setup.sh \
#     --prompt "the prompt to run" \
#     --skill /path/to/skill \
#     --output-dir /path/to/output \
#     [--model closeai/glm-5] \
#     [--image pi-trace:latest]
#
# The setup script prepares the environment (create files, repos, etc.)
# inside /workspace before pi runs.

set -Eeuo pipefail

IMAGE="pi-trace:latest"
MODEL="closeai/glm-5"
SETUP_SCRIPT=""
PROMPT=""
SKILL_PATH=""
OUTPUT_DIR=""
SKILL_CMD=""

usage() {
  cat <<'EOF'
Usage:
  run-test-case.sh [options]

Required:
  --setup-script PATH   Bash script to set up the environment inside /workspace
  --prompt TEXT          The prompt to give the agent
  --skill PATH          Path to the skill directory (on host)
  --output-dir PATH     Where to copy results (on host)

Optional:
  --skill-cmd TEXT      Skill command (e.g., "my-helper inspect this repo")
  --model MODEL         Model to use (default: closeai/glm-5)
  --image IMAGE         Docker image name (default: pi-trace:latest)
  -h, --help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --setup-script) SETUP_SCRIPT="$2"; shift 2 ;;
    --prompt) PROMPT="$2"; shift 2 ;;
    --skill) SKILL_PATH="$2"; shift 2 ;;
    --skill-cmd) SKILL_CMD="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

[[ -n "$SETUP_SCRIPT" ]] || { echo "--setup-script is required" >&2; exit 1; }
[[ -n "$PROMPT" ]] || { echo "--prompt is required" >&2; exit 1; }
[[ -n "$SKILL_PATH" ]] || { echo "--skill is required" >&2; exit 1; }
[[ -n "$OUTPUT_DIR" ]] || { echo "--output-dir is required" >&2; exit 1; }

[[ -f "$SETUP_SCRIPT" ]] || { echo "Setup script not found: $SETUP_SCRIPT" >&2; exit 1; }
[[ -d "$SKILL_PATH" ]] || { echo "Skill path not found: $SKILL_PATH" >&2; exit 1; }

mkdir -p "$OUTPUT_DIR"

CONTAINER_NAME="pi-test-$(date +%s)-$$"

# Build the command to run inside the container
INNER_CMD="set -e"
INNER_CMD+="; echo '=== Setting up environment ==='"
INNER_CMD+="; bash /test/setup.sh"
INNER_CMD+="; echo '=== Running pi-trace-run ==='"

TRACE_ARGS="--print --model $MODEL --skill /skill"
if [[ -n "$SKILL_CMD" ]]; then
  TRACE_ARGS+=" --skill-cmd '$SKILL_CMD'"
  if [[ -n "$PROMPT" ]]; then
    TRACE_ARGS+=" -- '$PROMPT'"
  fi
else
  TRACE_ARGS+=" -- '$PROMPT'"
fi

INNER_CMD+="; pi-trace-run $TRACE_ARGS"
INNER_CMD+="; echo '=== Copying results ==='"
INNER_CMD+="; cp -r /home/agent/.pi/agent/.pi-traces/runs/* /output/ 2>/dev/null || true"

echo "Container: $CONTAINER_NAME"
echo "Image: $IMAGE"
echo "Model: $MODEL"
echo "Setup: $SETUP_SCRIPT"
echo "Prompt: $PROMPT"
echo "Skill: $SKILL_PATH"
echo "Output: $OUTPUT_DIR"
echo

docker run \
  --name "$CONTAINER_NAME" \
  --rm \
  -e CLOSE_API_KEY="${CLOSE_API_KEY:-}" \
  -v "$(realpath "$SETUP_SCRIPT")":/test/setup.sh:ro \
  -v "$(realpath "$SKILL_PATH")":/skill:ro \
  -v "$HOME/.pi/agent/models.json":/home/agent/.pi/agent/models.json:ro \
  -v "$HOME/.pi/agent/auth.json":/home/agent/.pi/agent/auth.json:ro \
  -v "$HOME/.pi/agent/settings.json":/home/agent/.pi/agent/settings.json:ro \
  -v "$(realpath "$OUTPUT_DIR")":/output \
  "$IMAGE" \
  -c "$INNER_CMD"

echo
echo "Done. Results in: $OUTPUT_DIR"
