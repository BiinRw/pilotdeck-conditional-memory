#!/usr/bin/env bash
set -euo pipefail

SESSION_NAME="${SESSION_NAME:-local_qwen25_7b_vllm}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$MODEL_ID}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}"

if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux is required but was not found." >&2
  exit 1
fi

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  echo "tmux session already exists: $SESSION_NAME"
  echo "Attach with: tmux attach -t $SESSION_NAME"
  exit 0
fi

tmux new-session -d -s "$SESSION_NAME" "python -m vllm.entrypoints.openai.api_server \
  --model '$MODEL_ID' \
  --served-model-name '$SERVED_MODEL_NAME' \
  --host '$HOST' \
  --port '$PORT' \
  $VLLM_EXTRA_ARGS"

cat <<EOF
Started local Qwen vLLM server in tmux.

Session:
  $SESSION_NAME

Attach:
  tmux attach -t $SESSION_NAME

Endpoint:
  http://$HOST:$PORT/v1

Model:
  $SERVED_MODEL_NAME
EOF
