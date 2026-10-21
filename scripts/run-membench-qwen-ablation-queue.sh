#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:?Usage: $0 <config.yaml> <run_tag> <ablation> [ablation ...]}"
RUN_TAG="${2:?Usage: $0 <config.yaml> <run_tag> <ablation> [ablation ...]}"
shift 2

if (( $# == 0 )); then
  echo "At least one ablation mode is required." >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for ablation in "$@"; do
  echo "[ablation-queue] starting mode=$ablation config=$CONFIG tag=$RUN_TAG"
  bash "$SCRIPT_DIR/run-membench-qwen-ablation-8groups.sh" \
    "$ablation" \
    "$CONFIG" \
    "$RUN_TAG"
  echo "[ablation-queue] completed mode=$ablation"
done

echo "MEMBENCH_QWEN_ABLATION_QUEUE_DONE"
