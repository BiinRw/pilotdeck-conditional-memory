#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <config> <queue-name> <sample-id> [sample-id ...]" >&2
  exit 2
fi

CONFIG="$1"
QUEUE="$2"
shift 2

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PILOT="$ROOT/PilotDeck"
DATA_ROOT="${DATA_ROOT:-$ROOT/long_memory_benchmark_data_locomo_cpmem}"
RUN_ROOT="${RUN_ROOT:-$ROOT/long_memory_benchmark_runs/locomo_cpmem_qwen_$(date +%Y%m%d)}"
BATCH_SIZE="${BATCH_SIZE:-5}"
ENTITY_RESOLVER="${ENTITY_RESOLVER:-1}"
ENTITY_RESOLVER_MAX_OUTPUT_TOKENS="${ENTITY_RESOLVER_MAX_OUTPUT_TOKENS:-2048}"
QUERY_PLANNER="${QUERY_PLANNER:-1}"
QUERY_PLANNER_MAX_OUTPUT_TOKENS="${QUERY_PLANNER_MAX_OUTPUT_TOKENS:-1200}"

structured_args=()
if [[ "$ENTITY_RESOLVER" == "1" ]]; then
  structured_args+=(
    --structured-entity-resolver
    --structured-entity-resolver-max-output-tokens "$ENTITY_RESOLVER_MAX_OUTPUT_TOKENS"
  )
fi
if [[ "$QUERY_PLANNER" == "1" ]]; then
  structured_args+=(
    --structured-query-planner
    --structured-query-planner-max-output-tokens "$QUERY_PLANNER_MAX_OUTPUT_TOKENS"
  )
fi

cd "$PILOT"
for sample in "$@"; do
  output="$RUN_ROOT/$QUEUE/$sample"
  mkdir -p "$output"
  echo "[locomo-queue] start sample=$sample output=$output"
  node dist/scripts/run-long-memory-benchmark.js \
    --config "$CONFIG" \
    --cases "$DATA_ROOT/$sample/long_memory_cases.sample.jsonl" \
    --output-dir "$output" \
    --project-root "$PILOT" \
    --memory-strategy conditional \
    --structured-only \
    --shared-memory-groups \
    --structured-batch-size "$BATCH_SIZE" \
    --structured-max-output-tokens 4096 \
    --structured-aggregate-mode executor \
    --structured-ablation full \
    "${structured_args[@]}"
  echo "[locomo-queue] done sample=$sample"
done

printf 'LOCOMO_QUEUE_DONE queue=%s output=%s\n' "$QUEUE" "$RUN_ROOT/$QUEUE"
