#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE_DIR="$(cd "$PROJECT_DIR/.." && pwd)"
OUTPUT_DIR="${1:-$WORKSPACE_DIR/long_memory_benchmark_runs/locomo_model_planner_qwen_conv1_20260831}"
CONVERSATION_LIMIT="${LOCOMO_CONVERSATION_LIMIT:-1}"
QUESTION_LIMIT="${LOCOMO_QUESTION_LIMIT_PER_CONVERSATION:-}"
ENDPOINTS="${LOCOMO_QWEN_ENDPOINTS:-http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1}"
MODEL="${LOCOMO_QWEN_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
QUERY_PLANS_PATH="${LOCOMO_QUERY_PLANS_PATH:-}"

mkdir -p "$OUTPUT_DIR"
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"

LIMIT_ARGS=()
if [[ -n "$QUESTION_LIMIT" ]]; then
  LIMIT_ARGS+=(--question-limit-per-conversation "$QUESTION_LIMIT")
fi

cd "$PROJECT_DIR"
if [[ -z "$QUERY_PLANS_PATH" ]]; then
  node dist/scripts/prepare-locomo-model-query-plans.js \
    --cases-root "$WORKSPACE_DIR/long_memory_benchmark_data_locomo_cpmem" \
    --output-dir "$OUTPUT_DIR" \
    --endpoints "$ENDPOINTS" \
    --model "$MODEL" \
    --concurrency 4 \
    --max-output-tokens 256 \
    --conversation-limit "$CONVERSATION_LIMIT" \
    "${LIMIT_ARGS[@]}"
  QUERY_PLANS_PATH="$OUTPUT_DIR/query_plans.jsonl"
fi

node dist/scripts/prepare-locomo-query-executor-contexts.js \
  --cases-root "$WORKSPACE_DIR/long_memory_benchmark_data_locomo_cpmem" \
  --snapshot-root "$WORKSPACE_DIR/long_memory_benchmark_runs/locomo_state_v2_qwen_offline_20260827/snapshots" \
  --fallback-contexts "$WORKSPACE_DIR/long_memory_benchmark_runs/locomo_state_v2_state_evidence_fallback_finalqa_qwen_20260828/predictions.jsonl" \
  --model-plans "$QUERY_PLANS_PATH" \
  --output-dir "$OUTPUT_DIR" \
  --conversation-limit "$CONVERSATION_LIMIT" \
  "${LIMIT_ARGS[@]}" \
  --max-context-chars 16000

/home/wangbinrui/miniconda3/bin/python scripts/run-locomo-dense-answer-replay.py \
  --cases-root "$WORKSPACE_DIR/long_memory_benchmark_data_locomo_cpmem" \
  --baseline-root "$WORKSPACE_DIR/long_memory_benchmark_runs/locomo_cpmem_qwen_20260722" \
  --snapshot-root "$WORKSPACE_DIR/long_memory_benchmark_runs/locomo_state_v2_qwen_offline_20260827/snapshots" \
  --retriever-model "$WORKSPACE_DIR/external_benchmarks/models/facebook-contriever-safetensors" \
  --retrieval-mode query_executor \
  --endpoint "$ENDPOINTS" \
  --model "$MODEL" \
  --answer-tokenizer-model "$MODEL" \
  --input-token-budget 1024 \
  --concurrency 4 \
  --max-output-tokens 96 \
  --timeout-seconds 180 \
  --output-dir "$OUTPUT_DIR"

echo "LOCOMO_MODEL_PLANNER_QWEN_DONE"
