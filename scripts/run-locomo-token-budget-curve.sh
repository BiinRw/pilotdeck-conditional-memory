#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/wangbinrui/research_projects/agent_project"
PILOT="$ROOT/PilotDeck"
EXPERIMENT="$ROOT/experimental_results/2026-09-04_locomo_token_budget_curve"
CONTEXTS="$EXPERIMENT/context2048/contexts.jsonl"
CASE_IDS="$EXPERIMENT/sample500_case_ids.txt"
MODEL_PATH="$ROOT/external_benchmarks/models/Qwen2.5-7B-Instruct"
ENDPOINT="${LOCOMO_QWEN_ENDPOINT:-http://127.0.0.1:8000/v1}"

export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"

cd "$PILOT"

for budget in 256 512 1024 2048; do
  /home/wangbinrui/miniconda3/bin/python scripts/run-locomo-dense-answer-replay.py \
    --cases-root "$ROOT/long_memory_benchmark_data_locomo_cpmem" \
    --baseline-root "$ROOT/long_memory_benchmark_runs/locomo_cpmem_qwen_20260722" \
    --snapshot-root "$ROOT/long_memory_benchmark_runs/locomo_state_v2_qwen_offline_20260827/snapshots" \
    --planner-root "$ROOT/long_memory_benchmark_runs/locomo_cpmem_qwen_resolver_planner_20260723" \
    --retriever-model "$ROOT/external_benchmarks/models/facebook-contriever-safetensors" \
    --retriever-device cpu \
    --retrieval-mode state_evidence_fallback \
    --top-k 10 \
    --dense-k 20 \
    --lexical-k 20 \
    --fallback-k 50 \
    --input-token-budget "$budget" \
    --case-id-file "$CASE_IDS" \
    --contexts-from "$CONTEXTS" \
    --endpoint "$ENDPOINT" \
    --model Qwen/Qwen2.5-7B-Instruct \
    --answer-tokenizer-model "$MODEL_PATH" \
    --concurrency 1 \
    --max-output-tokens 96 \
    --timeout-seconds 180 \
    --output-dir "$EXPERIMENT/budget${budget}"
done

echo "LOCOMO_TOKEN_BUDGET_CURVE_DONE"
