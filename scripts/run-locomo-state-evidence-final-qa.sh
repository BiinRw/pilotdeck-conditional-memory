#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/wangbinrui/research_projects/agent_project"
PILOT="$ROOT/PilotDeck"
CASES="$ROOT/long_memory_benchmark_data_locomo_cpmem"
BASELINE="$ROOT/long_memory_benchmark_runs/locomo_cpmem_qwen_20260722"
PLANNER="$ROOT/long_memory_benchmark_runs/locomo_cpmem_qwen_resolver_planner_20260723"
RETRIEVER="$ROOT/external_benchmarks/models/facebook-contriever-safetensors"
ENDPOINTS="http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1"

run_replay() {
  local mode="$1"
  local output="$2"

  python scripts/run-locomo-dense-answer-replay.py \
    --cases-root "$CASES" \
    --baseline-root "$BASELINE" \
    --planner-root "$PLANNER" \
    --retriever-model "$RETRIEVER" \
    --retriever-device cpu \
    --retriever-batch-size 16 \
    --retriever-max-length 384 \
    --retrieval-mode "$mode" \
    --top-k 10 \
    --dense-k 20 \
    --lexical-k 20 \
    --fallback-k 50 \
    --input-token-budget 1024 \
    --endpoint "$ENDPOINTS" \
    --model Qwen/Qwen2.5-7B-Instruct \
    --concurrency 2 \
    --max-output-tokens 96 \
    --output-dir "$output"
}

cd "$PILOT"

run_replay \
  state_evidence \
  "$ROOT/long_memory_benchmark_runs/locomo_state_evidence_direct_finalqa_qwen_20260729"

run_replay \
  state_evidence_neighbor \
  "$ROOT/long_memory_benchmark_runs/locomo_state_evidence_neighbor_finalqa_qwen_20260729"

run_replay \
  state_evidence_fallback \
  "$ROOT/long_memory_benchmark_runs/locomo_state_evidence_fallback_finalqa_qwen_20260729"

printf 'LOCOMO_STATE_EVIDENCE_FINAL_QA_DONE\n'
