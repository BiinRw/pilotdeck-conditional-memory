#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/wangbinrui/research_projects/agent_project"
PILOT="$ROOT/PilotDeck"
CASES="$ROOT/long_memory_benchmark_data_locomo_cpmem"
BASELINE="$ROOT/long_memory_benchmark_runs/locomo_cpmem_qwen_20260722"
RETRIEVER="$ROOT/external_benchmarks/models/facebook-contriever-safetensors"
ENDPOINTS="http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1"

cd "$PILOT"

python scripts/run-locomo-dense-answer-replay.py \
  --cases-root "$CASES" \
  --baseline-root "$BASELINE" \
  --retriever-model "$RETRIEVER" \
  --retriever-device cpu \
  --retriever-batch-size 16 \
  --retriever-max-length 384 \
  --retrieval-mode fielded_state \
  --field-candidate-k 50 \
  --top-k 10 \
  --endpoint "$ENDPOINTS" \
  --model Qwen/Qwen2.5-7B-Instruct \
  --concurrency 2 \
  --max-output-tokens 96 \
  --output-dir "$ROOT/long_memory_benchmark_runs/locomo_fielded_state_top10_finalqa_qwen_20260724"

python scripts/run-locomo-dense-answer-replay.py \
  --cases-root "$CASES" \
  --baseline-root "$BASELINE" \
  --retriever-model "$RETRIEVER" \
  --retriever-device cpu \
  --retriever-batch-size 16 \
  --retriever-max-length 384 \
  --retrieval-mode raw_turn \
  --top-k 10 \
  --endpoint "$ENDPOINTS" \
  --model Qwen/Qwen2.5-7B-Instruct \
  --concurrency 2 \
  --max-output-tokens 96 \
  --output-dir "$ROOT/long_memory_benchmark_runs/locomo_raw_turn_top10_finalqa_qwen_20260724"

printf 'LOCOMO_REPRESENTATION_ABLATION_DONE\n'
