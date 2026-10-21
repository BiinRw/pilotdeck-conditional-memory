#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PILOT="$ROOT/PilotDeck"
OUT="${OUT:-$ROOT/offline_dense_retrieval_runs/contriever_$(date +%Y%m%d_%H%M%S)}"
MODEL="${MODEL:-$ROOT/external_benchmarks/models/facebook-contriever-safetensors}"
DEVICE="${DEVICE:-cuda:1}"

MEM_ROOT="$ROOT/long_memory_benchmark_runs/membench_ablation_full_qwen_8groups_20260715_current"
MEM_RUNS=(
  s1_ps_fm s1_os_fm s1_ps_rm s1_os_rm
  s2_ps_fm s2_os_fm s2_ps_rm s2_os_rm
)
MEM_ARGS=()
for name in "${MEM_RUNS[@]}"; do
  MEM_ARGS+=(--run-dir "$MEM_ROOT/$name")
done

mkdir -p "$OUT/membench" "$OUT/alpsbench"
cd "$PILOT"

HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}" \
python scripts/evaluate-dense-memory-retrieval.py \
  --model "$MODEL" \
  --device "$DEVICE" \
  membench \
  "${MEM_ARGS[@]}" \
  --k 5,10 \
  --output-dir "$OUT/membench"

ALPS_RUN="$ROOT/AlpsBench/runs/manual/pilotdeck_gpt41mini_common100_interval5_broad_task123_20260714"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}" \
python scripts/evaluate-dense-memory-retrieval.py \
  --model "$MODEL" \
  --device "$DEVICE" \
  alpsbench \
  --task3-input "$ROOT/AlpsBench/benchmark_data/dev_common100/task3/d100/model_input.jsonl" \
  --task3-reference "$ROOT/AlpsBench/benchmark_data/dev_common100/task3/d100/reference_output.jsonl" \
  --task3-predictions "$ALPS_RUN/task23/task3.predictions.jsonl" \
  --task1-trace-dir "$ALPS_RUN/task1/traces" \
  --state-k 5 \
  --k 1,5,10 \
  --output-dir "$OUT/alpsbench"

printf 'DENSE_RETRIEVAL_DONE output=%s\n' "$OUT"
