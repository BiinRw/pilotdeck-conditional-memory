#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/wangbinrui/research_projects/agent_project"
PILOT="$ROOT/PilotDeck"
ALPS="$ROOT/AlpsBench"
CONFIG="$PILOT/tests/benchmark/configs/openai_gpt41_mini_memory.yaml"
SOURCE_RUN="$ALPS/runs/manual/pilotdeck_gpt41mini_task1_common25_interval5_20260714"
RUN_ROOT="$ALPS/runs/manual/pilotdeck_gpt41mini_task1_common25_interval5_broad_reprocess_20260714"

mkdir -p "$RUN_ROOT/eval_soft030"
mkdir -p "$RUN_ROOT/traces"

cd "$PILOT"
node dist/scripts/run-alpsbench-agent.js \
  --config "$CONFIG" \
  --alpsbench-root "$ALPS" \
  --task task1 \
  --split dev_common100 \
  --limit 25 \
  --project-root "$PILOT" \
  --output "$RUN_ROOT/predictions.jsonl" \
  --failures "$RUN_ROOT/failures.jsonl" \
  --trace-dir "$RUN_ROOT/traces" \
  --reprocess-trace-dir "$SOURCE_RUN/traces" \
  --experiment-setting conditional_memory \
  --memory-mode read_write \
  --task1-memory-workflow replay \
  --task1-extraction-interval 5

cd "$ALPS"
source /home/wangbinrui/miniconda3/etc/profile.d/conda.sh
conda activate pilotdeck
python scripts/evaluate_soft.py \
  --task task1 \
  --split dev \
  --predictions "$RUN_ROOT/predictions.jsonl" \
  --reference "$ALPS/benchmark_data/dev_common100/task1/reference_output.jsonl" \
  --limit 25 \
  --min-pair-score 0.30 \
  --output-dir "$RUN_ROOT/eval_soft030"

echo "ALPS_TASK1_COMMON25_INTERVAL5_BROAD_REPROCESS_DONE"
