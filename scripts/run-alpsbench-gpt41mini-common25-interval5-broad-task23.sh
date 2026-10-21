#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/wangbinrui/research_projects/agent_project"
PILOT="$ROOT/PilotDeck"
ALPS="$ROOT/AlpsBench"
CONFIG="$PILOT/tests/benchmark/configs/openai_gpt41_mini_memory.yaml"
TASK1_RUN="$ALPS/runs/manual/pilotdeck_gpt41mini_task1_common25_interval5_broad_reprocess_20260714"
RUN_ROOT="$ALPS/runs/manual/pilotdeck_gpt41mini_common25_interval5_broad_task23_20260714"

cd "$PILOT"
bash scripts/reprocess-alpsbench-task1-common25-interval5-broad.sh

mkdir -p "$RUN_ROOT"
node dist/scripts/run-alpsbench-lifecycle.js \
  --config "$CONFIG" \
  --project-root "$PILOT" \
  --task1-trace-dir "$TASK1_RUN/traces" \
  --task2-input "$ALPS/benchmark_data/dev_common100/task2/model_input.jsonl" \
  --task3-input "$ALPS/benchmark_data/dev_common100/task3/d100/model_input.jsonl" \
  --task3-reference "$ALPS/benchmark_data/dev_common100/task3/d100/reference_output.jsonl" \
  --output-dir "$RUN_ROOT" \
  --limit 25

# AlpsBench Task 2 references use gold.answer, while the shared Task 1/2
# evaluators consume gold.memory_items. Keep only the evaluated sessions and
# expose the official answer list under the evaluator-compatible field.
jq -cs --slurpfile predictions "$RUN_ROOT/task2.predictions.jsonl" \
  '($predictions | map(.benchmark_id) | INDEX(.)) as $ids
   | .[]
   | select($ids[.benchmark_id])
   | .gold.memory_items = (.gold.answer // [])' \
  "$ALPS/benchmark_data/dev_common100/task2/reference_output.jsonl" \
  > "$RUN_ROOT/task2.reference.compat.jsonl"

cd "$ALPS"
source /home/wangbinrui/miniconda3/etc/profile.d/conda.sh
conda activate pilotdeck
python scripts/evaluate_soft.py \
  --task task2 \
  --split dev \
  --predictions "$RUN_ROOT/task2.predictions.jsonl" \
  --reference "$RUN_ROOT/task2.reference.compat.jsonl" \
  --min-pair-score 0.30 \
  --output-dir "$RUN_ROOT/eval_task2_soft030"

cd "$PILOT"
node dist/scripts/evaluate-task1-value-coverage-llm.js \
  --config "$CONFIG" \
  --project-root "$PILOT" \
  --predictions "$RUN_ROOT/task2.predictions.jsonl" \
  --reference "$RUN_ROOT/task2.reference.compat.jsonl" \
  --limit 25 \
  --coverage-threshold 0.30 \
  --judge-model openai/gpt-4.1-mini \
  --output-dir "$RUN_ROOT/eval_task2_llm_gpt41mini_t030"

echo "ALPS_GPT41MINI_COMMON25_INTERVAL5_BROAD_TASK23_DONE"
