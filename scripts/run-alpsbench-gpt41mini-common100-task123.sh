#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/wangbinrui/research_projects/agent_project"
PILOT="$ROOT/PilotDeck"
ALPS="$ROOT/AlpsBench"
CONFIG="$PILOT/tests/benchmark/configs/openai_gpt41_mini_memory.yaml"
DATA_SPLIT="dev_common100"
EVAL_SPLIT="dev"
RUN_ROOT="$ALPS/runs/manual/pilotdeck_gpt41mini_common100_task123_20260714"

mkdir -p "$RUN_ROOT"

cd "$PILOT"
npm run build

TASK1_RUN="$RUN_ROOT/task1_common100"
mkdir -p "$TASK1_RUN"
echo "GPT41_COMMON100_TASK1_START"
PILOTDECK_CONDITIONAL_STATE_POLICY=preference_only \
node dist/scripts/run-alpsbench-agent.js \
  --config "$CONFIG" \
  --alpsbench-root "$ALPS" \
  --task task1 \
  --split "$DATA_SPLIT" \
  --limit 100 \
  --project-root "$PILOT" \
  --output "$TASK1_RUN/predictions.jsonl" \
  --failures "$TASK1_RUN/failures.jsonl" \
  --trace-dir "$TASK1_RUN/traces" \
  --experiment-setting conditional_memory \
  --memory-mode read_write \
  --task1-memory-workflow replay \
  --continue-on-error

cd "$ALPS"
source /home/wangbinrui/miniconda3/etc/profile.d/conda.sh
conda activate pilotdeck
python scripts/evaluate.py \
  --task task1 \
  --split "$EVAL_SPLIT" \
  --predictions "$TASK1_RUN/predictions.jsonl" \
  --limit 100 \
  --output-dir "$TASK1_RUN/eval_strict"
python scripts/evaluate_soft.py \
  --task task1 \
  --split "$EVAL_SPLIT" \
  --predictions "$TASK1_RUN/predictions.jsonl" \
  --reference "$ALPS/benchmark_data/$DATA_SPLIT/task1/reference_output.jsonl" \
  --limit 100 \
  --min-pair-score 0.30 \
  --output-dir "$TASK1_RUN/eval_soft030"

cd "$PILOT"
node dist/scripts/evaluate-task1-value-coverage-llm.js \
  --config "$CONFIG" \
  --project-root "$PILOT" \
  --predictions "$TASK1_RUN/predictions.jsonl" \
  --reference "$ALPS/benchmark_data/$DATA_SPLIT/task1/reference_output.jsonl" \
  --limit 100 \
  --coverage-threshold 0.65 \
  --judge-model openai/gpt-4.1-mini \
  --output-dir "$TASK1_RUN/eval_llm_gpt41mini_t065"
echo "GPT41_COMMON100_TASK1_DONE"

LIFE_RUN="$RUN_ROOT/lifecycle_task23_common100"
mkdir -p "$LIFE_RUN"
echo "GPT41_COMMON100_LIFECYCLE_TASK23_START"
node dist/scripts/run-alpsbench-lifecycle.js \
  --config "$CONFIG" \
  --project-root "$PILOT" \
  --task1-trace-dir "$TASK1_RUN/traces" \
  --task2-input "$ALPS/benchmark_data/$DATA_SPLIT/task2/model_input.jsonl" \
  --task3-input "$ALPS/benchmark_data/$DATA_SPLIT/task3/d100/model_input.jsonl" \
  --task3-reference "$ALPS/benchmark_data/$DATA_SPLIT/task3/d100/reference_output.jsonl" \
  --output-dir "$LIFE_RUN" \
  --limit 100

cd "$ALPS"
python scripts/evaluate_soft.py \
  --task task2 \
  --split "$EVAL_SPLIT" \
  --predictions "$LIFE_RUN/task2.predictions.jsonl" \
  --reference "$ALPS/benchmark_data/$DATA_SPLIT/task2/reference_output.jsonl" \
  --min-pair-score 0.30 \
  --output-dir "$LIFE_RUN/eval_task2_soft030"

cd "$PILOT"
node dist/scripts/evaluate-task1-value-coverage-llm.js \
  --config "$CONFIG" \
  --project-root "$PILOT" \
  --predictions "$LIFE_RUN/task2.predictions.jsonl" \
  --reference "$ALPS/benchmark_data/$DATA_SPLIT/task2/reference_output.jsonl" \
  --coverage-threshold 0.65 \
  --judge-model openai/gpt-4.1-mini \
  --output-dir "$LIFE_RUN/eval_task2_llm_gpt41mini_t065"
echo "GPT41_COMMON100_LIFECYCLE_TASK23_DONE"

echo "GPT41_ALPSBENCH_COMMON100_TASK123_DONE"
