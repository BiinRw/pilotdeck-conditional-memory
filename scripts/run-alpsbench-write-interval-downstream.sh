#!/usr/bin/env bash
set -euo pipefail

INTERVAL="${1:?Usage: $0 <interval> <task1-run-dir> [task23-limit] [task4-limit]}"
TASK1_RUN="${2:?Usage: $0 <interval> <task1-run-dir> [task23-limit] [task4-limit]}"
TASK23_LIMIT="${3:-100}"
TASK4_LIMIT="${4:-10}"

ROOT="/home/wangbinrui/research_projects/agent_project"
PILOT="$ROOT/PilotDeck"
ALPS="$ROOT/AlpsBench"
CONFIG="$PILOT/tests/benchmark/configs/openai_gpt41_mini_memory.yaml"
RUN_ROOT="$ALPS/runs/manual/pilotdeck_gpt41mini_interval${INTERVAL}_downstream_ablation_20260716"
LIFE_RUN="$RUN_ROOT/task23"

if [[ ! -d "$TASK1_RUN/traces" ]]; then
  echo "Missing Task 1 trace directory: $TASK1_RUN/traces" >&2
  exit 2
fi

mkdir -p "$LIFE_RUN"
cd "$PILOT"

node dist/scripts/run-alpsbench-lifecycle.js \
  --config "$CONFIG" \
  --project-root "$PILOT" \
  --task1-trace-dir "$TASK1_RUN/traces" \
  --task2-input "$ALPS/benchmark_data/dev_common100/task2/model_input.jsonl" \
  --task3-input "$ALPS/benchmark_data/dev_common100/task3/d100/model_input.jsonl" \
  --task3-reference "$ALPS/benchmark_data/dev_common100/task3/d100/reference_output.jsonl" \
  --output-dir "$LIFE_RUN" \
  --limit "$TASK23_LIMIT" \
  --resume \
  --continue-on-error

jq -cs --slurpfile predictions "$LIFE_RUN/task2.predictions.jsonl" \
  '($predictions | map(.benchmark_id) | INDEX(.)) as $ids
   | .[]
   | select($ids[.benchmark_id])
   | .gold.memory_items = (.gold.answer // [])' \
  "$ALPS/benchmark_data/dev_common100/task2/reference_output.jsonl" \
  > "$LIFE_RUN/task2.reference.compat.jsonl"

source /home/wangbinrui/miniconda3/etc/profile.d/conda.sh
conda activate pilotdeck
cd "$ALPS"
python scripts/evaluate_soft.py \
  --task task2 \
  --split dev \
  --predictions "$LIFE_RUN/task2.predictions.jsonl" \
  --reference "$LIFE_RUN/task2.reference.compat.jsonl" \
  --min-pair-score 0.30 \
  --output-dir "$LIFE_RUN/eval_task2_soft030"

cd "$PILOT"
node dist/scripts/evaluate-task1-value-coverage-llm.js \
  --config "$CONFIG" \
  --project-root "$PILOT" \
  --predictions "$LIFE_RUN/task2.predictions.jsonl" \
  --reference "$LIFE_RUN/task2.reference.compat.jsonl" \
  --limit "$TASK23_LIMIT" \
  --coverage-threshold 0.30 \
  --judge-model openai/gpt-4.1-mini \
  --output-dir "$LIFE_RUN/eval_task2_llm_gpt41mini_t030" \
  --resume

if [[ "${SKIP_TASK4:-0}" == "1" ]]; then
  echo "ALPS_INTERVAL_${INTERVAL}_TASK23_ABLATION_DONE"
  exit 0
fi

for ability in ability1 ability2 ability3 ability4 ability5; do
  TASK4_RUN="$RUN_ROOT/task4_${ability}"
  mkdir -p "$TASK4_RUN/traces"
  cd "$PILOT"
  PILOTDECK_ALPS_LIFECYCLE=1 \
  node dist/scripts/run-alpsbench-agent.js \
    --config "$CONFIG" \
    --alpsbench-root "$ALPS" \
    --task task4 \
    --split dev \
    --ability "$ability" \
    --limit "$TASK4_LIMIT" \
    --project-root "$PILOT" \
    --output "$TASK4_RUN/predictions.jsonl" \
    --failures "$TASK4_RUN/failures.jsonl" \
    --trace-dir "$TASK4_RUN/traces" \
    --experiment-setting conditional_memory \
    --memory-mode read_write \
    --task1-extraction-interval "$INTERVAL" \
    --resume \
    --continue-on-error

  node dist/scripts/evaluate-task4-grounding-llm.js \
    --config "$CONFIG" \
    --project-root "$PILOT" \
    --predictions "$TASK4_RUN/predictions.jsonl" \
    --reference "$ALPS/benchmark_data/dev/task4_${ability}/reference_output.jsonl" \
    --limit "$TASK4_LIMIT" \
    --threshold 0.65 \
    --judge-model openai/gpt-4.1-mini \
    --output-dir "$TASK4_RUN/eval_answer_judge_gpt41mini" \
    --resume
done

echo "ALPS_INTERVAL_${INTERVAL}_DOWNSTREAM_ABLATION_DONE"
