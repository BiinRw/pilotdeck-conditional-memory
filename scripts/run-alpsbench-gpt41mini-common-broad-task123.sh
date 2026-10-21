#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/wangbinrui/research_projects/agent_project"
PILOT="$ROOT/PilotDeck"
ALPS="$ROOT/AlpsBench"
CONFIG="$PILOT/tests/benchmark/configs/openai_gpt41_mini_memory.yaml"
INTERVAL="${1:-5}"
LIMIT="${2:-100}"
RUN_DATE="${RUN_DATE:-20260714}"

if ! [[ "$INTERVAL" =~ ^[0-9]+$ ]] || ! [[ "$LIMIT" =~ ^[1-9][0-9]*$ ]]; then
  echo "Usage: $0 <extraction_interval:0|positive_integer> <sample_limit:positive_integer>"
  exit 2
fi

RUN_ROOT="$ALPS/runs/manual/pilotdeck_gpt41mini_common${LIMIT}_interval${INTERVAL}_broad_task123_${RUN_DATE}"
TASK1_RUN="$RUN_ROOT/task1"
LIFE_RUN="$RUN_ROOT/task23"

mkdir -p "$TASK1_RUN/traces" "$LIFE_RUN"

cd "$PILOT"
npm run build

jq -n \
  --arg created_at "$(date --iso-8601=seconds)" \
  --arg config "$CONFIG" \
  --arg split "dev_common100" \
  --argjson interval "$INTERVAL" \
  --argjson limit "$LIMIT" \
  '{
    created_at: $created_at,
    config: $config,
    split: $split,
    extraction_interval: $interval,
    limit: $limit,
    state_policy: "broad_user_memory",
    task3_distractors: 100
  }' > "$RUN_ROOT/run_manifest.json"

node dist/scripts/run-alpsbench-agent.js \
  --config "$CONFIG" \
  --alpsbench-root "$ALPS" \
  --task task1 \
  --split dev_common100 \
  --limit "$LIMIT" \
  --project-root "$PILOT" \
  --output "$TASK1_RUN/predictions.jsonl" \
  --failures "$TASK1_RUN/failures.jsonl" \
  --trace-dir "$TASK1_RUN/traces" \
  --experiment-setting conditional_memory \
  --memory-mode read_write \
  --task1-memory-workflow replay \
  --task1-extraction-interval "$INTERVAL" \
  --resume \
  --continue-on-error

cd "$ALPS"
source /home/wangbinrui/miniconda3/etc/profile.d/conda.sh
conda activate pilotdeck
python scripts/evaluate_soft.py \
  --task task1 \
  --split dev \
  --predictions "$TASK1_RUN/predictions.jsonl" \
  --reference "$ALPS/benchmark_data/dev_common100/task1/reference_output.jsonl" \
  --limit "$LIMIT" \
  --min-pair-score 0.30 \
  --output-dir "$TASK1_RUN/eval_soft030"

if [[ "${TASK1_ONLY:-0}" == "1" ]]; then
  echo "ALPS_GPT41MINI_COMMON${LIMIT}_INTERVAL${INTERVAL}_BROAD_TASK1_DONE"
  exit 0
fi

cd "$PILOT"
node dist/scripts/evaluate-task1-value-coverage-llm.js \
  --config "$CONFIG" \
  --project-root "$PILOT" \
  --predictions "$TASK1_RUN/predictions.jsonl" \
  --reference "$ALPS/benchmark_data/dev_common100/task1/reference_output.jsonl" \
  --limit "$LIMIT" \
  --coverage-threshold 0.30 \
  --judge-model openai/gpt-4.1-mini \
  --output-dir "$TASK1_RUN/eval_llm_gpt41mini_t030" \
  --resume

node dist/scripts/run-alpsbench-lifecycle.js \
  --config "$CONFIG" \
  --project-root "$PILOT" \
  --task1-trace-dir "$TASK1_RUN/traces" \
  --task2-input "$ALPS/benchmark_data/dev_common100/task2/model_input.jsonl" \
  --task3-input "$ALPS/benchmark_data/dev_common100/task3/d100/model_input.jsonl" \
  --task3-reference "$ALPS/benchmark_data/dev_common100/task3/d100/reference_output.jsonl" \
  --output-dir "$LIFE_RUN" \
  --limit "$LIMIT" \
  --resume

jq -cs --slurpfile predictions "$LIFE_RUN/task2.predictions.jsonl" \
  '($predictions | map(.benchmark_id) | INDEX(.)) as $ids
   | .[]
   | select($ids[.benchmark_id])
   | .gold.memory_items = (.gold.answer // [])' \
  "$ALPS/benchmark_data/dev_common100/task2/reference_output.jsonl" \
  > "$LIFE_RUN/task2.reference.compat.jsonl"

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
  --limit "$LIMIT" \
  --coverage-threshold 0.30 \
  --judge-model openai/gpt-4.1-mini \
  --output-dir "$LIFE_RUN/eval_task2_llm_gpt41mini_t030" \
  --resume

echo "ALPS_GPT41MINI_COMMON${LIMIT}_INTERVAL${INTERVAL}_BROAD_TASK123_DONE"
