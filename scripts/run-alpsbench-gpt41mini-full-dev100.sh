#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/wangbinrui/research_projects/agent_project"
PILOT="$ROOT/PilotDeck"
ALPS="$ROOT/AlpsBench"
CONFIG="$PILOT/tests/benchmark/configs/openai_gpt41_mini_memory.yaml"
RUN_ROOT="$ALPS/runs/manual/pilotdeck_gpt41mini_fullsystem_20260714"

mkdir -p "$RUN_ROOT"

cd "$PILOT"
npm run build

TASK1_RUN="$RUN_ROOT/task1_dev100"
mkdir -p "$TASK1_RUN"
echo "GPT41_TASK1_DEV100_START"
PILOTDECK_CONDITIONAL_STATE_POLICY=preference_only \
node dist/scripts/run-alpsbench-agent.js \
  --config "$CONFIG" \
  --alpsbench-root "$ALPS" \
  --task task1 \
  --split dev \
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
  --split dev \
  --predictions "$TASK1_RUN/predictions.jsonl" \
  --limit 100 \
  --output-dir "$TASK1_RUN/eval_strict"
python scripts/evaluate_soft.py \
  --task task1 \
  --split dev \
  --predictions "$TASK1_RUN/predictions.jsonl" \
  --reference "$ALPS/benchmark_data/dev/task1/reference_output.jsonl" \
  --limit 100 \
  --min-pair-score 0.30 \
  --output-dir "$TASK1_RUN/eval_soft030"

cd "$PILOT"
node dist/scripts/evaluate-task1-value-coverage-llm.js \
  --config "$CONFIG" \
  --project-root "$PILOT" \
  --predictions "$TASK1_RUN/predictions.jsonl" \
  --reference "$ALPS/benchmark_data/dev/task1/reference_output.jsonl" \
  --limit 100 \
  --coverage-threshold 0.65 \
  --judge-model openai/gpt-4.1-mini \
  --output-dir "$TASK1_RUN/eval_llm_gpt41mini_t065"
echo "GPT41_TASK1_DEV100_DONE"

LIFE_RUN="$RUN_ROOT/lifecycle_task23_dev100"
mkdir -p "$LIFE_RUN"
echo "GPT41_LIFECYCLE_TASK23_DEV100_START"
node dist/scripts/run-alpsbench-lifecycle.js \
  --config "$CONFIG" \
  --project-root "$PILOT" \
  --task1-trace-dir "$TASK1_RUN/traces" \
  --task2-input "$ALPS/benchmark_data/dev/task2/model_input.jsonl" \
  --task3-input "$ALPS/benchmark_data/dev/task3/d100/model_input.jsonl" \
  --task3-reference "$ALPS/benchmark_data/dev/task3/d100/reference_output.jsonl" \
  --output-dir "$LIFE_RUN" \
  --limit 100

python - "$LIFE_RUN/task2.predictions.jsonl" "$ALPS/benchmark_data/dev/task2/reference_output.jsonl" "$LIFE_RUN/task2.reference.subset.jsonl" <<'PY'
import json
import sys
pred_path, ref_path, out_path = sys.argv[1:4]
pred_ids = [json.loads(line)["benchmark_id"] for line in open(pred_path) if line.strip()]
refs = {json.loads(line)["benchmark_id"]: json.loads(line) for line in open(ref_path) if line.strip()}
with open(out_path, "w", encoding="utf-8") as out:
    for bid in pred_ids:
        if bid in refs:
            out.write(json.dumps(refs[bid], ensure_ascii=False) + "\n")
PY

cd "$ALPS"
python scripts/evaluate_soft.py \
  --task task2 \
  --split dev \
  --predictions "$LIFE_RUN/task2.predictions.jsonl" \
  --reference "$LIFE_RUN/task2.reference.subset.jsonl" \
  --min-pair-score 0.30 \
  --output-dir "$LIFE_RUN/eval_task2_soft030"

cd "$PILOT"
node dist/scripts/evaluate-task1-value-coverage-llm.js \
  --config "$CONFIG" \
  --project-root "$PILOT" \
  --predictions "$LIFE_RUN/task2.predictions.jsonl" \
  --reference "$LIFE_RUN/task2.reference.subset.jsonl" \
  --coverage-threshold 0.65 \
  --judge-model openai/gpt-4.1-mini \
  --output-dir "$LIFE_RUN/eval_task2_llm_gpt41mini_t065"
echo "GPT41_LIFECYCLE_TASK23_DEV100_DONE"

for ability in ability1 ability2 ability3 ability4 ability5; do
  TASK4_RUN="$RUN_ROOT/task4_${ability}_dev20"
  mkdir -p "$TASK4_RUN"
  echo "GPT41_TASK4_${ability}_DEV20_START"
  PILOTDECK_ALPS_LIFECYCLE=1 \
  PILOTDECK_CONDITIONAL_STATE_POLICY=preference_only \
  node dist/scripts/run-alpsbench-agent.js \
    --config "$CONFIG" \
    --alpsbench-root "$ALPS" \
    --task task4 \
    --split dev \
    --ability "$ability" \
    --limit 20 \
    --project-root "$PILOT" \
    --output "$TASK4_RUN/predictions.jsonl" \
    --failures "$TASK4_RUN/failures.jsonl" \
    --trace-dir "$TASK4_RUN/traces" \
    --experiment-setting conditional_memory \
    --memory-mode read_write \
    --continue-on-error

  cd "$ALPS"
  python scripts/evaluate.py \
    --task task4 \
    --split dev \
    --ability "$ability" \
    --predictions "$TASK4_RUN/predictions.jsonl" \
    --limit 20 \
    --output-dir "$TASK4_RUN/eval_proxy"
  python scripts/evaluate_soft.py \
    --task task4 \
    --split dev \
    --predictions "$TASK4_RUN/predictions.jsonl" \
    --reference "$ALPS/benchmark_data/dev/task4_${ability}/reference_output.jsonl" \
    --limit 20 \
    --output-dir "$TASK4_RUN/eval_soft"

  cd "$PILOT"
  node dist/scripts/evaluate-task4-grounding-llm.js \
    --config "$CONFIG" \
    --project-root "$PILOT" \
    --predictions "$TASK4_RUN/predictions.jsonl" \
    --reference "$ALPS/benchmark_data/dev/task4_${ability}/reference_output.jsonl" \
    --limit 20 \
    --threshold 0.65 \
    --judge-model openai/gpt-4.1-mini \
    --output-dir "$TASK4_RUN/eval_answer_judge_v2_gpt41mini"
  echo "GPT41_TASK4_${ability}_DEV20_DONE"
done

echo "GPT41_ALPSBENCH_FULLSYSTEM_DONE"
