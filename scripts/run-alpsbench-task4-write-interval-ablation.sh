#!/usr/bin/env bash
set -euo pipefail

INTERVAL="${1:?Usage: $0 <interval> [limit-per-ability] [run-tag]}"
LIMIT="${2:-10}"
RUN_TAG="${3:-20260717_v2}"

ROOT="/home/wangbinrui/research_projects/agent_project"
PILOT="$ROOT/PilotDeck"
ALPS="$ROOT/AlpsBench"
CONFIG="$PILOT/tests/benchmark/configs/openai_gpt41_mini_memory.yaml"
RUN_ROOT="$ALPS/runs/manual/pilotdeck_gpt41mini_task4_interval${INTERVAL}_ablation_${RUN_TAG}"
PILOT_HOME="$RUN_ROOT/pilot-home"

mkdir -p "$RUN_ROOT" "$PILOT_HOME"
cd "$PILOT"

for ability in ability1 ability2 ability3 ability4 ability5; do
  ABILITY_RUN="$RUN_ROOT/task4_${ability}"
  mkdir -p "$ABILITY_RUN/traces"

  PILOTDECK_ALPS_LIFECYCLE=1 \
  PILOTDECK_CONDITIONAL_STATE_POLICY=all_reusable \
  PILOTDECK_CONDITIONAL_AUTO_EXTRACT=0 \
  PILOTDECK_CONDITIONAL_AUTO_RETRIEVE=0 \
  node dist/scripts/run-alpsbench-agent.js \
    --config "$CONFIG" \
    --alpsbench-root "$ALPS" \
    --task task4 \
    --split dev \
    --ability "$ability" \
    --limit "$LIMIT" \
    --pilot-home "$PILOT_HOME" \
    --project-root "$PILOT" \
    --output "$ABILITY_RUN/predictions.jsonl" \
    --failures "$ABILITY_RUN/failures.jsonl" \
    --trace-dir "$ABILITY_RUN/traces" \
    --experiment-setting conditional_memory \
    --memory-mode read_write \
    --task1-extraction-interval "$INTERVAL" \
    --max-turns 2 \
    --resume \
    --continue-on-error

  node dist/scripts/evaluate-task4-grounding-llm.js \
    --config "$CONFIG" \
    --project-root "$PILOT" \
    --predictions "$ABILITY_RUN/predictions.jsonl" \
    --reference "$ALPS/benchmark_data/dev/task4_${ability}/reference_output.jsonl" \
    --model-input "$ALPS/benchmark_data/dev/task4_${ability}/model_input.jsonl" \
    --limit "$LIMIT" \
    --threshold 0.65 \
    --judge-model openai/gpt-4.1-mini \
    --output-dir "$ABILITY_RUN/eval_answer_judge_gpt41mini_with_query_v2" \
    --resume
done

echo "ALPS_TASK4_INTERVAL_${INTERVAL}_ABLATION_DONE"
