#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/wangbinrui/research_projects/agent_project"
PILOTDECK_ROOT="$ROOT/PilotDeck"
ALPSBENCH_ROOT="$ROOT/AlpsBench"
CONFIG="$PILOTDECK_ROOT/tests/benchmark/configs/openai_gpt5_mini_memory.yaml"
RUNS_ROOT="$ALPSBENCH_ROOT/runs/manual"

mkdir -p "$RUNS_ROOT"

has_summary() {
  local path="$1"
  [[ -f "$path" ]]
}

run_task1() {
  local run_dir="$RUNS_ROOT/vanilla_memory_gpt5mini_task1_dev25"
  mkdir -p "$run_dir"
  if has_summary "$run_dir/official_eval/summary.json"; then
    echo "skip task1"
    return
  fi
  cd "$PILOTDECK_ROOT"
  node --import tsx scripts/run-alpsbench-agent.ts \
    --config "$CONFIG" \
    --alpsbench-root "$ALPSBENCH_ROOT" \
    --task task1 \
    --split dev \
    --limit 25 \
    --experiment-setting vanilla_memory \
    --memory-mode read_write \
    --output "$run_dir/predictions.jsonl" \
    --failures "$run_dir/failures.jsonl" \
    --trace-dir "$run_dir/traces"
  cd "$ALPSBENCH_ROOT"
  python scripts/evaluate.py \
    --task task1 \
    --split dev \
    --predictions "$run_dir/predictions.jsonl" \
    --limit 25 \
    --output-dir "$run_dir/official_eval"
  python scripts/evaluate_soft.py \
    --task task1 \
    --split dev \
    --predictions "$run_dir/predictions.jsonl" \
    --reference "$ALPSBENCH_ROOT/benchmark_data/dev/task1/reference_output.jsonl" \
    --limit 25 \
    --output-dir "$run_dir/soft_eval"
}

run_task2() {
  local run_dir="$RUNS_ROOT/vanilla_memory_gpt5mini_task2_dev25"
  mkdir -p "$run_dir"
  if has_summary "$run_dir/official_eval/summary.json"; then
    echo "skip task2"
    return
  fi
  cd "$PILOTDECK_ROOT"
  node --import tsx scripts/run-alpsbench-agent.ts \
    --config "$CONFIG" \
    --alpsbench-root "$ALPSBENCH_ROOT" \
    --task task2 \
    --split dev \
    --limit 25 \
    --experiment-setting vanilla_memory \
    --memory-mode read_write \
    --output "$run_dir/predictions.jsonl" \
    --failures "$run_dir/failures.jsonl" \
    --trace-dir "$run_dir/traces"
  cd "$ALPSBENCH_ROOT"
  python scripts/evaluate.py \
    --task task2 \
    --split dev \
    --predictions "$run_dir/predictions.jsonl" \
    --limit 25 \
    --output-dir "$run_dir/official_eval"
  python scripts/evaluate_soft.py \
    --task task2 \
    --split dev \
    --predictions "$run_dir/predictions.jsonl" \
    --reference "$ALPSBENCH_ROOT/benchmark_data/dev/task2/reference_output.jsonl" \
    --limit 25 \
    --output-dir "$run_dir/soft_eval"
}

run_task3() {
  local run_dir="$RUNS_ROOT/vanilla_memory_gpt5mini_task3_d100_dev25"
  mkdir -p "$run_dir"
  if has_summary "$run_dir/official_eval/summary.json"; then
    echo "skip task3"
    return
  fi
  cd "$PILOTDECK_ROOT"
  node --import tsx scripts/run-alpsbench-agent.ts \
    --config "$CONFIG" \
    --alpsbench-root "$ALPSBENCH_ROOT" \
    --task task3 \
    --distractors 100 \
    --split dev \
    --limit 25 \
    --experiment-setting vanilla_memory \
    --memory-mode read_write \
    --output "$run_dir/predictions.jsonl" \
    --failures "$run_dir/failures.jsonl" \
    --trace-dir "$run_dir/traces"
  cd "$ALPSBENCH_ROOT"
  python scripts/evaluate.py \
    --task task3 \
    --distractors 100 \
    --split dev \
    --predictions "$run_dir/predictions.jsonl" \
    --limit 25 \
    --output-dir "$run_dir/official_eval"
}

run_task4() {
  local run_dir="$RUNS_ROOT/vanilla_memory_gpt5mini_task4_ability2_dev25"
  mkdir -p "$run_dir"
  if has_summary "$run_dir/official_eval/summary.json"; then
    echo "skip task4"
    return
  fi
  cd "$PILOTDECK_ROOT"
  node --import tsx scripts/run-alpsbench-agent.ts \
    --config "$CONFIG" \
    --alpsbench-root "$ALPSBENCH_ROOT" \
    --task task4 \
    --ability ability2 \
    --split dev \
    --limit 25 \
    --experiment-setting vanilla_memory \
    --memory-mode read_write \
    --output "$run_dir/predictions.jsonl" \
    --failures "$run_dir/failures.jsonl" \
    --trace-dir "$run_dir/traces"
  cd "$ALPSBENCH_ROOT"
  python scripts/evaluate.py \
    --task task4 \
    --ability ability2 \
    --split dev \
    --predictions "$run_dir/predictions.jsonl" \
    --limit 25 \
    --output-dir "$run_dir/official_eval"
  python scripts/evaluate_soft.py \
    --task task4 \
    --split dev \
    --predictions "$run_dir/predictions.jsonl" \
    --reference "$ALPSBENCH_ROOT/benchmark_data/dev/task4_ability2/reference_output.jsonl" \
    --limit 25 \
    --output-dir "$run_dir/soft_eval"
}

run_task1
run_task2
run_task3
run_task4

echo "done"
