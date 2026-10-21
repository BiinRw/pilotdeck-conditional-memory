#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/wangbinrui/research_projects/agent_project"
PILOTDECK="$ROOT/PilotDeck"
ALPSBENCH="$ROOT/AlpsBench"

cd "$PILOTDECK"

for spec in ability1:3 ability2:10 ability3:3 ability4:3 ability5:3; do
  ability="${spec%:*}"
  limit="${spec#*:}"
  output="$ALPSBENCH/runs/manual/pilotdeck_task4_${ability}_gpt5mini_20260712"

  PILOTDECK_CONDITIONAL_STATE_POLICY=preference_only \
    node dist/scripts/run-alpsbench-agent.js \
      --config tests/benchmark/configs/openai_gpt5_mini_memory.yaml \
      --alpsbench-root "$ALPSBENCH" \
      --task task4 \
      --split dev \
      --ability "$ability" \
      --limit "$limit" \
      --project-root . \
      --output "$output/predictions.jsonl" \
      --failures "$output/failures.jsonl" \
      --trace-dir "$output/traces" \
      --experiment-setting conditional_memory \
      --memory-mode read_write \
      --continue-on-error

  source /home/wangbinrui/miniconda3/etc/profile.d/conda.sh
  conda activate pilotdeck
  cd "$ALPSBENCH"
  python scripts/evaluate.py \
    --task task4 \
    --split dev \
    --ability "$ability" \
    --predictions "$output/predictions.jsonl" \
    --limit "$limit" \
    --output-dir "$output/eval"
  cd "$PILOTDECK"
done

echo ALPS_TASK4_ALL_ABILITIES_DONE
