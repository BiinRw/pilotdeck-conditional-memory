#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/wangbinrui/research_projects/agent_project"
PILOT="$ROOT/PilotDeck"
ALPS="$ROOT/AlpsBench"
SMOKE_TAG="20260717_fullflow_smoke1_v3"
FULL_TAG="20260717_fullflow_dev10_v3"
SMOKE_ROOT="$ALPS/runs/manual/pilotdeck_gpt41mini_task4_interval5_ablation_${SMOKE_TAG}"

cd "$PILOT"
bash scripts/run-alpsbench-task4-write-interval-ablation.sh 5 1 "$SMOKE_TAG"

for ability in ability1 ability2 ability3 ability4 ability5; do
  TRACE_GLOB="$SMOKE_ROOT/task4_${ability}/traces"/*.trace.json
  jq -e -s '
    length == 1 and
    all(.[];
      (.failure == null) and
      (.task4MemoryReplay.dialogueTurnCount > 0) and
      (.task4MemoryReplay.conditionalSeed.eventCount > 0) and
      (.task4MemoryReplay.conditionalSeed.stateCount <= .task4MemoryReplay.conditionalSeed.eventCount) and
      (.task4ReadContext.conditionalStateCount == .task4MemoryReplay.conditionalSeed.stateCount) and
      (.task4ReadContext.structuredStateCount > 0) and
      (.task4ReadContext.entityProfileCount > 0) and
      ((.task4ReadContext.retrievedStateKeys | length) > 0) and
      (.task4ReadContext.promptContext | contains("Structured query plan:"))
    )
  ' $TRACE_GLOB >/dev/null
done

echo "ALPS_TASK4_FULLFLOW_SMOKE_VALIDATED"
bash scripts/run-alpsbench-task4-write-interval-ablation.sh 5 10 "$FULL_TAG"
echo "ALPS_TASK4_FULLFLOW_DEV10_DONE"
