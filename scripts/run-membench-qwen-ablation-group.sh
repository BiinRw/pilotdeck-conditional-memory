#!/usr/bin/env bash
set -euo pipefail

ABLATION="${1:?Usage: $0 <ablation> <config.yaml> <run_tag> <group>}"
CONFIG="${2:?Usage: $0 <ablation> <config.yaml> <run_tag> <group>}"
RUN_TAG="${3:?Usage: $0 <ablation> <config.yaml> <run_tag> <group>}"
GROUP="${4:?Usage: $0 <ablation> <config.yaml> <run_tag> <group>}"

ROOT="/home/wangbinrui/research_projects/agent_project"
PILOT="$ROOT/PilotDeck"
RUNS="$ROOT/long_memory_benchmark_runs"
OUTPUT_ROOT="$RUNS/membench_ablation_${ABLATION}_qwen_8groups_${RUN_TAG}"

case "$GROUP" in
  s1_ps_fm)
    CASES="$ROOT/long_memory_benchmark_data_membench_paper_subdataset1_ps_fm/long_memory_cases.sample.jsonl"
    TRACES="$RUNS/structured_membench_paper_subdataset1_ps_fm_qwen_20260709_valuechoice_aggregatefix_executor_gpu3/traces.jsonl"
    ;;
  s1_ps_rm)
    CASES="$ROOT/long_memory_benchmark_data_membench_paper_subdataset1_ps_rm/long_memory_cases.sample.jsonl"
    TRACES="$RUNS/structured_membench_paper_subdataset1_ps_rm_qwen_20260710_latest_replay_gpu3/traces.jsonl"
    ;;
  s1_os_fm)
    CASES="$ROOT/long_memory_benchmark_data_membench_paper_subdataset1_os_fm/long_memory_cases.sample.jsonl"
    TRACES="$RUNS/structured_membench_paper_subdataset1_os_fm_qwen_20260710_latest_replay_gpu3/traces.jsonl"
    ;;
  s1_os_rm)
    CASES="$ROOT/long_memory_benchmark_data_membench_paper_subdataset1_os_rm/long_memory_cases.sample.jsonl"
    TRACES="$RUNS/structured_membench_paper_subdataset1_os_rm_qwen_20260710_latest_replay_gpu3/traces.jsonl"
    ;;
  s2_ps_fm)
    CASES="$ROOT/long_memory_benchmark_data_membench_paper_subdataset2_ps_fm/long_memory_cases.sample.jsonl"
    TRACES="$RUNS/structured_membench_paper_subdataset2_ps_fm_qwen_20260710_latest_replay_gpu0/traces.jsonl"
    ;;
  s2_ps_rm)
    CASES="$ROOT/long_memory_benchmark_data_membench_paper_subdataset2_ps_rm/long_memory_cases.sample.jsonl"
    TRACES="$RUNS/structured_membench_paper_subdataset2_ps_rm_qwen_20260710_latest_replay_gpu0/traces.jsonl"
    ;;
  s2_os_fm)
    CASES="$ROOT/long_memory_benchmark_data_membench_paper_subdataset2_os_fm/long_memory_cases.sample.jsonl"
    TRACES="$RUNS/structured_membench_paper_subdataset2_os_fm_qwen_20260710_latest_replay_gpu0/traces.jsonl"
    ;;
  s2_os_rm)
    CASES="$ROOT/long_memory_benchmark_data_membench_paper_subdataset2_os_rm/long_memory_cases.sample.jsonl"
    TRACES="$RUNS/structured_membench_paper_subdataset2_os_rm_qwen_20260710_latest_replay_gpu0/traces.jsonl"
    ;;
  *)
    echo "Unknown group: $GROUP" >&2
    exit 2
    ;;
esac

OUTPUT="$OUTPUT_ROOT/$GROUP"
mkdir -p "$OUTPUT"
if [[ -s "$OUTPUT/summary.json" ]]; then
  echo "[ablation-group] reuse completed mode=$ABLATION group=$GROUP"
  exit 0
fi

cd "$PILOT"
echo "[ablation-group] start mode=$ABLATION group=$GROUP"
node dist/scripts/run-long-memory-benchmark.js \
  --config "$CONFIG" \
  --cases "$CASES" \
  --output-dir "$OUTPUT" \
  --project-root "$PILOT" \
  --memory-strategy conditional \
  --reuse-traces "$TRACES" \
  --structured-aggregate-mode executor \
  --structured-ablation "$ABLATION"

test -s "$OUTPUT/summary.json"
echo "[ablation-group] done mode=$ABLATION group=$GROUP"
