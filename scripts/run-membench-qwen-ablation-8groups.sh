#!/usr/bin/env bash
set -euo pipefail

ABLATION="${1:?Usage: $0 <full|no_query_executor|no_query_planner|no_executor|no_entity_profile|no_priority_injection|no_state_machine|no_conditional_representation|no_condition_context> <config.yaml> [run_tag]}"
CONFIG="${2:?Usage: $0 <ablation> <config.yaml> [run_tag]}"
RUN_TAG="${3:-20260714}"

case "$ABLATION" in
  full|no_query_executor|no_query_planner|no_executor|no_entity_profile|no_priority_injection|no_state_machine|no_conditional_representation|no_condition_context) ;;
  *)
    echo "Unsupported ablation: $ABLATION" >&2
    exit 2
    ;;
esac

ROOT="/home/wangbinrui/research_projects/agent_project"
PILOT="$ROOT/PilotDeck"
RUNS="$ROOT/long_memory_benchmark_runs"
OUTPUT_ROOT="$RUNS/membench_ablation_${ABLATION}_qwen_8groups_${RUN_TAG}"
CONFIG_SLUG="$(basename "$CONFIG" .yaml)"
REUSE_HOME_ROOT="$RUNS/membench_ablation_reuse_homes_${RUN_TAG}_${CONFIG_SLUG}"
mkdir -p "$OUTPUT_ROOT"
mkdir -p "$REUSE_HOME_ROOT"

SPECS=(
  "s1_ps_fm|$ROOT/long_memory_benchmark_data_membench_paper_subdataset1_ps_fm/long_memory_cases.sample.jsonl|$RUNS/structured_membench_paper_subdataset1_ps_fm_qwen_20260709_valuechoice_aggregatefix_executor_gpu3/traces.jsonl"
  "s1_ps_rm|$ROOT/long_memory_benchmark_data_membench_paper_subdataset1_ps_rm/long_memory_cases.sample.jsonl|$RUNS/structured_membench_paper_subdataset1_ps_rm_qwen_20260710_latest_replay_gpu3/traces.jsonl"
  "s1_os_fm|$ROOT/long_memory_benchmark_data_membench_paper_subdataset1_os_fm/long_memory_cases.sample.jsonl|$RUNS/structured_membench_paper_subdataset1_os_fm_qwen_20260710_latest_replay_gpu3/traces.jsonl"
  "s1_os_rm|$ROOT/long_memory_benchmark_data_membench_paper_subdataset1_os_rm/long_memory_cases.sample.jsonl|$RUNS/structured_membench_paper_subdataset1_os_rm_qwen_20260710_latest_replay_gpu3/traces.jsonl"
  "s2_ps_fm|$ROOT/long_memory_benchmark_data_membench_paper_subdataset2_ps_fm/long_memory_cases.sample.jsonl|$RUNS/structured_membench_paper_subdataset2_ps_fm_qwen_20260710_latest_replay_gpu0/traces.jsonl"
  "s2_ps_rm|$ROOT/long_memory_benchmark_data_membench_paper_subdataset2_ps_rm/long_memory_cases.sample.jsonl|$RUNS/structured_membench_paper_subdataset2_ps_rm_qwen_20260710_latest_replay_gpu0/traces.jsonl"
  "s2_os_fm|$ROOT/long_memory_benchmark_data_membench_paper_subdataset2_os_fm/long_memory_cases.sample.jsonl|$RUNS/structured_membench_paper_subdataset2_os_fm_qwen_20260710_latest_replay_gpu0/traces.jsonl"
  "s2_os_rm|$ROOT/long_memory_benchmark_data_membench_paper_subdataset2_os_rm/long_memory_cases.sample.jsonl|$RUNS/structured_membench_paper_subdataset2_os_rm_qwen_20260710_latest_replay_gpu0/traces.jsonl"
)

cd "$PILOT"
for spec in "${SPECS[@]}"; do
  IFS='|' read -r group cases traces <<< "$spec"
  output="$OUTPUT_ROOT/$group"
  mkdir -p "$output"
  if [[ -s "$output/summary.json" ]]; then
    echo "[ablation] reuse completed mode=$ABLATION group=$group"
    continue
  fi

  isolated_home="$REUSE_HOME_ROOT/$group/pilot_home"
  isolated_traces="$REUSE_HOME_ROOT/$group/traces.jsonl"
  copy_marker="$REUSE_HOME_ROOT/$group/.copy_complete"
  source_home_count="$(jq -r '.pilot_home // empty' "$traces" | sort -u | sed '/^$/d' | wc -l)"
  if [[ "$source_home_count" != "1" ]]; then
    echo "[ablation] expected exactly one reusable pilot_home for group=$group, found $source_home_count" >&2
    exit 2
  fi
  source_home="$(jq -r '.pilot_home // empty' "$traces" | sed -n '1p')"
  if [[ ! -s "$copy_marker" ]]; then
    if [[ ! -d "$source_home" ]]; then
      echo "[ablation] reusable pilot_home does not exist: $source_home" >&2
      exit 2
    fi
    mkdir -p "$isolated_home"
    cp -a "$source_home/." "$isolated_home/"
    printf 'ok\n' > "$copy_marker"
    echo "[ablation] isolated reusable pilot_home group=$group path=$isolated_home"
  fi
  jq -c --arg pilot_home "$isolated_home" '.pilot_home = $pilot_home' "$traces" > "$isolated_traces"
  traces="$isolated_traces"

  echo "[ablation] mode=$ABLATION group=$group"
  set +e
  node dist/scripts/run-long-memory-benchmark.js \
    --config "$CONFIG" \
    --cases "$cases" \
    --output-dir "$output" \
    --project-root "$PILOT" \
    --memory-strategy conditional \
    --reuse-traces "$traces" \
    --structured-aggregate-mode executor \
    --structured-ablation "$ABLATION"
  status=$?
  set -e
  if [[ ! -s "$output/summary.json" ]]; then
    echo "[ablation] failed mode=$ABLATION group=$group status=$status" >&2
    exit "$status"
  fi
  if (( status != 0 )); then
    echo "[ablation] command returned status=$status after writing a complete summary; continuing"
  fi
  echo "[ablation] completed mode=$ABLATION group=$group; restarting queue for next group"
  exec bash "$0" "$ABLATION" "$CONFIG" "$RUN_TAG"
done

jq -s '
  {
    ablation: $ablation,
    groups: map({
      casesPath,
      total,
      correct,
      valueCorrect,
      accuracy,
      valueAccuracy,
      structured
    }),
    total: (map(.total) | add),
    correct: (map(.correct) | add),
    valueCorrect: (map(.valueCorrect) | add),
    accuracy: ((map(.correct) | add) / (map(.total) | add)),
    valueAccuracy: ((map(.valueCorrect) | add) / (map(.total) | add))
  }
' --arg ablation "$ABLATION" "$OUTPUT_ROOT"/*/summary.json > "$OUTPUT_ROOT/summary.all.json"

cat "$OUTPUT_ROOT/summary.all.json"
echo "MEMBENCH_QWEN_ABLATION_${ABLATION}_8GROUPS_DONE"
