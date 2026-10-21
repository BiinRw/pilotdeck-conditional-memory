#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/wangbinrui/research_projects/agent_project"
PILOT="$ROOT/PilotDeck"
RUNS="$ROOT/long_memory_benchmark_runs"
OUTPUT_ROOT="${1:-$RUNS/membench_hybrid_retrieval_offline_20260715}"
mkdir -p "$OUTPUT_ROOT"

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
  echo "[retrieval-replay] $group"
  if [[ -s "$OUTPUT_ROOT/$group.json" ]]; then
    echo "[retrieval-replay] reuse completed $group"
    continue
  fi
  node --import tsx scripts/evaluate-membench-hybrid-retrieval.ts \
    --cases "$cases" \
    --traces "$traces" \
    --output "$OUTPUT_ROOT/$group.json"
done

jq -s '
  . as $groups
  | ($groups | map(.overall) | {
      total: (map(.total) | add),
      goldInState: (map(.goldInState) | add),
      baselineGoldRetrieved: (map(.baselineGoldRetrieved) | add),
      baselineGeneralGoldRetrieved: (map(.baselineGeneralGoldRetrieved) | add),
      hybridGoldCandidate: (map(.hybridGoldCandidate) | add),
      hybridGoldInjected: (map(.hybridGoldInjected) | add),
      baselineGeneralItems: (map(.meanBaselineGeneralCount * .total) | add),
      hybridCandidateItems: (map(.meanHybridCandidateCount * .total) | add),
      hybridInjectedItems: (map(.meanHybridInjectedCount * .total) | add)
    }) as $a
  | {
      groups: $groups,
      evaluatedRows: ($groups | map(.evaluatedRows) | add),
      aggregate: {
        total: $a.total,
        goldInState: $a.goldInState,
        goldInStateRate: ($a.goldInState / $a.total),
        baselineChoiceAwareRecallGivenState: ($a.baselineGoldRetrieved / $a.goldInState),
        baselineGeneralRecallGivenState: ($a.baselineGeneralGoldRetrieved / $a.goldInState),
        hybridCandidateRecallGivenState: ($a.hybridGoldCandidate / $a.goldInState),
        hybridInjectionRecallGivenState: ($a.hybridGoldInjected / $a.goldInState),
        meanBaselineGeneralCount: ($a.baselineGeneralItems / $a.total),
        meanHybridCandidateCount: ($a.hybridCandidateItems / $a.total),
        meanHybridInjectedCount: ($a.hybridInjectedItems / $a.total)
      }
    }
' "$OUTPUT_ROOT"/s?_??_??.json \
  > "$OUTPUT_ROOT/summary.8groups.json"
cat "$OUTPUT_ROOT/summary.8groups.json"
