#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PILOT="$ROOT/PilotDeck"
OUT="${OUT:-$ROOT/long_memory_benchmark_data_locomo_cpmem}"
SAMPLES=(conv-26 conv-30 conv-41 conv-42 conv-43 conv-44 conv-47 conv-48 conv-49 conv-50)

cd "$PILOT"
npm run build

for sample in "${SAMPLES[@]}"; do
  node dist/scripts/prepare-long-memory-benchmarks.js \
    --source-root "$ROOT/external_benchmarks" \
    --output-dir "$OUT/$sample" \
    --benchmarks locomo \
    --locomo-sample-ids "$sample" \
    --limit-per-dataset 1986 \
    --no-trim-history
done

printf 'LOCOMO_PREPARED output=%s\n' "$OUT"
