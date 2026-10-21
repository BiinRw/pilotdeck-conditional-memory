#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/wangbinrui/research_projects/agent_project"
PILOT="$ROOT/PilotDeck"
CASES="$ROOT/long_memory_benchmark_data_locomo_cpmem"
RUN_ROOT="$ROOT/long_memory_benchmark_runs/locomo_gpt41mini_turn1_full_20260801"
BUILD_ROOT="$RUN_ROOT/build"
FINAL_ROOT="$RUN_ROOT/final_qa"
CONFIG="$PILOT/tests/benchmark/configs/openai_gpt41_mini_memory.yaml"
RETRIEVER="$ROOT/external_benchmarks/models/facebook-contriever-safetensors"
API_ENDPOINT="https://api.gptsapi.net/v1"
TOKENIZER="Qwen/Qwen2.5-7B-Instruct"

cd "$PILOT"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  OPENAI_API_KEY="$(
    node -e '
      const fs = require("node:fs");
      const YAML = require("yaml");
      const cfg = YAML.parse(fs.readFileSync(process.argv[1], "utf8"));
      process.stdout.write(String(cfg.model.providers.openai.apiKey || "").trim());
    ' "$CONFIG"
  )"
  export OPENAI_API_KEY
fi
if [[ -z "$OPENAI_API_KEY" ]]; then
  echo "OPENAI_API_KEY is not configured" >&2
  exit 2
fi

run_sample() {
  local worker="$1"
  local sample="$2"
  local output="$BUILD_ROOT/$worker/$sample"
  if [[ -s "$output/summary.json" && -s "$output/traces.jsonl" ]]; then
    echo "[locomo-gpt-full] reuse worker=$worker sample=$sample"
    return
  fi
  echo "[locomo-gpt-full] start worker=$worker sample=$sample"
  node dist/scripts/run-long-memory-benchmark.js \
    --config "$CONFIG" \
    --cases "$CASES/$sample/long_memory_cases.sample.jsonl" \
    --output-dir "$output" \
    --project-root "$PILOT" \
    --memory-strategy conditional \
    --structured-only \
    --shared-memory-groups \
    --structured-batch-size 1 \
    --structured-extractor-model openai/gpt-4.1-mini \
    --structured-max-output-tokens 2048 \
    --structured-aggregate-mode executor \
    --structured-ablation full \
    --disable-structured-entity-resolver \
    --disable-structured-query-planner \
    --skip-final-answer
  echo "[locomo-gpt-full] done worker=$worker sample=$sample"
}

run_worker() {
  local worker="$1"
  shift
  for sample in "$@"; do
    run_sample "$worker" "$sample"
  done
}

run_worker worker0 conv-26 conv-41 conv-43 conv-47 conv-49 &
worker0_pid=$!
run_worker worker1 conv-30 conv-42 conv-44 conv-48 conv-50 &
worker1_pid=$!
wait "$worker0_pid"
wait "$worker1_pid"

if [[ ! -s "$FINAL_ROOT/summary.json" ]]; then
  python scripts/run-locomo-dense-answer-replay.py \
    --cases-root "$CASES" \
    --baseline-root "$BUILD_ROOT" \
    --retriever-model "$RETRIEVER" \
    --retriever-device cpu \
    --retriever-batch-size 16 \
    --retriever-max-length 384 \
    --retrieval-mode state_evidence_fallback \
    --top-k 10 \
    --dense-k 20 \
    --lexical-k 20 \
    --fallback-k 50 \
    --input-token-budget 1024 \
    --answer-tokenizer-model "$TOKENIZER" \
    --endpoint "$API_ENDPOINT" \
    --api-key-env OPENAI_API_KEY \
    --model gpt-4.1-mini \
    --concurrency 8 \
    --max-output-tokens 96 \
    --output-dir "$FINAL_ROOT"
else
  echo "[locomo-gpt-full] reuse completed final QA: $FINAL_ROOT"
fi

printf 'LOCOMO_GPT41MINI_TURN1_FULL_DONE output=%s\n' "$RUN_ROOT"
