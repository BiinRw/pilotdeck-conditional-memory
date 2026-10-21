#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/wangbinrui/research_projects/agent_project"
PILOT="$ROOT/PilotDeck"
FULL_CASES="$ROOT/long_memory_benchmark_data_locomo_cpmem"
SMALL_ROOT="$ROOT/long_memory_benchmark_data_locomo_extractor_ablation"
SMALL_CASES="$SMALL_ROOT/conv-26/long_memory_cases.sample.jsonl"
BASELINE="$ROOT/long_memory_benchmark_runs/locomo_cpmem_qwen_20260722"
PLANNER="$ROOT/long_memory_benchmark_runs/locomo_cpmem_qwen_resolver_planner_20260723"
RETRIEVER="$ROOT/external_benchmarks/models/facebook-contriever-safetensors"
TOKENIZER="Qwen/Qwen2.5-7B-Instruct"
API_ENDPOINT="https://api.gptsapi.net/v1"
GPT_CONFIG="$PILOT/tests/benchmark/configs/openai_gpt41_mini_memory.yaml"
QWEN_CONFIG="$PILOT/tests/benchmark/configs/local_qwen25_7b_gpu3_memory.yaml"
RUN_DATE="20260801"

cd "$PILOT"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  OPENAI_API_KEY="$(
    node -e '
      const fs = require("node:fs");
      const YAML = require("yaml");
      const cfg = YAML.parse(fs.readFileSync(process.argv[1], "utf8"));
      process.stdout.write(String(cfg.model.providers.openai.apiKey || "").trim());
    ' "$GPT_CONFIG"
  )"
  export OPENAI_API_KEY
fi
if [[ -z "$OPENAI_API_KEY" ]]; then
  echo "OPENAI_API_KEY is not configured" >&2
  exit 2
fi

# Experiment A: fixed Qwen-built states and retrieval contexts; only the answer
# model changes from local Qwen to GPT-4.1-mini.
python scripts/run-locomo-dense-answer-replay.py \
  --cases-root "$FULL_CASES" \
  --baseline-root "$BASELINE" \
  --planner-root "$PLANNER" \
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
  --output-dir "$ROOT/long_memory_benchmark_runs/locomo_state_evidence_fallback_finalqa_gpt41mini_$RUN_DATE"

# Experiment B: 18 questions over the same first four sessions (76 turns).
# Both variants extract every turn; retrieval and GPT final answering are fixed.
python scripts/prepare-locomo-extractor-ablation.py \
  --input "$FULL_CASES/conv-26/long_memory_cases.sample.jsonl" \
  --output "$SMALL_CASES" \
  --session-count 4 \
  --questions-per-category 4

for extractor in qwen gpt41mini; do
  run_root="$ROOT/long_memory_benchmark_runs/locomo_extractor_${extractor}_turn1_small_$RUN_DATE"
  if [[ "$extractor" == "qwen" ]]; then
    config="$QWEN_CONFIG"
    extractor_model="local-qwen/Qwen/Qwen2.5-7B-Instruct"
  else
    config="$GPT_CONFIG"
    extractor_model="openai/gpt-4.1-mini"
  fi

  if [[ ! -s "$run_root/build/traces.jsonl" ]]; then
    node dist/scripts/run-long-memory-benchmark.js \
      --config "$config" \
      --cases "$SMALL_CASES" \
      --output-dir "$run_root/build" \
      --project-root "$PILOT" \
      --memory-strategy conditional \
      --structured-only \
      --shared-memory-groups \
      --structured-batch-size 1 \
      --structured-extractor-model "$extractor_model" \
      --structured-max-output-tokens 2048 \
      --structured-aggregate-mode executor \
      --structured-ablation full \
      --disable-structured-entity-resolver \
      --disable-structured-query-planner
  else
    echo "[locomo-ablation] reuse completed build: $run_root/build"
  fi

  if [[ ! -s "$run_root/final_qa/summary.json" ]]; then
    python scripts/run-locomo-dense-answer-replay.py \
      --cases-root "$SMALL_ROOT" \
      --baseline-root "$run_root/build" \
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
      --concurrency 4 \
      --max-output-tokens 96 \
      --output-dir "$run_root/final_qa"
  else
    echo "[locomo-ablation] reuse completed final QA: $run_root/final_qa"
  fi
done

printf 'LOCOMO_GPT41MINI_ANSWER_EXTRACTOR_ABLATION_DONE\n'
