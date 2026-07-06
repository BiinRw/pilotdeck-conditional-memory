# Memory System Progress, Results, and Bottlenecks

Timestamp: 2026-07-06 12:03:33 CST

## Current Method

The current memory system is built around conditional structured memory:

```text
p | c
```

That is, a memory value or preference `p` is stored under an explicit condition `c`.

The main pipeline is:

```text
multi-turn dialogue
-> structured memory fact extraction
-> programmatic normalization
-> conditional memory states
-> state transition handling
-> entity profile construction
-> query-aware retrieval / execution / table injection
-> final model answer
```

The current implementation supports:

- Evidence-grounded structured memory facts.
- Conditional state construction.
- State transitions for create, reinforce, update, conflict, and exception-like cases.
- Entity profile construction from memory states.
- Query-aware modes for direct lookup, reverse lookup, aggregate, transform, and related memory queries.
- Multiple aggregate handling modes: executor, model table aggregation, hybrid table aggregation, and raw-history aggregation.

## Key MemBench Results

### Qwen2.5-7B Structured Memory Results

| Dataset / subset | Size | Correct | Accuracy | Value Correct | Value Accuracy | Notes |
|---|---:|---:|---:|---:|---:|---|
| ThirdAgent simple / roles | 300 | 242 | 80.67% | 262 | 87.33% | Strong simple lookup performance. |
| ThirdAgent knowledge_update / roles | 300 | 244 | 81.33% | 263 | 87.67% | State update path works well. |
| ThirdAgent conditional / roles | 300 | 202 | 67.33% | 227 | 75.67% | Improved by reverse retrieval and state-machine fixes, but still below simple/update. |
| ThirdAgent noisy / roles tail | 157 | 97 | 61.78% | 105 | 66.88% | Only tail-from-144 run is currently summarized. |
| ThirdAgent post_processing / roles baseline | 300 | 109 | 36.33% | 112 | 37.33% | Weak without executor/query-aware processing. |
| ThirdAgent post_processing / roles executor replay | 300 | 185 | 61.67% | 193 | 64.33% | Executor/query-aware processing gives major improvement. |
| ThirdAgent highlevel / movie | 300 | 12 | 4.00% | 12 | 4.00% | Current memory format does not handle abstract/high-level reasoning well. |
| ThirdAgent comparative / roles | 300 | 73 | 24.33% | 73 | 24.33% | Comparative reasoning remains weak. |

### Aggregative / Roles Results

| Mode | Model | Size | Correct | Accuracy | Value Correct | Value Accuracy |
|---|---|---:|---:|---:|---:|---:|
| SQLite executor replay | Qwen2.5-7B | 279 | 128 | 45.88% | 129 | 46.24% |
| Entity-link + normalization v3 executor | Qwen2.5-7B | 279 | 144 | 51.61% | 146 | 52.33% |
| Model aggregation table | Qwen2.5-7B | 50 | 29 | 58.00% | 29 | 58.00% |
| Hybrid aggregation table | Qwen2.5-7B | 50 | 29 | 58.00% | 29 | 58.00% |
| Raw history aggregation | Qwen2.5-7B | 50 | 29 | 58.00% | 29 | 58.00% |
| Hybrid aggregation table | GPT-5 mini | 50 | 31 | 62.00% | 31 | 62.00% |

Important aggregate finding:

```text
Qwen executor == Qwen model-table == Qwen hybrid-table == Qwen raw-history on the first 50 cases.
```

All Qwen modes got the same 29/50 correct cases. This means the aggregate bottleneck is not mainly caused by structured memory compression. Giving Qwen the raw dialogue history did not improve performance over the structured table or executor modes.

GPT-5 mini improved from 58% to 62% on the same 50 cases, but only by 2 cases. This suggests that final model strength matters, but is not the main bottleneck.

## Current Interpretation

The system performs reasonably well on:

- Simple profile lookup.
- Knowledge update.
- Conditional retrieval after reverse-retrieval fixes.
- Some post-processing tasks after executor/query-aware processing.

The system remains weak on:

- Aggregative reasoning.
- Comparative reasoning.
- High-level abstraction.
- Relation-scope and region-scope interpretation.

For aggregative tasks, current evidence suggests the bottleneck is a combination of:

- Model-side counting and aggregation difficulty.
- Ambiguous benchmark counting scope.
- Gold answers that may not always match literal raw-history counting.
- Entity/profile construction errors in some cases.
- Location and relation-scope ambiguity.

It is not primarily caused by memory compression, because raw-history injection did not improve Qwen accuracy.

## Recent Implementation Changes

Recent code changes added or improved:

- Structured entity profile construction from memory states.
- Evidence-aware relation tags for family/work/user entities.
- Person-name based entity linking.
- Work-location normalization from evidence such as `works in` and `based in`.
- Snapshot read-time state rebuilding from stored facts, so normalization changes apply to replayed traces.
- Aggregate handling modes:
  - `executor`
  - `model`
  - `hybrid`
  - `raw_history`

## Main Bottlenecks

1. Aggregative benchmark accuracy is still not high enough.
2. Final answer model is not the only issue; Qwen raw-history and structured-table modes produce the same 58% on first 50 aggregate cases.
3. Some benchmark questions appear to depend on implicit counting rules rather than literal historical facts.
4. Comparative and high-level subsets are not yet well supported by the current `p|c` profile-state representation.
5. The current entity profile still needs better handling of relation scope, region scope, and multi-hop semantic conditions.

## Recommended Next Steps

1. Build an aggregate error audit script:

```text
raw history count
structured table count
executor count
gold answer
error category
```

2. Separate errors into:

- Model counting failure.
- Extractor/state/profile failure.
- Ambiguous benchmark scope.
- Gold likely inconsistent with literal context.
- Missing query-specific reasoning operator.

3. Keep the current conditional memory method as the main research direction, but avoid overfitting aggregate benchmark rules.

4. For paper experiments, report module-level diagnostics instead of only final task accuracy:

- fact coverage
- state coverage
- retrieval coverage
- entity profile correctness
- executor correctness
- final model following rate

5. Treat aggregative/comparative/high-level subsets as stress tests for query-aware memory execution rather than as pure memory extraction benchmarks.
