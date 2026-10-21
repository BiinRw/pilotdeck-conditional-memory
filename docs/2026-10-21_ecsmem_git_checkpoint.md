# ECSMem integration and experiment checkpoint

Date: 2026-10-21 (Asia/Shanghai).
Baseline: `0f43ab8` (Add conditional memory benchmarks and bottleneck report).

## Included changes

| Area | Changes | Main paths |
| --- | --- | --- |
| Management backend | SQLite collections/states/audits; isolated working copies; import/export; revision checks; manual corrections and disabling | `ui/server/services/ecsmemService.js`, `ui/server/routes/ecsmem.js` |
| Management frontend | Native Memory panel integration; conditional state filters, evidence/history, entity profiles, condition graph, transition timeline | `ui/src/components/memory/`, `MemoryPanel.tsx` |
| Online conversation | Dedicated ECSMem chat; model-backed extraction; existing normalization/controller; query-plan retrieval/execution and injection; persistence, idempotence, write retry and manual override protection | `ecsmemChat.js`, `ecsmemModel.js`, `MemoryChat.tsx` |
| Demo and tests | Loopback demo server; archived example preparation; backend and Playwright tests; opt-in live API smoke test | `ui/server/ecsmem-demo.js`, `ui/scripts/test-ecsmem-*`, `scripts/prepare-ecsmem-demo.mjs` |
| Memory engine | Accumulated conditional extraction, state maintenance, evidence-aware rebuild, entity profiles, hybrid/vector retrieval and semantic helpers | `src/context/memory/`, `src/cli/createLocalGateway.ts`, `src/context/index.ts` |
| Model compatibility | Structured response parsed-payload handling | `src/model/structuredOutput/extractStructuredOutput.ts` |
| AlpsBench experiments | Task runners, lifecycle/state handoff, soft and LLM judging, write-interval/condition-identity experiments | `scripts/run-alpsbench-*`, `scripts/evaluate-alps*`, related tests |
| MemBench experiments | Long-memory runner, query/executor replay, eight-group ablation queues, hybrid retrieval and Recall@10 analysis | `scripts/run-long-memory-benchmark.ts`, `scripts/*membench*` |
| LoCoMo experiments | Preparation, extraction/replay, evidence-aware state rebuilding, retrieval/representation/token-budget comparisons | `scripts/*locomo*` |
| Analysis and documentation | Semantic coverage, paired bootstrap, figure generation, reproducibility and archived textual reports | `scripts/`, top-level dated `docs/*.md` |
| Safe configuration examples | Four model templates with environment-based API credentials | `tests/benchmark/configs/*.example.yaml` |

The experiment changes accumulated across previous development sessions. This
checkpoint preserves them; it does not mean every experiment was rerun today.

## Scope boundaries

- Online chat is an independent ECSMem entrypoint, not replacement of the
  original tool-enabled PilotDeck Agent gateway.
- Memories remain isolated per conversation/user/project; cross-conversation
  identity sharing, complete task-scope expiry and manual-override unlocking
  remain future work.
- Runtime SQLite files, generated examples, benchmark outputs, figure assets,
  model weights and unrelated `shared_project_doc.txt` are not committed.
- Local API configuration files are not staged. Working credentials are not
  changed or deleted. Four separate safe templates are included.
- No remote push or history rewriting is part of this checkpoint.

## Verification record

- Prior integration verification: seven management-service tests and six
  online-service tests passed.
- Playwright checks covered management, graphs/timelines, online write/read,
  manual correction, reload persistence and desktop/mobile layouts.
- Two synthetic live API turns with gpt-4.1-mini verified write -> retrieve ->
  answer. This was an integration smoke test, not benchmark measurement.
- Repository-wide TypeScript checking has existing React type-version
  incompatibilities; it is not claimed clean.
- This commit is inspected for credential patterns and known local API-key
  values. That check is not an exhaustive security audit of Git history.

For setup and details see `2026-10-20_ecsmem_manager_demo.md`,
`2026-10-21_ecsmem_online_chat.md`, and
`tests/benchmark/configs/ECSMEM_CONFIGS.md`.
