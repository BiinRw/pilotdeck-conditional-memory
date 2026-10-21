# ECSMem memory manager: first integration

Recorded: 2026-10-20 (Asia/Shanghai).

## Scope

This iteration adds an ECSMem management tab to PilotDeck's existing Memory
panel. The original file-memory dashboard remains available.

The manager operates on **independent experimental working copies**. It does
not replace live chat extraction, retrieval, or state-controller behavior.
Editing a working copy does not modify archived experiment results or change
an agent's next answer. No model inference or external API calls are required.

## Data flow

```text
Archived facts and states / uploaded JSON snapshot
  -> schema checks and import transaction
  -> SQLite collection scoped to authenticated user and project
  -> searchable conditional state list
  -> evidence / history / manual audit detail
  -> active, enabled states
  -> existing buildStructuredEntityProfiles function
  -> entity fields, condition labels, memory-type distribution

Human edit + reason + revision
  -> optimistic concurrency check and key collision check
  -> state working-copy update + before/after audit in one transaction
  -> profile recomputation
```

Profiles are derived views, not another editable source of truth. They exclude
pending, conflicted, and manually disabled records. Applicability conditions
remain visible beside profile values. Missing context is displayed as
unspecified, not global applicability.

## Included samples

Source: `docs/qualitative_figure_data_2026-10-10/qualitative_cases.jsonl`.
These are three archived qualitative cases, **not entire benchmark datasets**.

| Dataset | Case | States |
| --- | --- | ---: |
| AlpsBench | sess_086436776300__6274 | 17 |
| MemBench | membench:paper:subdataset1:ps-fm:knowledge_update:events:0 | 60 |
| LoCoMo | conv-26:10 | 383 |

The export script includes facts/states and source labels only; it excludes
gold answers and evaluation outputs. It makes no model calls.

Important provenance limitation: this qualitative archive is already a
normalized export. All states in these selected cases carry `kind=fact`,
including some preference-like content. The manager preserves these labels
instead of inventing classifications. In AlpsBench, source identifiers such
as `state_1` are archive identifiers, not guaranteed original dialogue turn
indices. Original raw-history navigation is not implemented.

## Implemented operations

- Import built-in samples or uploaded snapshots; repeat import is idempotent.
- Filter by subject/text, kind, scope, status.
- Inspect supporting records, original state history and manual audits.
- Edit subject, attribute, context, scope, value and status with a mandatory
  correction reason; disable/enable without deleting evidence.
- Reject stale writes with HTTP 409; reject duplicate target keys instead of
  silently merging.
- Preserve original archive keys, including event-specific discriminators.
- Export working states and linked facts with enabled flags.
- Render entity profiles and memory-type distribution.

Manual corrections are **management operations**, not replay of model-driven
state transitions. Original `history`, `transitions`, and evidence remain
unchanged. Manual before/after snapshots are kept in a separate audit table.
The exported JSON is not a complete audit backup: audit history remains in
SQLite. Reimport creates new management revisions rather than restoring an
old optimistic-lock counter.

## Storage and entrypoints

Tables: `collections`, `states`, `audits`. SQLite uses WAL, foreign keys and
transactions. Collections are isolated by authenticated user and project;
project paths are namespaces, never arbitrary server-side file-read targets.

Integrated server default:
`~/.pilotdeck/ecsmem-manager.sqlite`.

Standalone demo default:
`PilotDeck/.data/ecsmem-demo.sqlite`.

Override either with `ECSMEM_DB_PATH`. Runtime database and generated sample
bundle are git-ignored. Back up SQLite using its backup facilities or stop the
service before copying; do not copy an active WAL database file alone.

| Purpose | File |
| --- | --- |
| Frontend | ui/src/components/memory/ECSMemPanel.tsx |
| Existing UI integration | ui/src/components/main-content/view/memory/MemoryPanel.tsx |
| Authenticated API | ui/server/routes/ecsmem.js |
| SQLite service | ui/server/services/ecsmemService.js |
| Demo server | ui/server/ecsmem-demo.js |
| Data preparation | scripts/prepare-ecsmem-demo.mjs |
| Service tests | ui/server/services/ecsmemService.test.js |
| Browser checks | ui/scripts/test-ecsmem-demo.mjs |

API prefix: `/api/ecsmem`, with `projectPath` query parameter.
Endpoints: GET `/examples`; POST `/examples/:id`; GET/POST `/collections`;
GET `/collections/:id`; PATCH `/collections/:id/states/:state`;
GET `/collections/:id/states/:state/audit`.

## Start

Requires Node 24 (tested with 24.14.1), installed repository dependencies,
and the local qualitative archive for preparing built-in examples.

From `PilotDeck/ui`:

```bash
npm run ecsmem:prepare
npm run ecsmem:demo
```

Default URL: `http://127.0.0.1:5199/ecsmem-demo.html`.
Set `ECSMEM_DEMO_PORT` to choose another port; HMR uses port + 1.
The demo is loopback-only, with a fixed local-demo identity and Host/Origin
checks. It is not an internet-facing authentication scheme.
The normal PilotDeck server uses its existing authentication middleware.

Running tmux session: `ecsmem_demo_20261020`.

```bash
tmux attach -t ecsmem_demo_20261020
```

For access from a laptop, forward server port 5199 using SSH or the editor's
port-forwarding feature. The browser URL then remains localhost.

## Verification

- Seven service tests pass: isolation/idempotence, audited correction,
  optimistic concurrency, persistence, disabled-profile exclusion, malformed
  input, three real dataset imports, identity collision and snapshot round trip.
- Playwright checks pass: import all three samples, display profiles, edit,
  reload persistence, audit, restore original value, desktop/mobile layout.
- Desktop 1440x1000 and mobile 390x844 screenshots inspected.
- Browser checks edit only the demo working copy and leave explicit audit
  records after restoring the value.
- Production frontend build succeeds.
- Repository-wide TypeScript check remains blocked by React type-version
  incompatibilities already present across the application; the same Lucide
  JSX type incompatibility affects the new page. No global dependency changes
  were made in this iteration.

```bash
npm run ecsmem:test
npm run build
node scripts/test-ecsmem-demo.mjs
```

Browser executable may be supplied with `PLAYWRIGHT_CHROMIUM_EXECUTABLE`.
Browser checks require the demo server running. Screenshots default to
`/tmp/ecsmem-demo-check`.

## Next integration step

Connect the online agent through a separate storage adapter, mapping live
session/user ownership explicitly. Then route extraction writes and retrieval
reads to that adapter, and expose query plans, selected states and injected
context in the UI. This requires verifying that manual corrections,
model updates, local exceptions and historical versions have consistent
precedence; the demo intentionally does not silently assume that contract.

## Visualization extension

Added `MemoryVisuals.tsx` and `visuals.css`, without changing storage or the
memory algorithms.

- The relationship graph follows recorded subject -> attribute -> condition
  -> value edges. It is an explicit field graph, not inferred entity-to-entity
  semantic relations. Each condition/value pair corresponds to one state.
- Subject, attribute and status selectors limit graph density. All statuses
  can be inspected; disabled/pending/conflicted nodes are not asserted to be
  active profile facts. Clicking condition/value opens that state's detail.
- The evolution view preserves the archived `transitions` array order and
  displays operation, timestamp, from/to values, reason and source evidence.
  A transition timestamp is a recorded maintenance timestamp, not necessarily
  the real-world date of the fact.
- Exception operations are indented branch markers, not overwrites of the
  default. Stored exception records remain expandable separately. The UI does
  not infer branch parentage or recovery operations missing from the archive.
- Manual management events are a separate audit timeline ordered by audit ID.
  It does not reinterpret manual corrections as extractor/controller actions.
- Missing transition logs produce an explicit empty state. No timeline is
  synthesized from the current value or fact history.

Browser regression: `node scripts/test-ecsmem-visuals.mjs`.
Uses the archived MemBench `climb_fest/location` creation and update
(`Miami, CA` -> `Miami, FL`), checks node navigation and absent-history handling,
and checks desktop/mobile layouts. No model calls or data changes.
Screenshots: `/tmp/ecsmem-visuals`.
