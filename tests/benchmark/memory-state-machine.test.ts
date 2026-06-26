import test from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import {
  shouldRetrievePreferenceState,
  shouldWritePreferenceState,
} from "../../src/context/memory/MemoryStatePolicy.js";
import {
  evaluateMemoryStateTransition,
  type MemoryStateTransitionInput,
} from "../../src/context/memory/MemoryStateMachine.js";
import {
  buildPreferenceStates,
  SelectiveMemoryStore,
  type PreferenceDimension,
  type PreferenceEvidenceRecord,
  type PreferenceState,
} from "../../src/context/memory/SelectiveMemoryStore.js";

test("memory state machine creates a conditional state from first supported evidence", () => {
  const decision = evaluateMemoryStateTransition(inputFor([
    evidence({
      value: "direct definitions first",
      confidence: 0.9,
      persistenceGuess: "stable",
      evidenceText: "以后直接说定义和作用。",
    }),
  ]));

  assert.equal(decision.operation, "create");
  assert.equal(decision.lifecycleStatus, "active_conditional");
  assert.equal(decision.compatibilityStatus, "conditional");
  assert.ok(decision.transitionScore >= 0.45);
});

test("memory state machine reinforces stable state after repeated explicit evidence", () => {
  const decision = evaluateMemoryStateTransition(inputFor([
    evidence({
      value: "direct definitions first",
      confidence: 0.88,
      persistenceGuess: "stable",
      createdAt: "2026-06-24T01:00:00.000Z",
    }),
    evidence({
      value: "direct definitions first",
      confidence: 0.92,
      persistenceGuess: "stable",
      updateType: "reinforce",
      createdAt: "2026-06-24T02:00:00.000Z",
    }),
  ]));

  assert.equal(decision.operation, "reinforce");
  assert.equal(decision.lifecycleStatus, "active_stable");
  assert.equal(decision.compatibilityStatus, "stable");
});

test("memory state machine preserves ephemeral signals as session exceptions", () => {
  const decision = evaluateMemoryStateTransition(inputFor([
    evidence({
      value: "answer in exactly three words for this task only",
      confidence: 0.86,
      persistenceGuess: "ephemeral",
      evidenceText: "For this task only, answer in exactly three words.",
    }),
  ]));

  assert.equal(decision.operation, "exception");
  assert.equal(decision.lifecycleStatus, "session_exception");
  assert.equal(decision.compatibilityStatus, "ephemeral");
});

test("preference aggregation records replace transition and weakens previous value", () => {
  const states = buildPreferenceStates("state-machine-unit", [
    evidence({
      value: "direct answers",
      confidence: 0.9,
      persistenceGuess: "stable",
      evidenceText: "I prefer direct answers.",
      createdAt: "2026-06-24T01:00:00.000Z",
    }),
    evidence({
      value: "concise answers",
      confidence: 0.92,
      persistenceGuess: "stable",
      updateType: "replace",
      targetPreviousValue: "direct answers",
      evidenceText: "From now on, concise answers instead of direct answers.",
      createdAt: "2026-06-24T02:00:00.000Z",
    }),
  ]);

  assert.equal(states.length, 1);
  assert.equal(states[0]?.value, "concise answers");
  assert.equal(states[0]?.lastTransition, "replace");
  assert.equal(states[0]?.lifecycleStatus, "active_conditional");
  assert.equal(states[0]?.conflictCount, 1);

  const oldValue = states[0]?.history.find((item) => item.value === "direct answers");
  assert.ok(oldValue);
  assert.equal(oldValue.lastTransition, "weaken");
  assert.equal(oldValue.lifecycleStatus, "weakened");
});

test("preference aggregation emits multiple coexisting states in the same condition", () => {
  const states = buildPreferenceStates("state-machine-coexisting", [
    evidence({
      value: "concise answers",
      confidence: 0.9,
      persistenceGuess: "stable",
      evidenceText: "Use concise answers.",
      createdAt: "2026-06-24T01:00:00.000Z",
    }),
    evidence({
      value: "direct definitions first",
      confidence: 0.88,
      persistenceGuess: "stable",
      evidenceText: "Start with direct definitions first.",
      createdAt: "2026-06-24T02:00:00.000Z",
    }),
  ]);

  assert.deepEqual(
    states.map((item) => item.value).sort(),
    ["concise answers", "direct definitions first"],
  );
  assert.equal(new Set(states.map((item) => item.preferenceId)).size, 2);
  assert.ok(states.every((item) => item.lifecycleStatus === "active_conditional"));
});

test("memory state policy keeps pending out of writes and only retrieves it for memory queries", () => {
  const pending = state({
    lifecycleStatus: "pending",
    status: "conditional",
    transitionScore: 0.31,
  });
  const deprecated = state({
    lifecycleStatus: "deprecated",
    status: "deprecated",
    transitionScore: 0,
  });

  assert.equal(shouldWritePreferenceState(pending), false);
  assert.equal(shouldRetrievePreferenceState(pending, { isMemoryQuery: false }), false);
  assert.equal(shouldRetrievePreferenceState(pending, { isMemoryQuery: true }), true);
  assert.equal(shouldWritePreferenceState(deprecated), false);
  assert.equal(shouldRetrievePreferenceState(deprecated, { isMemoryQuery: true }), false);
});

test("store rebuilds retrievable buckets from approved preference states", async () => {
  const tempRoot = await mkdtemp(path.join(os.tmpdir(), "pilotdeck-memory-state-policy-"));
  const store = new SelectiveMemoryStore({
    pilotHome: path.join(tempRoot, "pilot-home"),
    projectRoot: path.join(tempRoot, "project"),
  });
  const sessionId = "state-machine-rebuild";
  await store.append(sessionId, [
    store.createEntry({
      content: "direct answers",
      evidence: "I prefer direct answers.",
      informationType: "stable_preference",
      memoryTarget: "profile",
      sourceRole: "user",
      sessionId,
      updatedAt: "2026-06-24T01:00:00.000Z",
    }),
  ]);

  try {
    const evidences = [
      evidence({
        value: "direct answers",
        confidence: 0.9,
        persistenceGuess: "stable",
        evidenceText: "I prefer direct answers.",
        createdAt: "2026-06-24T01:00:00.000Z",
      }),
      evidence({
        value: "concise answers",
        confidence: 0.92,
        persistenceGuess: "stable",
        updateType: "replace",
        targetPreviousValue: "direct answers",
        evidenceText: "From now on, concise answers instead of direct answers.",
        createdAt: "2026-06-24T02:00:00.000Z",
      }),
    ];
    await store.appendEvidence(sessionId, evidences);
    const states = await store.aggregateEvidence(sessionId);
    await store.rebuildEntriesFromPreferenceStates({ sessionId, states, evidences });
    const buckets = await store.readAll(sessionId);

    assert.deepEqual(buckets.profile.map((entry) => entry.content), ["concise answers"]);
    assert.equal(buckets.task_memory.length, 0);
  } finally {
    await rm(tempRoot, { recursive: true, force: true });
  }
});

let evidenceCounter = 0;

function evidence(input: {
  value: string;
  dimension?: PreferenceDimension;
  confidence?: number;
  persistenceGuess?: PreferenceEvidenceRecord["persistenceGuess"];
  updateType?: PreferenceEvidenceRecord["updateType"];
  targetPreviousValue?: string;
  evidenceText?: string;
  createdAt?: string;
}): PreferenceEvidenceRecord {
  evidenceCounter += 1;
  return {
    evidenceId: `ev-${evidenceCounter}`,
    sessionId: "state-machine-unit",
    sourceRole: "user",
    signalType: "explicit",
    informationType: "stable_preference",
    memoryTarget: "profile",
    condition: "explanation",
    conditionSlots: {
      interactionType: "explanation",
    },
    preference: {
      dimension: input.dimension ?? "response_style",
      value: input.value,
    },
    confidence: input.confidence ?? 0.9,
    persistenceGuess: input.persistenceGuess ?? "stable",
    updateType: input.updateType ?? "new",
    targetPreviousValue: input.targetPreviousValue,
    evidenceText: input.evidenceText ?? `User prefers ${input.value}.`,
    createdAt: input.createdAt ?? "2026-06-24T01:00:00.000Z",
  };
}

function inputFor(
  evidences: PreferenceEvidenceRecord[],
  overrides: Partial<MemoryStateTransitionInput> = {},
): MemoryStateTransitionInput {
  const latest = evidences.reduce((best, item) =>
    Date.parse(item.createdAt) > Date.parse(best.createdAt) ? item : best
  );
  const explicitCount = evidences.filter((item) => item.signalType === "explicit").length;
  return {
    value: latest.preference.value,
    evidences,
    confidence: average(evidences.map((item) => item.confidence)),
    evidenceCount: evidences.length,
    explicitCount,
    implicitCount: evidences.length - explicitCount,
    conflictCount: 0,
    lastSeenAt: latest.createdAt,
    condition: latest.condition,
    conflictSignal: "none",
    targetedBy: [],
    favoredBy: [],
    ...overrides,
  };
}

function average(values: number[]): number {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function state(overrides: Partial<PreferenceState> = {}): PreferenceState {
  return {
    preferenceId: "state-1",
    sessionId: "state-machine-unit",
    memoryTarget: "profile",
    informationType: "stable_preference",
    dimension: "response_style",
    value: "concise answers",
    condition: "explanation",
    conditionKey: "interaction:explanation",
    conditionSlots: {
      interactionType: "explanation",
    },
    score: 0.5,
    strength: 0.5,
    confidence: 0.8,
    evidenceCount: 1,
    explicitCount: 1,
    implicitCount: 0,
    conflictCount: 0,
    crossSessionCount: 1,
    lastSeenAt: "2026-06-24T01:00:00.000Z",
    status: "conditional",
    sourceEvidenceIds: ["ev-state"],
    history: [],
    ...overrides,
  };
}
