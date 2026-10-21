import test from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import {
  applyMemoryEvent,
  applyMemoryEvents,
  conditionSignature,
  ConditionalMemoryStore,
  retrieveConditionalMemories,
  renderConditionalMemoryContext,
  type MemoryCondition,
  type MemoryEvent,
} from "../../src/context/memory/conditional/index.js";

test("conditional memory state machine creates p given condition c", () => {
  const event = memoryEvent({
    condition: { domain: "academic research", task: "explanation", object: "theory framework" },
    axis: "explanation_style",
    value: "prefers definition-first explanations",
    evidence: "以后你给我讲理论时，直接说定义和作用。",
  });

  const result = applyMemoryEvent([], event);

  assert.equal(result.transition.operation, "create");
  assert.equal(result.states.length, 1);
  assert.equal(result.states[0]?.conditionSignature, "domain:academic_research|task:explanation|object:theory_framework");
  assert.equal(result.states[0]?.axis, "explanation_style");
  assert.equal(result.states[0]?.value, "prefers definition-first explanations");
  assert.equal(result.states[0]?.status, "active");
});

test("conditional memory state machine reinforces same p under same c", () => {
  const first = memoryEvent({
    value: "prefers concise answers",
    evidence: "Prefer concise answers.",
    createdAt: "2026-06-25T01:00:00.000Z",
  });
  const second = memoryEvent({
    value: "prefers concise answers",
    evidence: "Keep it concise in future answers.",
    operationHint: "reinforce",
    createdAt: "2026-06-25T02:00:00.000Z",
  });

  const result = applyMemoryEvents([], [first, second]);

  assert.equal(result.states.length, 1);
  assert.equal(result.states[0]?.evidenceCount, 2);
  assert.equal(result.states[0]?.history.at(-1)?.operation, "reinforce");
  assert.equal(result.transitions.at(-1)?.operation, "reinforce");
});

test("conditional memory state machine updates conflicting p under same c", () => {
  const direct = memoryEvent({
    value: "prefers detailed explanations",
    evidence: "I prefer detailed explanations.",
    createdAt: "2026-06-25T01:00:00.000Z",
  });
  const concise = memoryEvent({
    value: "prefers concise explanations",
    evidence: "Actually, make explanations concise from now on.",
    operationHint: "replace",
    createdAt: "2026-06-25T02:00:00.000Z",
  });

  const result = applyMemoryEvents([], [direct, concise]);

  assert.equal(result.transitions.at(-1)?.operation, "update");
  assert.equal(result.states.length, 2);
  assert.equal(result.states.find((state) => state.value === "prefers detailed explanations")?.status, "weakened");
  assert.equal(result.states.find((state) => state.value === "prefers concise explanations")?.status, "active");
});

test("conditional memory store persists events and rebuilds current state", async () => {
  const tempRoot = await mkdtemp(path.join(os.tmpdir(), "pilotdeck-conditional-memory-"));
  const store = new ConditionalMemoryStore({
    pilotHome: path.join(tempRoot, "pilot-home"),
    projectRoot: path.join(tempRoot, "project"),
  });
  const sessionId = "conditional-store-test";

  try {
    await store.appendEvents(sessionId, [
      store.createEvent(memoryEvent({ sessionId, value: "prefers Chinese responses", axis: "language" })),
      store.createEvent(memoryEvent({ sessionId, value: "prefers concise answers", axis: "response_style" })),
    ]);
    const states = await store.rebuildStates(sessionId);

    assert.equal(states.length, 2);
    assert.deepEqual(states.map((state) => state.value).sort(), [
      "prefers Chinese responses",
      "prefers concise answers",
    ]);
    assert.equal((await store.readEvents(sessionId)).length, 2);
    assert.equal((await store.readStates(sessionId)).length, 2);
  } finally {
    await rm(tempRoot, { recursive: true, force: true });
  }
});

test("conditional retriever ranks memories by similar condition", () => {
  const condition: MemoryCondition = { domain: "academic_research", task: "explanation", object: "memory_system" };
  const result = applyMemoryEvent([], memoryEvent({
    condition,
    axis: "explanation_style",
    value: "prefers high-level summaries before code details",
    evidence: "先给我高层总结，不要直接说方法名。",
  }));

  const retrieved = retrieveConditionalMemories({
    query: "解释一下这个 memory system 的核心思想",
    states: result.states,
    maxItems: 3,
  });
  const rendered = renderConditionalMemoryContext(retrieved);

  assert.equal(retrieved.length, 1);
  assert.match(rendered, /Conditional User Memory/);
  assert.match(rendered, /prefers high-level summaries/);
});

test("conditional retriever activates a temporary exception only in its stated scope", () => {
  const base = memoryEvent({
    value: "prefers detailed explanations",
    evidence: "I normally prefer detailed explanations.",
  });
  const exception = memoryEvent({
    value: "prefers concise explanations",
    evidence: "Today, keep explanations concise.",
    operationHint: "exception",
    scope: "task_local",
    createdAt: "2026-06-25T02:00:00.000Z",
  });
  const states = applyMemoryEvents([], [base, exception]).states;

  const local = retrieveConditionalMemories({
    query: "Explain the memory system concisely today.",
    states,
  });
  const normal = retrieveConditionalMemories({
    query: "Explain the memory system normally.",
    states,
  });

  assert.equal(local.some((item) => item.state.value === "prefers concise explanations"), true);
  assert.equal(normal.some((item) => item.state.value === "prefers concise explanations"), false);
  assert.equal(normal.some((item) => item.state.value === "prefers detailed explanations"), true);
});

let eventCounter = 0;

function memoryEvent(overrides: Partial<MemoryEvent> = {}): MemoryEvent {
  eventCounter += 1;
  const condition = overrides.condition ?? {
    domain: "academic_research",
    task: "explanation",
    object: "memory_system",
  };
  return {
    eventId: `event-${eventCounter}`,
    sessionId: "conditional-memory-test",
    sourceRole: "user",
    condition,
    conditionSignature: conditionSignature(condition),
    axis: "response_style",
    value: "prefers concise answers",
    polarity: "prefer",
    scope: "long_term",
    operationHint: "create_or_update",
    evidence: "Prefer concise answers.",
    confidence: 0.9,
    createdAt: "2026-06-25T01:00:00.000Z",
    ...overrides,
  };
}
