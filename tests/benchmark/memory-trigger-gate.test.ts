import test from "node:test";
import assert from "node:assert/strict";
import { decideMemoryTriggerByRules } from "../../src/context/memory/MemoryTriggerGate.js";

test("memory trigger gate skips ordinary concept questions", () => {
  const decision = decideMemoryTriggerByRules({
    sessionId: "unit",
    userSegments: ["What is a POMDP?"],
  });

  assert.equal(decision.shouldExtract, false);
  assert.equal(decision.action, "skip");
  assert.equal(decision.disposition, "skip");
});

test("memory trigger gate triggers durable preference extraction", () => {
  const decision = decideMemoryTriggerByRules({
    sessionId: "unit",
    userSegments: ["以后你给我讲理论时，不要类比，直接说定义和作用。"],
  });

  assert.equal(decision.shouldExtract, true);
  assert.equal(decision.action, "extract");
  assert.equal(decision.disposition, "trigger");
  assert.ok(decision.lanes.includes("preference"));
});

test("memory trigger gate recognizes profile facts", () => {
  const decision = decideMemoryTriggerByRules({
    sessionId: "unit",
    userSegments: ["I work as a robotics researcher in Zurich."],
  });

  assert.equal(decision.shouldExtract, true);
  assert.equal(decision.action, "extract");
  assert.ok(decision.lanes.includes("profile"));
});

test("memory trigger gate rejects sensitive-only signals", () => {
  const decision = decideMemoryTriggerByRules({
    sessionId: "unit",
    userSegments: ["My API key is sk-test-secret-value."],
  });

  assert.equal(decision.shouldExtract, false);
  assert.equal(decision.action, "reject_sensitive");
  assert.deepEqual(decision.lanes, ["sensitive"]);
});

test("memory trigger gate marks weak personal context as ambiguous", () => {
  const decision = decideMemoryTriggerByRules({
    sessionId: "unit",
    userSegments: ["My current draft is about memory evaluation."],
  });

  assert.equal(decision.shouldExtract, true);
  assert.equal(decision.action, "extract");
  assert.equal(decision.disposition, "ambiguous");
  assert.ok(decision.lanes.includes("detail"));
});
