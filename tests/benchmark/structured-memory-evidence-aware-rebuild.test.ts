import test from "node:test";
import assert from "node:assert/strict";
import {
  rebuildEvidenceAwareStructuredMemoryStates,
  type StructuredMemoryFact,
} from "../../src/context/memory/structuredFacts/index.js";

test("evidence-aware rebuild merges single-valued attributes across timestamp contexts", () => {
  const result = rebuildEvidenceAwareStructuredMemoryStates([
    fact("occupation", "Financial Analyst", "D1:1", "timestamp_8_may_2023"),
    fact("occupation", "Teacher", "D2:1", "timestamp_25_may_2023"),
  ]);

  assert.equal(result.states.length, 1);
  assert.equal(result.states[0]?.value, "Teacher");
  assert.equal(result.states[0]?.status, "active");
  assert.deepEqual(result.states[0]?.transitions?.map((item) => item.operation), ["create", "update"]);
});

test("evidence-aware rebuild keeps distinct activities as coexisting event states", () => {
  const result = rebuildEvidenceAwareStructuredMemoryStates([
    fact("activity", "playing and singing music", "D1:1"),
    fact("activity", "biking in nature", "D1:2"),
  ]);

  assert.equal(result.states.length, 2);
  assert.equal(result.diagnostics.conflictedStateCount, 0);
  assert.ok(result.states.every((state) => state.status === "active"));
});

test("evidence-aware rebuild reinforces equivalent non-episodic facts", () => {
  const result = rebuildEvidenceAwareStructuredMemoryStates([
    fact("hobby", "painting landscapes", "D1:1"),
    fact("hobby", "landscape painting", "D2:1"),
  ]);

  assert.equal(result.states.length, 1);
  assert.equal(result.states[0]?.status, "active");
  assert.deepEqual(result.states[0]?.transitions?.map((item) => item.operation), ["create", "reinforce"]);
});

test("evidence-aware rebuild derives an absolute event date from source timestamp", () => {
  const source = fact("activity", "went to an LGBTQ support group", "D1:3");
  source.evidence = "I went to a LGBTQ support group yesterday and it was so powerful.";
  const result = rebuildEvidenceAwareStructuredMemoryStates([source], {
    sourceTimestamps: { "D1:3": "1:56 pm on 8 May, 2023" },
  });

  assert.equal(result.diagnostics.derivedTemporalFactCount, 1);
  const temporal = result.facts.find((item) => item.condition.attribute === "time");
  assert.equal(temporal?.value, "7 May 2023");
  assert.equal(temporal?.canonicalValue, "2023-05-07");
  assert.ok(result.states.some((state) => state.value === "7 May 2023"));
});

function fact(
  attribute: string,
  value: string,
  sourceTurnId: string,
  context?: string,
): StructuredMemoryFact {
  return {
    factId: `fact:${sourceTurnId}:${attribute}:${value}`,
    kind: "fact",
    condition: {
      subject: "caroline",
      attribute,
      scope: "long_term",
      ...(context ? { context } : {}),
    },
    value,
    canonicalValue: value.toLowerCase(),
    evidence: value,
    sourceTurnId,
    sourceRole: "Caroline",
    confidence: 0.9,
    createdAt: sourceTurnId.startsWith("D1")
      ? "2026-08-01T00:00:00.000Z"
      : "2026-08-01T00:01:00.000Z",
    stateKey: `caroline::${attribute}::long_term${context ? `::${context}` : ""}`,
  };
}
