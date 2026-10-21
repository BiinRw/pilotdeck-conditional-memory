import test from "node:test";
import assert from "node:assert/strict";
import {
  buildStructuredMemoryStates,
  executeStructuredMemoryQueryPlan,
  inferStructuredMemoryQueryPlan,
  type StructuredMemoryFact,
} from "../../src/context/memory/structuredFacts/index.js";

test("a local exception applies only when its condition is present", () => {
  const states = buildStructuredMemoryStates([
    memoryFact("base", "detailed", "I prefer detailed explanations.", "2026-01-01T00:00:00Z"),
    memoryFact("exception", "concise", "Today, keep this explanation concise.", "2026-01-02T00:00:00Z"),
  ]);

  const local = executeStructuredMemoryQueryPlan({
    states,
    plan: inferStructuredMemoryQueryPlan({
      question: "What response style should the user use for technical explanations today?",
    }),
  });
  const normal = executeStructuredMemoryQueryPlan({
    states,
    plan: inferStructuredMemoryQueryPlan({
      question: "What response style should the user normally use for technical explanations?",
    }),
  });

  assert.equal(local?.answer, "concise");
  assert.equal(normal?.answer, "detailed");
});

test("a historical query resolves the previous valid state", () => {
  const states = buildStructuredMemoryStates([
    memoryFact("old", "Paris", "I live in Paris.", "2026-01-01T00:00:00Z", "fact", "location", ""),
    memoryFact("new", "Berlin", "I live in Berlin.", "2026-02-01T00:00:00Z", "fact", "location", ""),
  ]);
  const result = executeStructuredMemoryQueryPlan({
    states,
    plan: inferStructuredMemoryQueryPlan({
      question: "Where did the user live before moving to Berlin?",
    }),
  });

  assert.equal(result?.answer, "Paris");
  assert.equal(states[0]?.previousValues?.[0]?.validTo, "2026-02-01T00:00:00Z");
});

function memoryFact(
  factId: string,
  value: string,
  evidence: string,
  createdAt: string,
  kind: StructuredMemoryFact["kind"] = "preference",
  attribute = "response_style",
  context = "technical_explanation",
): StructuredMemoryFact {
  return {
    factId,
    kind,
    condition: {
      subject: "user",
      attribute,
      scope: "long_term",
      ...(context ? { context } : {}),
    },
    value,
    canonicalValue: value.toLowerCase(),
    evidence,
    sourceTurnId: factId,
    sourceRole: "user",
    confidence: 0.9,
    createdAt,
    stateKey: `user::${attribute}::long_term${context ? `::${context}` : ""}`,
  };
}
