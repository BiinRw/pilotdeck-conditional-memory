import test from "node:test";
import assert from "node:assert/strict";
import {
  executeStructuredMemoryQueryPlan,
  retrieveHybridStructuredMemoryStates,
  structuredMemoryRetrievalBudget,
  type StructuredMemoryQueryPlan,
  type StructuredMemoryState,
} from "../../src/context/memory/structuredFacts/index.js";

test("hybrid retrieval follows a reverse condition chain without answer choices", () => {
  const states = [
    state("nora", "birthday", "June 11th"),
    state("nora", "email", "nora@example.com"),
    state("mira", "birthday", "May 2nd"),
    state("mira", "email", "mira@example.com"),
  ];
  const plan: StructuredMemoryQueryPlan = {
    operation: "reverse_lookup",
    shouldExecute: true,
    confidence: 0.9,
    query: {
      rawText: "What is the email of the person whose birthday is June 11th?",
      attribute: "email",
      tokens: new Set(["email", "birthday", "june", "11th"]),
      condition: {
        attribute: "birthday",
        value: "June 11th",
        canonicalValue: "june 11th",
        tokens: new Set(["june", "11th"]),
      },
    },
    targetAttribute: "email",
    reasons: ["condition_lookup_query"],
  };

  const results = retrieveHybridStructuredMemoryStates(states, plan, 4);

  assert.equal(results[0]?.state.condition.subject, "nora");
  assert.equal(results[0]?.state.condition.attribute, "email");
  assert.match(results[0]?.reasons.join(" ") ?? "", /hybrid_rrf/);
  const wrongTargetRank = results.findIndex((result) => result.state.stateKey === "mira::email::long_term");
  assert.ok(wrongTargetRank === -1 || wrongTargetRank > 0);
});

test("retrieval budget adapts to the query operation", () => {
  const direct = plan("direct_lookup");
  const aggregate = plan("aggregate");
  const abstract = plan("abstract");

  assert.equal(structuredMemoryRetrievalBudget(direct), 12);
  assert.equal(structuredMemoryRetrievalBudget(aggregate), 64);
  assert.equal(structuredMemoryRetrievalBudget(abstract), 24);
});

test("executor can follow reverse links without entity profiles", () => {
  const states = [
    state("nora", "birthday", "June 11th"),
    state("nora", "email", "nora@example.com"),
    state("mira", "birthday", "May 2nd"),
    state("mira", "email", "mira@example.com"),
  ];
  const queryPlan: StructuredMemoryQueryPlan = {
    operation: "reverse_lookup",
    shouldExecute: true,
    confidence: 0.9,
    query: {
      rawText: "What is the email of the person whose birthday is June 11th?",
      attribute: "email",
      tokens: new Set(["email", "birthday", "june", "11th"]),
      condition: {
        attribute: "birthday",
        value: "June 11th",
        canonicalValue: "june 11th",
        tokens: new Set(["june", "11th"]),
      },
    },
    targetAttribute: "email",
    reasons: ["condition_lookup_query"],
  };

  const result = executeStructuredMemoryQueryPlan({
    states,
    plan: queryPlan,
    useEntityProfiles: false,
  });

  assert.equal(result?.answer, "nora@example.com");
  assert.match(result?.steps.join(" ") ?? "", /entity profiles disabled/);
});

function plan(operation: StructuredMemoryQueryPlan["operation"]): StructuredMemoryQueryPlan {
  return {
    operation,
    shouldExecute: true,
    confidence: 0.8,
    query: { rawText: "test query", tokens: new Set(["test", "query"]) },
    reasons: ["test"],
  };
}

function state(subject: string, attribute: string, value: string): StructuredMemoryState {
  const canonicalValue = value.toLowerCase();
  const stateKey = `${subject}::${attribute}::long_term`;
  return {
    stateKey,
    kind: "fact",
    condition: { subject, attribute, scope: "long_term" },
    value,
    canonicalValue,
    status: "active",
    confidence: 0.9,
    evidenceCount: 1,
    sourceFactIds: [`fact:${stateKey}`],
    lastSeenAt: "2026-07-15T00:00:00.000Z",
    history: [{
      value,
      canonicalValue,
      evidence: `${subject}'s ${attribute} is ${value}`,
      sourceTurnId: "0:1",
      confidence: 0.9,
      createdAt: "2026-07-15T00:00:00.000Z",
      operation: "create",
      effective: true,
    }],
  };
}
