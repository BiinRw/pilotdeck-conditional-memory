import test from "node:test";
import assert from "node:assert/strict";
import {
  buildStructuredMemoryStates,
  removeStructuredMemoryConditionalRepresentation,
  type StructuredMemoryFact,
} from "../../src/context/memory/structuredFacts/index.js";

test("conditional-representation ablation creates independent flat text facts without mutating sources", () => {
  const source = [
    fact("session", "thesis_writing", "direct"),
    fact("task_local", "casual_chat", "detailed"),
  ];

  const flattened = removeStructuredMemoryConditionalRepresentation(source);
  const states = buildStructuredMemoryStates(flattened);

  assert.equal(source[0]!.condition.scope, "session");
  assert.equal(source[0]!.condition.context, "thesis_writing");
  assert.equal(flattened[0]!.condition.scope, "long_term");
  assert.equal(flattened[0]!.condition.context, undefined);
  assert.equal(flattened[0]!.condition.subject, "memory");
  assert.equal(flattened[0]!.condition.attribute, "fact");
  assert.match(flattened[0]!.value, /subject=user; attribute=answer_style; context=thesis_writing; value=direct/u);
  assert.notEqual(flattened[0]!.stateKey, flattened[1]!.stateKey);
  assert.equal(states.length, 2);
});

function fact(
  scope: StructuredMemoryFact["condition"]["scope"],
  context: string,
  value: string,
): StructuredMemoryFact {
  return {
    factId: `fact:${scope}:${context}`,
    kind: "preference",
    condition: { subject: "user", attribute: "answer_style", scope, context },
    value,
    canonicalValue: value,
    evidence: `The user prefers ${value} answers for ${context}.`,
    sourceTurnId: scope === "session" ? "0:1" : "0:2",
    sourceRole: "user",
    confidence: 0.9,
    createdAt: scope === "session" ? "2026-07-15T00:00:00.000Z" : "2026-07-15T00:01:00.000Z",
    stateKey: `user::answer_style::${scope}::${context}`,
  };
}
