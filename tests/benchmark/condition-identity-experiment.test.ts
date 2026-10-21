import test from "node:test";
import assert from "node:assert/strict";
import { projectFacts, hasAnswer, renderState } from "../../scripts/evaluate-condition-identity.js";
import { buildStructuredMemoryStates, type StructuredMemoryFact } from "../../src/context/memory/structuredFacts/index.js";

const facts: StructuredMemoryFact[] = ["work", "travel"].map((context, i) => ({
  factId: String(i), kind: "preference", condition: {subject: "user", attribute: "drink", scope: "long_term", context},
  value: i ? "coffee" : "tea", canonicalValue: i ? "coffee" : "tea", evidence: i ? "I enjoy coffee." : "I enjoy tea.",
  sourceTurnId: String(i), sourceRole: "user", confidence: 0.9, createdAt: `2026-01-0${i+1}T00:00:00Z`, stateKey: context,
}));
test("key-only contrast preserves all semantic fields and exposes cross-condition collisions", () => {
  const original = JSON.stringify(facts);
  const full = buildStructuredMemoryStates(projectFacts(facts, "full"));
  const collapsed = buildStructuredMemoryStates(projectFacts(facts, "key_only_removed"));
  assert.equal(full.length, 2);
  assert.equal(collapsed.length, 1);
  assert.equal(collapsed[0]!.status, "conflicted");
  assert.deepEqual(projectFacts(facts, "key_only_removed").map(({stateKey, ...f}) => f), facts.map(({stateKey, ...f}) => f));
  assert.equal(JSON.stringify(facts), original);
});
test("condition text arm uses identical state transitions but keeps condition text outside executable fields", () => {
  const uncond = buildStructuredMemoryStates(projectFacts(facts, "unconditional"));
  const text = buildStructuredMemoryStates(projectFacts(facts, "condition_text"));
  assert.deepEqual(uncond, text);
  const map = new Map(facts.map((f) => [f.factId, f]));
  assert.match(renderState(text[0]!, map, "condition_text"), /work/);
  assert.doesNotMatch(renderState(uncond[0]!, map, "unconditional"), /work/);
});
test("answer coverage rejects empty strings and reverse substring matches", () => {
  assert.equal(hasAnswer("", "tea"), false);
  assert.equal(hasAnswer("tea", "tea and coffee"), false);
  assert.equal(hasAnswer("teapot", "tea"), false);
  assert.equal(hasAnswer("Tea, please", "tea"), true);
});
