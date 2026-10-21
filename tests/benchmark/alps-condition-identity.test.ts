import test from "node:test";
import assert from "node:assert/strict";
import { adaptFacts, rankCandidates, tokenRecall } from "../../scripts/evaluate-alps-condition-identity.js";

test("adapter reads pre-filter window facts and preserves conditions and order", () => {
  const trace = {memoryReplay: {conditionalSeed: {turnExtractions: [
    {turnIndex: 8, facts: [{dimension: "drink", value: "tea", condition: "work", source_text: "Tea at work", memory_scope: "session"}]},
    {turnIndex: 18, facts: [{dimension: "drink", value: "coffee", condition: "travel", source_text: "Coffee on trips"}]},
  ], seededFacts: []}}};
  const original = JSON.stringify(trace), fs = adaptFacts(trace, "s");
  assert.equal(fs.length, 2);
  assert.equal(fs[0]!.condition.context, "work");
  assert.equal(fs[0]!.condition.scope, "session");
  assert.ok(fs[0]!.createdAt < fs[1]!.createdAt);
  assert.notEqual(fs[0]!.stateKey, fs[1]!.stateKey);
  assert.equal(JSON.stringify(trace), original);
  assert.throws(() => adaptFacts({}, "s"), /No saved/);
});
test("candidate ranking never uses colliding memory ids as identity", () => {
  const ranked = rankCandidates("coffee", [{memory_id: "m1", value: "tea"}, {memory_id: "m1", value: "coffee"}], []);
  assert.equal(ranked[0]!.value, "coffee");
  assert.equal(ranked.length, 2);
});
test("token coverage is directional and not semantic judging", () => {
  assert.equal(tokenRecall("tea", "tea and coffee"), 1/3);
  assert.equal(tokenRecall("coffee and tea", "tea"), 1);
  assert.equal(tokenRecall("tea", ""), 0);
});
