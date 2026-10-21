import test from "node:test";
import assert from "node:assert/strict";
import { shouldPromoteToConditionalPreferenceState } from "../../src/context/memory/hybridMemoryPolicy.js";

test("promotes preferences and constraints into conditional state", () => {
  assert.equal(shouldPromoteToConditionalPreferenceState({ axis: "response_style", polarity: "prefer" }), true);
  assert.equal(shouldPromoteToConditionalPreferenceState({ axis: "food", polarity: "disprefer" }), true);
  assert.equal(shouldPromoteToConditionalPreferenceState({ axis: "budget", polarity: "constraint" }), true);
});

test("keeps ordinary episodes and profile facts in the base memory layer", () => {
  assert.equal(shouldPromoteToConditionalPreferenceState({ axis: "identity", polarity: "fact" }), false);
  assert.equal(shouldPromoteToConditionalPreferenceState({ axis: "relationship", polarity: "fact" }), false);
  assert.equal(shouldPromoteToConditionalPreferenceState({ axis: "personal_event", polarity: "fact" }), false);
  assert.equal(shouldPromoteToConditionalPreferenceState({ axis: "project_context", polarity: "need" }), false);
});
