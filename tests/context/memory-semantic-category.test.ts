import test from "node:test";
import assert from "node:assert/strict";
import { classifyMemorySemanticCategory } from "../../src/context/memory/semanticCategory.js";

test("classifies memory semantics independently from benchmark labels", () => {
  assert.equal(classifyMemorySemanticCategory({ dimension: "identity", polarity: "fact" }), "profile");
  assert.equal(classifyMemorySemanticCategory({ dimension: "possession", polarity: "fact" }), "possession");
  assert.equal(classifyMemorySemanticCategory({ dimension: "health_context", polarity: "fact" }), "health");
  assert.equal(classifyMemorySemanticCategory({ dimension: "personal_event", polarity: "fact" }), "experience");
  assert.equal(classifyMemorySemanticCategory({ dimension: "project_context", polarity: "fact" }), "project");
});

test("preserves boundary semantics before generic need classification", () => {
  assert.equal(
    classifyMemorySemanticCategory({ dimension: "need", polarity: "constraint", sourceKind: "user_constraint" }),
    "boundary",
  );
  assert.equal(classifyMemorySemanticCategory({ dimension: "need", polarity: "need", sourceKind: "user_goal" }), "goal");
  assert.equal(classifyMemorySemanticCategory({ dimension: "response_style", polarity: "prefer" }), "preference");
});
