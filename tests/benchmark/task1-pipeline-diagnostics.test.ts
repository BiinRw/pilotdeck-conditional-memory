import test from "node:test";
import assert from "node:assert/strict";
import {
  evaluateMemoryStage,
  oracleSelectForGoldCoverage,
  valueCoverageScore,
} from "../../src/benchmark/task1PipelineDiagnostics.js";

test("pipeline diagnostics scores paraphrased memory values above threshold", () => {
  const score = valueCoverageScore(
    { value: "Prefers quiet, less crowded tourist destinations" },
    { value: "Prefers quiet and uncrowded places for travel" },
  );

  assert.ok(score >= 0.45);
});

test("pipeline diagnostics computes value-only precision and recall", () => {
  const result = evaluateMemoryStage({
    stage: "unit",
    goldItems: [
      { value: "Valera is a friend" },
      { value: "Curious about Openpyxl functionality" },
    ],
    predItems: [
      { value: "Valera is the user's friend" },
      { value: "Likes spicy food" },
    ],
    threshold: 0.45,
  });

  assert.equal(result.coveredGold, 1);
  assert.equal(result.coveredPred, 1);
  assert.equal(result.precision, 0.5);
  assert.equal(result.recall, 0.5);
});

test("pipeline diagnostics oracle top-k maximizes gold coverage", () => {
  const selected = oracleSelectForGoldCoverage({
    goldItems: [
      { value: "Lives in Kabul" },
      { value: "Has a disabled mother" },
    ],
    candidateItems: [
      { id: "a", value: "Lives in Kabul" },
      { id: "b", value: "Resident of Kabul" },
      { id: "c", value: "Mother is disabled" },
    ],
    maxItems: 2,
    threshold: 0.45,
  });

  assert.deepEqual(selected.map((item) => item.id), ["a", "c"]);
});
