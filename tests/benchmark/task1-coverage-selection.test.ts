import test from "node:test";
import assert from "node:assert/strict";
import { selectCoverageFirstItems } from "../../src/benchmark/task1CoverageSelection.js";

type TestItem = {
  id: string;
  label: string;
  memory_class: string;
  condition: string;
  dimension: string;
  value: string;
};

test("coverage-first selection keeps diverse user facts over redundant high-score facts", () => {
  const items: TestItem[] = [
    item({
      id: "style",
      label: "Preferences/Interaction_Preferences",
      memory_class: "preference",
      condition: "assistant_response_style",
      dimension: "style",
      value: "Prefers concise answers",
    }),
    item({
      id: "style-duplicate",
      label: "Preferences/Interaction_Preferences",
      memory_class: "preference",
      condition: "assistant_response_style",
      dimension: "style",
      value: "Prefers brief responses",
    }),
    item({
      id: "location",
      label: "Personal_Background/Location",
      memory_class: "primary_memory",
      condition: "personal_background",
      dimension: "identity",
      value: "Lives in Kabul",
    }),
    item({
      id: "family",
      label: "Personal_Background/Family",
      memory_class: "primary_memory",
      condition: "family_context",
      dimension: "relationship",
      value: "Has a disabled mother",
    }),
  ];
  const scores = new Map([
    ["style", 10],
    ["style-duplicate", 8.8],
    ["location", 8.6],
    ["family", 8.4],
  ]);

  const selected = selectCoverageFirstItems(items, {
    maxItems: 3,
    scoreItem: (entry) => scores.get(entry.id) ?? 0,
    minCoverageGain: 0.2,
  });

  assert.deepEqual(selected.map((entry) => entry.id), ["style", "location", "family"]);
});

test("coverage-first selection respects hard selection filters", () => {
  const items: TestItem[] = [
    item({
      id: "first-friend",
      label: "Social_Relationships/Friend",
      memory_class: "primary_memory",
      condition: "social_context",
      dimension: "relationship",
      value: "Valera is a friend",
    }),
    item({
      id: "second-friend",
      label: "Social_Relationships/Friend",
      memory_class: "primary_memory",
      condition: "social_context",
      dimension: "relationship",
      value: "Mira is a friend",
    }),
    item({
      id: "education",
      label: "Personal_Background/Education",
      memory_class: "primary_memory",
      condition: "education",
      dimension: "credential",
      value: "Has a bachelor's degree",
    }),
  ];

  const selected = selectCoverageFirstItems(items, {
    maxItems: 3,
    scoreItem: (entry) => (entry.id === "second-friend" ? 12 : 10),
    canSelect: (entry, selectedItems) =>
      entry.label !== "Social_Relationships/Friend" ||
      selectedItems.every((selectedItem) => selectedItem.label !== "Social_Relationships/Friend"),
  });

  assert.deepEqual(selected.map((entry) => entry.id), ["second-friend", "education"]);
});

test("coverage-first selection falls back to priority when coverage is equivalent", () => {
  const items: TestItem[] = [
    item({ id: "low", value: "Prefers concise answers" }),
    item({ id: "high", value: "Prefers concise answers" }),
    item({ id: "middle", value: "Prefers concise answers" }),
  ];
  const scores = new Map([
    ["high", 9],
    ["middle", 7],
    ["low", 3],
  ]);

  const selected = selectCoverageFirstItems(items, {
    maxItems: 2,
    scoreItem: (entry) => scores.get(entry.id) ?? 0,
  });

  assert.deepEqual(selected.map((entry) => entry.id), ["high", "middle"]);
});

function item(input: Partial<TestItem> & { id: string; value: string }): TestItem {
  return {
    label: "Preferences/Interaction_Preferences",
    memory_class: "preference",
    condition: "assistant_response_style",
    dimension: "style",
    ...input,
  };
}
