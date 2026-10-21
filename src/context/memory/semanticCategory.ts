export type MemorySemanticCategory =
  | "profile"
  | "relationship"
  | "possession"
  | "preference"
  | "boundary"
  | "goal"
  | "interest"
  | "opinion"
  | "habit"
  | "experience"
  | "health"
  | "project"
  | "task_context";

export type MemorySemanticCategoryInput = {
  dimension?: string;
  polarity?: string;
  sourceKind?: string;
};

const INTERACTION_PREFERENCE_DIMENSIONS = new Set([
  "response_style",
  "language_preference",
  "format_preference",
  "wording_preference",
  "interaction_preference",
]);

export function classifyMemorySemanticCategory(
  input: MemorySemanticCategoryInput,
): MemorySemanticCategory {
  const dimension = normalize(input.dimension);
  const polarity = normalize(input.polarity);
  const sourceKind = normalize(input.sourceKind);

  if (polarity === "constraint" || sourceKind === "user_constraint") return "boundary";
  if (polarity === "prefer" || polarity === "disprefer" || INTERACTION_PREFERENCE_DIMENSIONS.has(dimension)) {
    return "preference";
  }
  if (dimension === "identity") return "profile";
  if (dimension === "relationship") return "relationship";
  if (dimension === "possession") return "possession";
  if (dimension === "health_context") return "health";
  if (dimension === "personal_event") return "experience";
  if (dimension === "project_context") return "project";
  if (dimension === "habit") return "habit";
  if (dimension === "opinion" || polarity === "opinion") return "opinion";
  if (dimension === "curiosity" || dimension === "interest" || polarity === "interest") return "interest";
  if (dimension === "need" || polarity === "goal" || polarity === "need" || sourceKind === "user_goal") return "goal";
  return "task_context";
}

function normalize(value: string | undefined): string {
  return (value ?? "").trim().toLowerCase();
}
