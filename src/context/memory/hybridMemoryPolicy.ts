import type { ConditionalMemoryOperationHint, ConditionalMemoryPolarity } from "./conditional/types.js";

export type HybridConditionalCandidate = {
  axis?: string;
  polarity?: ConditionalMemoryPolarity | string;
  operationHint?: ConditionalMemoryOperationHint | string;
};

const PREFERENCE_AXES = new Set([
  "response_style",
  "language_preference",
  "format_preference",
  "wording_preference",
  "interaction_preference",
]);

export function shouldPromoteToConditionalPreferenceState(
  candidate: HybridConditionalCandidate,
): boolean {
  const axis = normalize(candidate.axis);
  const polarity = normalize(candidate.polarity);
  const operation = normalize(candidate.operationHint);

  if (polarity === "prefer" || polarity === "disprefer" || polarity === "constraint") return true;
  if (PREFERENCE_AXES.has(axis)) return true;
  if ((operation === "replace" || operation === "negate" || operation === "exception") && PREFERENCE_AXES.has(axis)) {
    return true;
  }
  return false;
}

function normalize(value: unknown): string {
  return typeof value === "string" ? value.trim().toLowerCase() : "";
}
