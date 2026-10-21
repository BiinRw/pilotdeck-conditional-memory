import {
  conditionSignature,
  conditionSimilarity,
  inferConditionFromText,
  normalizeText,
} from "./conditionSignature.js";
import type {
  ConditionalMemoryRetrievalResult,
  ConditionalMemoryState,
  MemoryCondition,
} from "./types.js";

export type ConditionalMemoryRetrieverInput = {
  query: string;
  states: ConditionalMemoryState[];
  maxItems?: number;
};

export function retrieveConditionalMemories(input: ConditionalMemoryRetrieverInput): ConditionalMemoryRetrievalResult[] {
  const maxItems = input.maxItems ?? 8;
  const queryCondition = inferConditionFromText(input.query);
  const querySignature = conditionSignature(queryCondition);
  const normalizedQuery = normalizeText(input.query);

  return input.states
    .filter((state) => shouldRetrieveState(state, queryCondition))
    .map((state) => scoreState(state, queryCondition, querySignature, normalizedQuery))
    .filter((item) => item.score > 0)
    .sort((a, b) => b.score - a.score || b.state.strength - a.state.strength)
    .slice(0, maxItems);
}

export function renderConditionalMemoryContext(results: ConditionalMemoryRetrievalResult[]): string {
  if (results.length === 0) return "";
  const lines = results.map(({ state, score, reasons }) => {
    const condition = renderCondition(state.condition);
    const status = [
      `axis=${state.axis}`,
      `scope=${state.scope}`,
      `strength=${state.strength.toFixed(2)}`,
      `score=${score.toFixed(2)}`,
      reasons.length > 0 ? `match=${reasons.join("+")}` : "",
    ].filter(Boolean).join("; ");
    return `- If ${condition}, remember: ${state.value} (${status})`;
  });
  return [
    "Conditional User Memory (p | c):",
    ...lines,
  ].join("\n");
}

export function renderCondition(condition: MemoryCondition): string {
  const entries: string[] = [];
  if (condition.domain) entries.push(`domain=${condition.domain}`);
  if (condition.task) entries.push(`task=${condition.task}`);
  if (condition.object) entries.push(`object=${condition.object}`);
  if (condition.audience) entries.push(`audience=${condition.audience}`);
  if (condition.language) entries.push(`language=${condition.language}`);
  if (condition.channel) entries.push(`channel=${condition.channel}`);
  for (const [key, value] of Object.entries(condition.custom ?? {})) {
    entries.push(`${key}=${value}`);
  }
  return entries.length > 0 ? entries.join(", ") : "the current context is similar";
}

function scoreState(
  state: ConditionalMemoryState,
  queryCondition: MemoryCondition,
  querySignature: string,
  normalizedQuery: string,
): ConditionalMemoryRetrievalResult {
  const reasons: string[] = [];
  const conditionScore = Math.max(
    conditionSimilarity(queryCondition, state.condition),
    conditionSimilarity(querySignature, state.conditionSignature),
  );
  if (conditionScore >= 0.15) reasons.push("condition");

  const axisScore = tokenOverlap(normalizedQuery, state.axis);
  if (axisScore >= 0.1) reasons.push("axis");

  const valueScore = tokenOverlap(normalizedQuery, state.value);
  if (valueScore >= 0.1) reasons.push("value");

  const statusBoost = state.status === "active"
    ? 0.22
    : state.status === "session_exception"
      ? 0.1
      : state.status === "pending"
        ? -0.12
        : -0.5;
  const generalFallback = state.conditionSignature === "general" && normalizedQuery.length > 0 ? 0.08 : 0;
  const score = Math.max(0, conditionScore * 0.52 + axisScore * 0.16 + valueScore * 0.12 + state.strength * 0.2 + statusBoost + generalFallback);
  return {
    state,
    score: Number(score.toFixed(6)),
    reasons,
  };
}

function shouldRetrieveState(state: ConditionalMemoryState, queryCondition: MemoryCondition): boolean {
  if (state.status === "session_exception") {
    const requiredScope = state.condition.custom?.temporal_scope;
    if (requiredScope && queryCondition.custom?.temporal_scope !== requiredScope) return false;
  }
  return state.status === "active" || state.status === "session_exception" || state.status === "pending";
}

function tokenOverlap(query: string, value: string): number {
  const queryTokens = tokens(query);
  const valueTokens = tokens(normalizeText(value));
  if (queryTokens.size === 0 || valueTokens.size === 0) return 0;
  let overlap = 0;
  for (const token of valueTokens) {
    if (queryTokens.has(token)) overlap += 1;
  }
  return overlap / valueTokens.size;
}

function tokens(value: string): Set<string> {
  return new Set(
    value
      .split(/\s+|_+/u)
      .map((token) => token.trim())
      .filter((token) => token.length > 1 && !STOPWORDS.has(token)),
  );
}

const STOPWORDS = new Set([
  "the",
  "and",
  "for",
  "with",
  "user",
  "this",
  "that",
  "current",
  "context",
  "memory",
]);
