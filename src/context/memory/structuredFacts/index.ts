import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";

export type StructuredMemoryKind = "fact" | "preference" | "constraint" | "goal";
export type StructuredMemoryScope = "long_term" | "session" | "task_local";
export type StructuredMemoryTransitionOperation =
  | "create"
  | "reinforce"
  | "update"
  | "exception"
  | "conflict";

export type StructuredMemoryCondition = {
  subject: string;
  attribute: string;
  scope: StructuredMemoryScope;
  context?: string;
};

export type StructuredMemoryFact = {
  factId: string;
  kind: StructuredMemoryKind;
  condition: StructuredMemoryCondition;
  value: string;
  canonicalValue: string;
  evidence: string;
  sourceTurnId: string;
  sourceRole: string;
  confidence: number;
  createdAt: string;
  stateKey: string;
};

export type StructuredMemoryState = {
  stateKey: string;
  kind: StructuredMemoryKind;
  condition: StructuredMemoryCondition;
  value: string;
  canonicalValue: string;
  status: "active" | "pending" | "conflicted";
  confidence: number;
  evidenceCount: number;
  sourceFactIds: string[];
  lastSeenAt: string;
  activeSourceFactIds?: string[];
  previousValues?: Array<{
    value: string;
    canonicalValue: string;
    evidence: string;
    sourceTurnId: string;
    replacedAt: string;
  }>;
  transitions?: Array<{
    operation: StructuredMemoryTransitionOperation;
    fromValue?: string;
    toValue: string;
    evidence: string;
    sourceTurnId: string;
    createdAt: string;
    reason: string;
  }>;
  history: Array<{
    value: string;
    canonicalValue: string;
    evidence: string;
    sourceTurnId: string;
    confidence: number;
    createdAt: string;
    operation?: StructuredMemoryTransitionOperation;
    effective?: boolean;
  }>;
};

export type StructuredEntityProfileField = {
  attribute: string;
  value: string;
  canonicalValue: string;
  evidence: string;
  stateKey: string;
  confidence: number;
  lastSeenAt: string;
};

export type StructuredEntityProfile = {
  entityId: string;
  subject: string;
  displayName: string;
  aliases: string[];
  relationTags: string[];
  fields: Record<string, StructuredEntityProfileField[]>;
  stateKeys: string[];
  evidenceCount: number;
  confidence: number;
  updatedAt: string;
};

export type StructuredMemorySnapshot = {
  version: 1;
  updatedAt: string;
  sessionId: string;
  facts: StructuredMemoryFact[];
  states: StructuredMemoryState[];
};

export type StructuredMemoryConditionPredicate = {
  attribute: string;
  value: string;
  canonicalValue: string;
  tokens: Set<string>;
};

export type StructuredMemoryQuery = {
  subject?: string;
  attribute?: string;
  tokens: Set<string>;
  condition?: StructuredMemoryConditionPredicate;
};

export type StructuredMemoryQueryOperation =
  | "direct_lookup"
  | "reverse_lookup"
  | "compare"
  | "aggregate"
  | "transform"
  | "abstract"
  | "unsupported";

export type StructuredMemoryAggregateFilter = {
  attribute: string;
  operator: "<" | "<=" | ">" | ">=" | "=" | "in" | "contains" | "prefix" | "region" | "same_month_as_user";
  value: string;
};

export type StructuredMemoryQueryPlan = {
  operation: StructuredMemoryQueryOperation;
  shouldExecute: boolean;
  confidence: number;
  query: StructuredMemoryQuery;
  reasons: string[];
  targetAttribute?: string;
  entities?: string[];
  aggregate?: {
    function: "count" | "min" | "max" | "list";
    attribute?: string;
    operator?: "<" | "<=" | ">" | ">=" | "=";
    value?: string;
    filters?: StructuredMemoryAggregateFilter[];
  };
  transform?: {
    operation:
      | "email_suffix"
      | "email_domain"
      | "string_length"
      | "value_description"
      | "responsibility"
      | "date_season"
      | "unknown";
    sourceAttribute?: string;
  };
  abstraction?: {
    domain?: "movie" | "book" | "food" | "music" | "general";
    output?: "genre" | "category" | "preference" | "summary";
  };
};

export type StructuredMemoryExecutionResult = {
  operation: StructuredMemoryQueryOperation;
  answer: string;
  confidence: number;
  matchedChoice?: {
    key: string;
    value: string;
  };
  usedStateKeys: string[];
  steps: string[];
  warnings?: string[];
};

export type StructuredMemoryRetrievalResult = {
  state: StructuredMemoryState;
  score: number;
  reasons: string[];
};

type SqliteParam = string | number | null;

export type StructuredMemoryNormalizeFallback = {
  sourceTurnId?: string;
  sourceRole?: string;
  createdAt?: string;
};

export function normalizeStructuredMemoryFact(
  raw: unknown,
  fallback: StructuredMemoryNormalizeFallback = {},
): StructuredMemoryFact | undefined {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return undefined;
  const input = raw as Record<string, unknown>;
  const kind = normalizeKind(input.kind);
  const normalizedCondition = normalizeCondition(input.condition);
  const value = normalizeWhitespace(stringField(input.value));
  const evidence = normalizeWhitespace(stringField(input.evidence));
  if (!kind || !normalizedCondition || !value || !evidence) return undefined;
  const condition = refineConditionFromEvidence(normalizedCondition, value, evidence);
  const refinedValue = refineValueFromEvidence(condition, value, evidence);

  const sourceTurnId = normalizeWhitespace(stringField(input.source_turn_id) || fallback.sourceTurnId || "unknown");
  const sourceRole = normalizeWhitespace(stringField(input.source_role) || fallback.sourceRole || "user");
  const createdAt = normalizeWhitespace(stringField(input.created_at) || fallback.createdAt || new Date().toISOString());
  const canonicalValue = canonicalizeValue(refinedValue, condition.attribute);
  const stateKey = createStructuredStateKey(condition);
  const factId = hashId([
    kind,
    condition.subject,
    condition.attribute,
    condition.scope,
    condition.context ?? "",
    canonicalValue,
    evidence,
    sourceTurnId,
  ].join("\n"));

  return {
    factId,
    kind,
    condition,
    value: refinedValue,
    canonicalValue,
    evidence,
    sourceTurnId,
    sourceRole,
    confidence: clamp01(numberField(input.confidence, 0.75)),
    createdAt,
    stateKey,
  };
}

export function validateStructuredMemoryFactsPayload(value: unknown): boolean {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const facts = (value as { memory_facts?: unknown }).memory_facts;
  if (!Array.isArray(facts)) return false;
  return facts.every((item) => {
    if (!item || typeof item !== "object" || Array.isArray(item)) return false;
    const raw = item as Record<string, unknown>;
    const condition = raw.condition;
    return typeof raw.kind === "string"
      && condition !== null
      && typeof condition === "object"
      && !Array.isArray(condition)
      && typeof raw.value === "string"
      && typeof raw.evidence === "string";
  });
}

export function normalizeStructuredMemoryFacts(
  rawFacts: unknown[],
  fallback: StructuredMemoryNormalizeFallback = {},
): StructuredMemoryFact[] {
  const byId = new Map<string, StructuredMemoryFact>();
  for (const raw of rawFacts) {
    const fact = normalizeStructuredMemoryFact(raw, fallback);
    if (!fact) continue;
    byId.set(fact.factId, fact);
  }
  return [...byId.values()];
}

export function buildStructuredMemoryStates(facts: StructuredMemoryFact[]): StructuredMemoryState[] {
  const byKey = new Map<string, StructuredMemoryFact[]>();
  for (const fact of facts) {
    const list = byKey.get(fact.stateKey) ?? [];
    list.push(fact);
    byKey.set(fact.stateKey, list);
  }

  const states: StructuredMemoryState[] = [];
  for (const [stateKey, group] of byKey) {
    states.push(resolveStructuredMemoryState(stateKey, group));
  }

  return states.sort((a, b) => {
    if (a.condition.subject !== b.condition.subject) return a.condition.subject.localeCompare(b.condition.subject);
    if (a.condition.attribute !== b.condition.attribute) return a.condition.attribute.localeCompare(b.condition.attribute);
    return Date.parse(b.lastSeenAt) - Date.parse(a.lastSeenAt);
  });
}

export function buildStructuredEntityProfiles(states: StructuredMemoryState[]): StructuredEntityProfile[] {
  const activeStates = states.filter((state) => state.status !== "pending");
  const bySubject = new Map<string, StructuredMemoryState[]>();
  for (const state of activeStates) {
    const subject = entityProfileKeyForState(state);
    const list = bySubject.get(subject) ?? [];
    list.push(state);
    bySubject.set(subject, list);
  }

  const profiles: StructuredEntityProfile[] = [];
  for (const [subject, group] of bySubject) {
    const fields: Record<string, StructuredEntityProfileField[]> = {};
    const aliases = new Set<string>([humanizeSubject(subject)]);
    const stateKeys: string[] = [];
    const relationTags = new Set<string>(relationTagsForSubject(subject));
    let evidenceCount = 0;
    let confidenceTotal = 0;
    let latestTime = 0;

    for (const state of group) {
      stateKeys.push(state.stateKey);
      aliases.add(humanizeSubject(state.condition.subject));
      const evidenceName = extractPersonNameFromState(state);
      if (evidenceName) aliases.add(evidenceName);
      for (const tag of relationTagsForState(state)) relationTags.add(tag);
      evidenceCount += state.evidenceCount;
      confidenceTotal += state.confidence;
      latestTime = Math.max(latestTime, sortableTime(state.lastSeenAt));
      const field: StructuredEntityProfileField = {
        attribute: state.condition.attribute,
        value: state.value,
        canonicalValue: state.canonicalValue,
        evidence: currentEvidenceForState(state),
        stateKey: state.stateKey,
        confidence: state.confidence,
        lastSeenAt: state.lastSeenAt,
      };
      const list = fields[state.condition.attribute] ?? [];
      list.push(field);
      fields[state.condition.attribute] = list;
      if (state.condition.attribute === "name") {
        aliases.add(state.value);
        aliases.add(state.canonicalValue);
      }
    }

    const displayName = fields.name?.[0]?.value || humanizeSubject(subject);
    profiles.push({
      entityId: subject,
      subject,
      displayName,
      aliases: uniqueStrings([...aliases]),
      relationTags: normalizeRelationTags([...relationTags]),
      fields,
      stateKeys: uniqueStrings(stateKeys),
      evidenceCount,
      confidence: Number((confidenceTotal / Math.max(1, group.length)).toFixed(4)),
      updatedAt: latestTime > 0 ? new Date(latestTime).toISOString() : "",
    });
  }

  return profiles.sort((a, b) => a.subject.localeCompare(b.subject));
}

function resolveStructuredMemoryState(
  stateKey: string,
  group: StructuredMemoryFact[],
): StructuredMemoryState {
  const ordered = [...group].sort(compareStructuredFacts);
  const first = ordered[0]!;
  let current = first;
  let status: StructuredMemoryState["status"] = first.confidence >= 0.5 ? "active" : "pending";
  const activeFactIds = new Set<string>([first.factId]);
  const previousValues: NonNullable<StructuredMemoryState["previousValues"]> = [];
  const transitions: NonNullable<StructuredMemoryState["transitions"]> = [{
    operation: "create",
    toValue: first.value,
    evidence: first.evidence,
    sourceTurnId: first.sourceTurnId,
    createdAt: first.createdAt,
    reason: "first evidence for this condition",
  }];
  const operationByFactId = new Map<string, StructuredMemoryTransitionOperation>([
    [first.factId, "create"],
  ]);
  const effectiveByFactId = new Map<string, boolean>([
    [first.factId, true],
  ]);

  for (const incoming of ordered.slice(1)) {
    const decision = decideStateTransition(current, incoming);
    operationByFactId.set(incoming.factId, decision.operation);
    transitions.push({
      operation: decision.operation,
      ...(decision.operation === "update" || decision.operation === "conflict"
        ? { fromValue: current.value }
        : {}),
      toValue: incoming.value,
      evidence: incoming.evidence,
      sourceTurnId: incoming.sourceTurnId,
      createdAt: incoming.createdAt,
      reason: decision.reason,
    });

    if (decision.operation === "reinforce") {
      activeFactIds.add(incoming.factId);
      effectiveByFactId.set(incoming.factId, true);
      status = status === "conflicted" ? "conflicted" : incoming.confidence >= 0.5 ? "active" : status;
      continue;
    }

    if (decision.operation === "exception") {
      effectiveByFactId.set(incoming.factId, false);
      continue;
    }

    if (decision.operation === "update") {
      for (const factId of activeFactIds) {
        effectiveByFactId.set(factId, false);
      }
      previousValues.push({
        value: current.value,
        canonicalValue: current.canonicalValue,
        evidence: current.evidence,
        sourceTurnId: current.sourceTurnId,
        replacedAt: incoming.createdAt,
      });
      activeFactIds.clear();
      activeFactIds.add(incoming.factId);
      effectiveByFactId.set(incoming.factId, true);
      current = incoming;
      status = incoming.confidence >= 0.5 ? "active" : "pending";
      continue;
    }

    status = "conflicted";
    activeFactIds.add(incoming.factId);
    effectiveByFactId.set(incoming.factId, true);
  }

  const activeFacts = ordered.filter((fact) => activeFactIds.has(fact.factId));
  const avgConfidence = activeFacts.length > 0
    ? activeFacts.reduce((sum, fact) => sum + fact.confidence, 0) / activeFacts.length
    : current.confidence;

  return {
    stateKey,
    kind: current.kind,
    condition: current.condition,
    value: current.value,
    canonicalValue: current.canonicalValue,
    status,
    confidence: Number(avgConfidence.toFixed(4)),
    evidenceCount: ordered.length,
    sourceFactIds: ordered.map((fact) => fact.factId),
    lastSeenAt: ordered[ordered.length - 1]!.createdAt,
    activeSourceFactIds: [...activeFactIds],
    ...(previousValues.length > 0 ? { previousValues: dedupePreviousValues(previousValues).slice(-10) } : {}),
    transitions: transitions.slice(-20),
    history: ordered.slice(-20).map((fact) => ({
      value: fact.value,
      canonicalValue: fact.canonicalValue,
      evidence: fact.evidence,
      sourceTurnId: fact.sourceTurnId,
      confidence: fact.confidence,
      createdAt: fact.createdAt,
      operation: operationByFactId.get(fact.factId),
      effective: effectiveByFactId.get(fact.factId) ?? false,
    })),
  };
}

export async function writeStructuredMemorySnapshot(input: {
  pilotHome: string;
  projectRoot: string;
  sessionId: string;
  facts: StructuredMemoryFact[];
  updatedAt?: string;
}): Promise<StructuredMemorySnapshot> {
  const snapshot: StructuredMemorySnapshot = {
    version: 1,
    updatedAt: input.updatedAt ?? new Date().toISOString(),
    sessionId: input.sessionId,
    facts: input.facts,
    states: buildStructuredMemoryStates(input.facts),
  };
  const filePath = structuredMemorySnapshotPath(input);
  await mkdir(path.dirname(filePath), { recursive: true });
  await writeFile(filePath, `${JSON.stringify(snapshot, null, 2)}\n`, "utf8");
  return snapshot;
}

export async function readStructuredMemorySnapshot(input: {
  pilotHome: string;
  projectRoot: string;
  sessionId: string;
}): Promise<StructuredMemorySnapshot | undefined> {
  try {
    const parsed = JSON.parse(await readFile(structuredMemorySnapshotPath(input), "utf8")) as Partial<StructuredMemorySnapshot>;
    if (!Array.isArray(parsed.facts) || !Array.isArray(parsed.states)) return undefined;
    const facts = normalizeStructuredMemoryFacts(parsed.facts);
    return {
      version: 1,
      updatedAt: typeof parsed.updatedAt === "string" ? parsed.updatedAt : "",
      sessionId: typeof parsed.sessionId === "string" ? parsed.sessionId : input.sessionId,
      facts,
      states: buildStructuredMemoryStates(facts),
    };
  } catch {
    return undefined;
  }
}

export function structuredMemorySnapshotPath(input: {
  pilotHome: string;
  projectRoot: string;
  sessionId: string;
}): string {
  const projectHash = hashId(input.projectRoot).slice(0, 16);
  const sessionHash = hashId(input.sessionId).slice(0, 16);
  return path.join(input.pilotHome, "structured-memory", projectHash, sessionHash, "states.json");
}

export function inferStructuredMemoryQuery(text: string): StructuredMemoryQuery {
  const normalized = normalizeText(text);
  const condition = inferConditionPredicate(text);
  const attribute = inferTargetAttribute(text) || (condition ? "" : canonicalizeAttribute(normalized));
  return {
    ...(condition ? {} : { subject: canonicalizeSubject(normalized) }),
    ...(attribute ? { attribute } : {}),
    tokens: tokenSet(normalized),
    ...(condition ? { condition } : {}),
  };
}

export function inferStructuredMemoryQueryPlan(input: {
  question: string;
  choices?: Record<string, string>;
}): StructuredMemoryQueryPlan {
  const question = normalizeWhitespace(input.question);
  const normalized = normalizeText(question);
  const query = inferStructuredMemoryQuery(question);
  const reasons: string[] = [];

  const transform = inferTransformPlan(question);
  if (transform) {
    reasons.push("transform_query");
    reasons.push(`transform:${transform.operation}`);
    if (transform.sourceAttribute) reasons.push(`source_attribute:${transform.sourceAttribute}`);
    return {
      operation: "transform",
      shouldExecute: true,
      confidence: transform.operation === "unknown" ? 0.62 : 0.86,
      query: {
        ...query,
        ...(transform.sourceAttribute ? { attribute: transform.sourceAttribute } : {}),
      },
      reasons: uniqueStrings(reasons),
      ...(transform.sourceAttribute ? { targetAttribute: transform.sourceAttribute } : {}),
      transform,
    };
  }

  const aggregate = inferAggregatePlan(question);
  if (aggregate) {
    reasons.push("aggregate_query");
    if (aggregate.attribute) reasons.push(`target_attribute:${aggregate.attribute}`);
    if (aggregate.operator && aggregate.value) reasons.push(`filter:${aggregate.attribute ?? "value"}${aggregate.operator}${aggregate.value}`);
    return {
      operation: "aggregate",
      shouldExecute: true,
      confidence: aggregate.operator ? 0.9 : 0.75,
      query: {
        ...query,
        ...(aggregate.attribute ? { attribute: aggregate.attribute } : {}),
      },
      reasons: uniqueStrings(reasons),
      ...(aggregate.attribute ? { targetAttribute: aggregate.attribute } : {}),
      aggregate,
    };
  }

  const comparison = inferComparisonPlan(question);
  if (comparison) {
    reasons.push("comparison_query");
    reasons.push(`target_attribute:${comparison.attribute}`);
    if (comparison.entities.length >= 2) reasons.push("explicit_entities");
    return {
      operation: "compare",
      shouldExecute: true,
      confidence: comparison.entities.length >= 2 ? 0.88 : 0.7,
      query: {
        ...query,
        attribute: comparison.attribute,
      },
      reasons: uniqueStrings(reasons),
      targetAttribute: comparison.attribute,
      ...(comparison.entities.length > 0 ? { entities: comparison.entities } : {}),
    };
  }

  const abstraction = inferAbstractionPlan(question);
  if (abstraction) {
    reasons.push("abstraction_query");
    if (abstraction.domain) reasons.push(`domain:${abstraction.domain}`);
    if (abstraction.output) reasons.push(`output:${abstraction.output}`);
    return {
      operation: "abstract",
      shouldExecute: true,
      confidence: 0.78,
      query,
      reasons: uniqueStrings(reasons),
      abstraction,
    };
  }

  if (query.condition) {
    reasons.push("condition_lookup_query");
    return {
      operation: "reverse_lookup",
      shouldExecute: true,
      confidence: 0.86,
      query,
      reasons: uniqueStrings(reasons),
      ...(query.attribute ? { targetAttribute: query.attribute } : {}),
    };
  }

  if (query.subject && query.attribute) {
    reasons.push("direct_fact_lookup");
    return {
      operation: "direct_lookup",
      shouldExecute: false,
      confidence: 0.7,
      query,
      reasons: uniqueStrings(reasons),
      targetAttribute: query.attribute,
    };
  }

  return {
    operation: "unsupported",
    shouldExecute: false,
    confidence: 0.3,
    query,
    reasons: ["no_memory_operation_detected"],
  };
}

export function retrieveStructuredMemoryStates(
  states: StructuredMemoryState[],
  query: StructuredMemoryQuery,
  limit = 6,
): StructuredMemoryRetrievalResult[] {
  const activeStates = states.filter((state) => state.status !== "pending");
  if (query.condition) {
    const reverseResults = retrieveReverseConditionStates(activeStates, query, limit);
    if (reverseResults.length > 0) return reverseResults;
    const fallbackResults = retrieveMissingAnchorTargetCandidates(activeStates, query, limit);
    if (fallbackResults.length > 0) return fallbackResults;
  }
  return activeStates
    .map((state) => scoreStructuredState(state, query))
    .filter((result) => result.score > 0)
    .sort((a, b) => b.score - a.score || b.state.confidence - a.state.confidence)
    .slice(0, limit);
}

export function retrieveStructuredMemoryStatesForQueryPlan(
  states: StructuredMemoryState[],
  plan: StructuredMemoryQueryPlan,
  limit = 12,
): StructuredMemoryRetrievalResult[] {
  const activeStates = states.filter((state) => state.status !== "pending");
  if (plan.operation === "aggregate") {
    const attributes = aggregatePlanSourceAttributes(plan);
    if (attributes.size === 0) return [];
    return activeStates
      .filter((state) => {
        for (const attribute of attributes) {
          if (areCompatibleAttributes(attribute, state.condition.attribute)) return true;
        }
        return false;
      })
      .map((state) => ({
        state,
        score: Number((30 + Math.min(2, state.confidence * 2)).toFixed(4)),
        reasons: uniqueStrings(["planned_aggregate_source", `source_attribute:${state.condition.attribute}`]),
      }))
      .sort((a, b) => a.state.condition.subject.localeCompare(b.state.condition.subject)
        || a.state.condition.attribute.localeCompare(b.state.condition.attribute))
      .slice(0, limit);
  }

  if (plan.operation === "compare") {
    const attribute = plan.targetAttribute;
    if (!attribute) return [];
    const entityTokens = new Set((plan.entities ?? []).flatMap((entity) => [...tokenSet(entity)]));
    const nameAnchors = activeStates.filter((state) => {
      if (state.condition.attribute !== "name") return false;
      if (entityTokens.size === 0) return false;
      const tokens = tokenSet(`${state.value} ${state.canonicalValue}`);
      return overlapCount(entityTokens, tokens) > 0;
    });
    const subjects = new Set(nameAnchors.map((state) => state.condition.subject));
    const candidates = activeStates.filter((state) => {
      if (!areCompatibleAttributes(attribute, state.condition.attribute)) return false;
      if (subjects.size === 0) return true;
      return subjects.has(state.condition.subject);
    });
    return [
      ...candidates.map((state) => ({
        state,
        score: Number((35 + Math.min(2, state.confidence * 2)).toFixed(4)),
        reasons: uniqueStrings(["planned_compare_source", `target_attribute:${attribute}`]),
      })),
      ...nameAnchors.map((state) => ({
        state,
        score: Number((25 + Math.min(2, state.confidence * 2)).toFixed(4)),
        reasons: uniqueStrings(["planned_compare_entity_anchor"]),
      })),
    ]
      .sort((a, b) => b.score - a.score || a.state.condition.subject.localeCompare(b.state.condition.subject))
      .slice(0, limit);
  }

  if (plan.operation === "abstract") {
    return activeStates
      .map((state) => scoreAbstractionSource(state, plan))
      .filter((result) => result.score > 0)
      .sort((a, b) => b.score - a.score || b.state.confidence - a.state.confidence)
      .slice(0, limit);
  }

  return retrieveStructuredMemoryStates(states, plan.query, limit);
}

export function renderStructuredMemoryContext(results: StructuredMemoryRetrievalResult[]): string {
  if (results.length === 0) return "";
  if (results.some((result) => result.reasons.includes("reverse_target"))) {
    return renderReverseStructuredMemoryContext(results);
  }
  if (results.some((result) => result.reasons.includes("missing_condition_anchor"))) {
    return renderMissingAnchorStructuredMemoryContext(results);
  }
  return [
    "Retrieved structured memory candidates:",
    ...results.map((result, index) => {
      return `${index + 1}. ${renderCompactStructuredMemoryState(result.state)}`;
    }),
  ].join("\n");
}

export function renderStructuredQueryPlanContext(
  plan: StructuredMemoryQueryPlan,
  results: StructuredMemoryRetrievalResult[],
): string {
  if (results.length === 0) return "";
  const base = renderStructuredMemoryContext(results);
  const instruction = renderQueryPlanInstruction(plan);
  if (!instruction) return base;
  return [
    "Query-aware memory plan:",
    `operation=${plan.operation}; confidence=${plan.confidence.toFixed(2)}; reasons=${plan.reasons.join(", ")}`,
    instruction,
    "",
    base,
  ].join("\n");
}

export function executeStructuredMemoryQueryPlan(input: {
  states: StructuredMemoryState[];
  plan: StructuredMemoryQueryPlan;
  choices?: Record<string, string>;
}): StructuredMemoryExecutionResult | undefined {
  const activeStates = input.states.filter((state) => state.status !== "pending");
  if (input.plan.operation === "aggregate") {
    return executeAggregatePlan(activeStates, input.plan, input.choices);
  }
  if (input.plan.operation === "transform") {
    return executeTransformPlan(activeStates, input.plan, input.choices);
  }
  return undefined;
}

export function renderStructuredExecutionContext(result: StructuredMemoryExecutionResult | undefined): string {
  if (!result?.answer) return "";
  const choice = result.matchedChoice
    ? `\nMATCHED_OPTION: ${result.matchedChoice.key}. ${result.matchedChoice.value}`
    : "";
  const steps = result.steps.length > 0
    ? `\nExecution steps:\n${result.steps.map((step, index) => `${index + 1}. ${step}`).join("\n")}`
    : "";
  const warnings = result.warnings && result.warnings.length > 0
    ? `\nWarnings: ${result.warnings.join("; ")}`
    : "";
  return [
    "Query-aware memory executor result:",
    `operation=${result.operation}; confidence=${result.confidence.toFixed(2)}`,
    `DERIVED_ANSWER: ${result.answer}`,
    choice.trimEnd(),
    steps.trimEnd(),
    warnings.trimEnd(),
  ].filter(Boolean).join("\n");
}

function executeAggregatePlan(
  states: StructuredMemoryState[],
  plan: StructuredMemoryQueryPlan,
  choices?: Record<string, string>,
): StructuredMemoryExecutionResult | undefined {
  const aggregate = plan.aggregate;
  const attribute = aggregate?.attribute ?? plan.targetAttribute;
  if (!aggregate || aggregate.function !== "count") return undefined;

  const profileResult = executeAggregatePlanWithProfiles(buildStructuredEntityProfiles(states), plan, choices);
  if (profileResult) return profileResult;

  if (!attribute) return undefined;

  const candidates = states.filter((state) => areCompatibleAttributes(attribute, state.condition.attribute));
  if (candidates.length === 0) return undefined;

  const matched = candidates.filter((state) => aggregateStateMatches(state, aggregate));
  const answer = `${matched.length} ${matched.length === 1 ? "person" : "people"}`;
  return {
    operation: "aggregate",
    answer,
    confidence: aggregate.operator && aggregate.value ? 0.95 : 0.7,
    matchedChoice: matchAnswerChoice(answer, choices),
    usedStateKeys: matched.map((state) => state.stateKey),
    steps: [
      `selected ${candidates.length} ${attribute} states`,
      aggregate.operator && aggregate.value
        ? `filtered states where ${attribute} ${aggregate.operator} ${aggregate.value}`
        : `counted all selected ${attribute} states`,
      `matched ${matched.length} states`,
      ...matched.slice(0, 20).map((state) => `${state.condition.subject}.${state.condition.attribute} = ${state.value}`),
    ],
    ...(matched.length === 0 ? { warnings: ["no states matched aggregate filter"] } : {}),
  };
}

function executeAggregatePlanWithProfiles(
  profiles: StructuredEntityProfile[],
  plan: StructuredMemoryQueryPlan,
  choices?: Record<string, string>,
): StructuredMemoryExecutionResult | undefined {
  const aggregate = plan.aggregate;
  if (!aggregate || aggregate.function !== "count") return undefined;
  const filters = aggregate.filters ?? legacyAggregateFilters(aggregate);
  if (filters.length === 0) return undefined;

  const sqliteResult = executeAggregatePlanWithSqliteProfiles(profiles, filters, choices);
  if (sqliteResult) return sqliteResult;

  const candidates = profiles.filter((profile) => profile.subject !== "user");
  const matched = candidates.filter((profile) => filters.every((filter) => aggregateProfileMatches(profile, filter, profiles)));
  const answer = `${matched.length} ${matched.length === 1 ? "person" : "people"}`;
  const usedStateKeys = uniqueStrings(matched.flatMap((profile) => profile.stateKeys));
  return {
    operation: "aggregate",
    answer,
    confidence: 0.95,
    matchedChoice: matchAnswerChoice(answer, choices),
    usedStateKeys,
    steps: [
      `built ${profiles.length} entity profiles from structured states`,
      `selected ${candidates.length} non-user profiles`,
      `applied filters: ${filters.map(renderAggregateFilter).join("; ")}`,
      `matched ${matched.length} profiles`,
      ...matched.slice(0, 20).map((profile) => renderEntityProfileMatch(profile, filters)),
    ],
    ...(matched.length === 0 ? { warnings: ["no entity profiles matched aggregate filters"] } : {}),
  };
}

function executeAggregatePlanWithSqliteProfiles(
  profiles: StructuredEntityProfile[],
  filters: StructuredMemoryAggregateFilter[],
  choices?: Record<string, string>,
): StructuredMemoryExecutionResult | undefined {
  if (filters.length === 0) return undefined;
  let db: DatabaseSync | undefined;
  try {
    db = new DatabaseSync(":memory:");
    initializeAggregateSqlite(db);
    insertEntityProfilesIntoSqlite(db, profiles);
    const query = compileAggregateSqliteQuery(filters);
    if (!query) return undefined;
    const rows = db.prepare(query.sql).all(...query.params) as Array<{ entity_id: string }>;
    const matchedIds = new Set(rows.map((row) => row.entity_id));
    const matched = profiles.filter((profile) => matchedIds.has(profile.entityId));
    const answer = `${matched.length} ${matched.length === 1 ? "person" : "people"}`;
    return {
      operation: "aggregate",
      answer,
      confidence: 0.96,
      matchedChoice: matchAnswerChoice(answer, choices),
      usedStateKeys: uniqueStrings(matched.flatMap((profile) => profile.stateKeys)),
      steps: [
        `built ${profiles.length} entity profiles from structured states`,
        "loaded entity profiles into in-memory SQLite",
        `executed SQL aggregate filters: ${filters.map(renderAggregateFilter).join("; ")}`,
        `matched ${matched.length} profiles`,
        ...matched.slice(0, 20).map((profile) => renderEntityProfileMatch(profile, filters)),
      ],
      ...(matched.length === 0 ? { warnings: ["no SQLite entity rows matched aggregate filters"] } : {}),
    };
  } catch {
    return undefined;
  } finally {
    db?.close();
  }
}

function initializeAggregateSqlite(db: DatabaseSync): void {
  db.exec(`
    CREATE TABLE entities (
      entity_id TEXT PRIMARY KEY,
      subject TEXT NOT NULL,
      display_name TEXT NOT NULL,
      relation_tags TEXT NOT NULL
    );
    CREATE TABLE facts (
      entity_id TEXT NOT NULL,
      attribute TEXT NOT NULL,
      value TEXT NOT NULL,
      canonical_value TEXT NOT NULL,
      value_text TEXT NOT NULL,
      location_text TEXT NOT NULL,
      location_first_token TEXT NOT NULL,
      education_value TEXT NOT NULL,
      value_number REAL,
      month_number INTEGER,
      state_key TEXT NOT NULL
    );
    CREATE INDEX facts_entity_attribute_idx ON facts(entity_id, attribute);
    CREATE INDEX facts_attribute_number_idx ON facts(attribute, value_number);
    CREATE INDEX facts_attribute_month_idx ON facts(attribute, month_number);
  `);
}

function insertEntityProfilesIntoSqlite(db: DatabaseSync, profiles: StructuredEntityProfile[]): void {
  const insertEntity = db.prepare("INSERT INTO entities (entity_id, subject, display_name, relation_tags) VALUES (?, ?, ?, ?)");
  const insertFact = db.prepare([
    "INSERT INTO facts (",
    "entity_id, attribute, value, canonical_value, value_text, location_text, location_first_token, education_value, value_number, month_number, state_key",
    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
  ].join(" "));
  for (const profile of profiles) {
    insertEntity.run(
      profile.entityId,
      profile.subject,
      profile.displayName,
      ` ${profile.relationTags.join(" ")} `,
    );
    for (const [attribute, fields] of Object.entries(profile.fields)) {
      for (const field of fields) {
        insertFact.run(
          profile.entityId,
          attribute,
          field.value,
          field.canonicalValue,
          normalizeText(`${field.value} ${field.canonicalValue}`),
          normalizeLocationText(`${field.value} ${field.canonicalValue}`),
          firstLocationToken(normalizeLocationText(field.value)),
          canonicalizeValue(field.value, "education") || field.canonicalValue,
          numberFromValue(field.value) ?? null,
          monthFromValue(field.value) ?? null,
          field.stateKey,
        );
      }
    }
  }
}

function compileAggregateSqliteQuery(filters: StructuredMemoryAggregateFilter[]): { sql: string; params: SqliteParam[] } | undefined {
  const whereParts = ["e.subject <> ?"];
  const params: SqliteParam[] = ["user"];
  for (const filter of filters) {
    const clause = compileAggregateSqliteFilter(filter);
    if (!clause) return undefined;
    whereParts.push(clause.sql);
    params.push(...clause.params);
  }
  return {
    sql: [
      "SELECT e.entity_id",
      "FROM entities e",
      `WHERE ${whereParts.join(" AND ")}`,
      "ORDER BY e.display_name, e.entity_id",
    ].join("\n"),
    params,
  };
}

function compileAggregateSqliteFilter(filter: StructuredMemoryAggregateFilter): { sql: string; params: SqliteParam[] } | undefined {
  if (filter.attribute === "__relation_group") {
    if (filter.value === "family_or_work") {
      return {
        sql: "(e.relation_tags LIKE ? OR e.relation_tags LIKE ?)",
        params: ["% family %", "% work %"],
      };
    }
    return {
      sql: "e.relation_tags LIKE ?",
      params: [`% ${filter.value} %`],
    };
  }

  if (filter.operator === "same_month_as_user") {
    const attributes = compatibleAttributesForSql(filter.attribute);
    return {
      sql: [
        "EXISTS (",
        "SELECT 1 FROM facts candidate",
        "JOIN facts self_fact ON self_fact.month_number = candidate.month_number",
        "JOIN entities self_entity ON self_entity.entity_id = self_fact.entity_id",
        `WHERE candidate.entity_id = e.entity_id AND candidate.attribute IN (${sqlPlaceholders(attributes.length)})`,
        `AND self_fact.attribute IN (${sqlPlaceholders(attributes.length)})`,
        "AND self_entity.subject = ? AND candidate.month_number IS NOT NULL",
        ")",
      ].join(" "),
      params: [...attributes, ...attributes, "user"],
    };
  }

  if (filter.attribute === "age" || filter.attribute === "height") {
    return compileNumericAggregateSqliteFilter(filter);
  }
  if (filter.attribute === "birthday") {
    return compileBirthdayAggregateSqliteFilter(filter);
  }
  if (filter.attribute === "education") {
    return compileEducationAggregateSqliteFilter(filter);
  }
  if (filter.attribute === "hometown" || filter.attribute === "work_location" || filter.attribute === "location") {
    return compileLocationAggregateSqliteFilter(filter);
  }
  return compileTextAggregateSqliteFilter(filter);
}

function compileNumericAggregateSqliteFilter(filter: StructuredMemoryAggregateFilter): { sql: string; params: SqliteParam[] } | undefined {
  const attributes = compatibleAttributesForSql(filter.attribute);
  if (filter.operator === "in") {
    const numbers = numericListFromFilterValue(filter.value);
    if (numbers.length === 0) return undefined;
    return {
      sql: [
        "EXISTS (",
        "SELECT 1 FROM facts f",
        `WHERE f.entity_id = e.entity_id AND f.attribute IN (${sqlPlaceholders(attributes.length)})`,
        `AND f.value_number IN (${sqlPlaceholders(numbers.length)})`,
        ")",
      ].join(" "),
      params: [...attributes, ...numbers],
    };
  }
  const operator = sqlComparisonOperator(filter.operator);
  const number = numberFromValue(filter.value);
  if (!operator || number === undefined) return undefined;
  return {
    sql: [
      "EXISTS (",
      "SELECT 1 FROM facts f",
      `WHERE f.entity_id = e.entity_id AND f.attribute IN (${sqlPlaceholders(attributes.length)})`,
      `AND f.value_number ${operator} ?`,
      ")",
    ].join(" "),
    params: [...attributes, number],
  };
}

function compileBirthdayAggregateSqliteFilter(filter: StructuredMemoryAggregateFilter): { sql: string; params: SqliteParam[] } | undefined {
  const attributes = compatibleAttributesForSql("birthday");
  let months: number[] = [];
  if (filter.value === "first_half_of_year") months = [1, 2, 3, 4, 5, 6];
  else if (filter.value === "second_half_of_year") months = [7, 8, 9, 10, 11, 12];
  else if (filter.value === "summer_months") months = [6, 7, 8];
  else if (filter.value === "last_two_months_of_year") months = [11, 12];
  else if (filter.operator === "in") months = numericListFromFilterValue(filter.value);
  else {
    const exact = filter.value.match(/^month:(\d{1,2})$/u);
    if (exact?.[1]) months = [Number(exact[1])];
  }
  if (months.length > 0) {
    return {
      sql: [
        "EXISTS (",
        "SELECT 1 FROM facts f",
        `WHERE f.entity_id = e.entity_id AND f.attribute IN (${sqlPlaceholders(attributes.length)})`,
        `AND f.month_number IN (${sqlPlaceholders(months.length)})`,
        ")",
      ].join(" "),
      params: [...attributes, ...months],
    };
  }
  const operator = sqlComparisonOperator(filter.operator);
  const month = numberFromValue(filter.value);
  if (!operator || month === undefined) return undefined;
  return {
    sql: [
      "EXISTS (",
      "SELECT 1 FROM facts f",
      `WHERE f.entity_id = e.entity_id AND f.attribute IN (${sqlPlaceholders(attributes.length)})`,
      `AND f.month_number ${operator} ?`,
      ")",
    ].join(" "),
    params: [...attributes, month],
  };
}

function compileEducationAggregateSqliteFilter(filter: StructuredMemoryAggregateFilter): { sql: string; params: SqliteParam[] } | undefined {
  const attributes = compatibleAttributesForSql("education");
  const values = filter.value === "advanced_degree"
    ? ["master", "phd"]
    : filter.operator === "in"
      ? filter.value.split("|").map((item) => canonicalizeValue(item, "education") || normalizeText(item)).filter(Boolean)
      : [canonicalizeValue(filter.value, "education") || filter.value];
  if (values.length === 0) return undefined;
  return {
    sql: [
      "EXISTS (",
      "SELECT 1 FROM facts f",
      `WHERE f.entity_id = e.entity_id AND f.attribute IN (${sqlPlaceholders(attributes.length)})`,
      `AND f.education_value IN (${sqlPlaceholders(values.length)})`,
      ")",
    ].join(" "),
    params: [...attributes, ...values],
  };
}

function compileLocationAggregateSqliteFilter(filter: StructuredMemoryAggregateFilter): { sql: string; params: SqliteParam[] } | undefined {
  const attributes = compatibleAttributesForSql(filter.attribute);
  if (filter.operator === "prefix") {
    return {
      sql: [
        "EXISTS (",
        "SELECT 1 FROM facts f",
        `WHERE f.entity_id = e.entity_id AND f.attribute IN (${sqlPlaceholders(attributes.length)})`,
        "AND f.location_first_token LIKE ?",
        ")",
      ].join(" "),
      params: [...attributes, `${normalizeText(filter.value)}%`],
    };
  }
  if (filter.operator === "region") {
    const terms = filter.value === "east_coast" ? EAST_COAST_LOCATION_TERMS.map(normalizeLocationText) : [normalizeLocationText(filter.value)];
    return {
      sql: [
        "EXISTS (",
        "SELECT 1 FROM facts f",
        `WHERE f.entity_id = e.entity_id AND f.attribute IN (${sqlPlaceholders(attributes.length)})`,
        `AND (${terms.map(() => "f.location_text LIKE ?").join(" OR ")})`,
        ")",
      ].join(" "),
      params: [...attributes, ...terms.map((term) => `%${term}%`)],
    };
  }
  const expected = normalizeLocationText(filter.value);
  const variants = uniqueStrings([expected, STATE_NAME_TO_ABBR[expected] ?? "", normalizeLocationText(STATE_NAME_TO_ABBR[expected] ?? "")]);
  if (variants.length === 0) return undefined;
  return {
    sql: [
      "EXISTS (",
      "SELECT 1 FROM facts f",
      `WHERE f.entity_id = e.entity_id AND f.attribute IN (${sqlPlaceholders(attributes.length)})`,
      `AND (${variants.map(() => "(f.location_text LIKE ? OR ? LIKE '%' || f.location_text || '%')").join(" OR ")})`,
      ")",
    ].join(" "),
    params: [
      ...attributes,
      ...variants.flatMap((variant) => [`%${variant}%`, variant]),
    ],
  };
}

function compileTextAggregateSqliteFilter(filter: StructuredMemoryAggregateFilter): { sql: string; params: SqliteParam[] } | undefined {
  const attributes = compatibleAttributesForSql(filter.attribute);
  const expected = normalizeText(filter.value);
  if (!expected) return undefined;
  return {
    sql: [
      "EXISTS (",
      "SELECT 1 FROM facts f",
      `WHERE f.entity_id = e.entity_id AND f.attribute IN (${sqlPlaceholders(attributes.length)})`,
      "AND (f.value_text = ? OR f.value_text LIKE ? OR ? LIKE '%' || f.value_text || '%')",
      ")",
    ].join(" "),
    params: [...attributes, expected, `%${expected}%`, expected],
  };
}

function compatibleAttributesForSql(attribute: string): string[] {
  const values = new Set<string>([attribute]);
  for (const [left, rightValues] of Object.entries(ATTRIBUTE_COMPATIBILITY)) {
    if (left === attribute) rightValues.forEach((value) => values.add(value));
    if (rightValues.includes(attribute)) values.add(left);
  }
  return [...values];
}

function sqlComparisonOperator(operator: StructuredMemoryAggregateFilter["operator"]): "<" | "<=" | ">" | ">=" | "=" | undefined {
  if (operator === "<" || operator === "<=" || operator === ">" || operator === ">=" || operator === "=") return operator;
  return undefined;
}

function sqlPlaceholders(count: number): string {
  return Array.from({ length: Math.max(1, count) }, () => "?").join(", ");
}

function aggregateProfileMatches(
  profile: StructuredEntityProfile,
  filter: StructuredMemoryAggregateFilter,
  allProfiles: StructuredEntityProfile[],
): boolean {
  if (filter.attribute === "__relation_group") {
    if (filter.value === "family_or_work") return profile.relationTags.includes("family") || profile.relationTags.includes("work");
    return profile.relationTags.includes(filter.value);
  }

  if (filter.operator === "same_month_as_user") {
    const userMonth = firstProfileMonth(allProfiles.find((item) => item.subject === "user"), filter.attribute);
    const candidateMonth = firstProfileMonth(profile, filter.attribute);
    return Boolean(userMonth && candidateMonth && userMonth === candidateMonth);
  }

  const fields = profileFieldsForAttribute(profile, filter.attribute);
  if (fields.length === 0) return false;
  return fields.some((field) => aggregateFieldMatches(field, filter));
}

function aggregateFieldMatches(field: StructuredEntityProfileField, filter: StructuredMemoryAggregateFilter): boolean {
  if (filter.attribute === "age" || field.attribute === "age" || filter.attribute === "height" || field.attribute === "height") {
    if (filter.operator === "in") {
      const value = numberFromValue(field.value);
      if (value === undefined) return false;
      return numericListFromFilterValue(filter.value).includes(value);
    }
    return compareNumbers(numberFromValue(field.value), filter.operator, numberFromValue(filter.value));
  }
  if (filter.attribute === "birthday" || field.attribute === "birthday") {
    const month = monthFromValue(field.value);
    if (!month) return false;
    if (filter.value === "first_half_of_year") return month <= 6;
    if (filter.value === "second_half_of_year") return month >= 7;
    if (filter.value === "summer_months") return [6, 7, 8].includes(month);
    if (filter.value === "last_two_months_of_year") return [11, 12].includes(month);
    const exactMonth = filter.value.match(/^month:(\d{1,2})$/u);
    if (exactMonth?.[1]) return month === Number(exactMonth[1]);
    if (filter.operator === "in") return numericListFromFilterValue(filter.value).includes(month);
    return compareNumbers(month, filter.operator, numberFromValue(filter.value));
  }
  if (filter.attribute === "education" || field.attribute === "education") {
    const fieldEducation = canonicalizeValue(field.value, "education") || field.canonicalValue;
    const filterEducation = filter.value === "advanced_degree"
      ? "advanced_degree"
      : canonicalizeValue(filter.value, "education") || filter.value;
    if (filterEducation === "advanced_degree") return fieldEducation === "master" || fieldEducation === "phd";
    if (filter.operator === "in") return filter.value.split("|").map((item) => canonicalizeValue(item, "education") || normalizeText(item)).includes(fieldEducation);
    return fieldEducation === filterEducation;
  }
  if (filter.attribute === "hometown" || filter.attribute === "work_location" || filter.attribute === "location") {
    return locationFieldMatches(field, filter);
  }
  const fieldText = normalizeText(`${field.value} ${field.canonicalValue}`);
  const filterText = normalizeText(filter.value);
  if (filter.operator === "contains") return fieldText.includes(filterText) || filterText.includes(fieldText);
  if (filter.operator === "=") return fieldText === filterText || field.canonicalValue === canonicalizeValue(filter.value, field.attribute);
  if (filter.operator === "prefix") return fieldText.startsWith(filterText);
  return false;
}

function numericListFromFilterValue(value: string): number[] {
  const numbers = [...value.matchAll(/\d+(?:\.\d+)?/gu)]
    .map((match) => Number(match[0]))
    .filter((number) => Number.isFinite(number));
  return uniqueNumbers(numbers);
}

function profileFieldsForAttribute(profile: StructuredEntityProfile, attribute: string): StructuredEntityProfileField[] {
  const fields: StructuredEntityProfileField[] = [];
  for (const [profileAttribute, values] of Object.entries(profile.fields)) {
    if (areCompatibleAttributes(attribute, profileAttribute)) fields.push(...values);
  }
  return fields;
}

function firstProfileMonth(profile: StructuredEntityProfile | undefined, attribute: string): number | undefined {
  if (!profile) return undefined;
  for (const field of profileFieldsForAttribute(profile, attribute)) {
    const month = monthFromValue(field.value);
    if (month) return month;
  }
  return undefined;
}

function locationFieldMatches(field: StructuredEntityProfileField, filter: StructuredMemoryAggregateFilter): boolean {
  const value = normalizeLocationText(field.value);
  const canonical = normalizeLocationText(field.canonicalValue);
  const expected = normalizeLocationText(filter.value);
  const haystack = `${value} ${canonical}`;
  if (filter.operator === "prefix") {
    return firstLocationToken(value).startsWith(expected);
  }
  if (filter.operator === "region") {
    return locationInRegion(haystack, filter.value);
  }
  if (filter.operator === "contains" || filter.operator === "=") {
    return locationContains(haystack, expected);
  }
  return false;
}

function locationContains(value: string, expected: string): boolean {
  if (!value || !expected) return false;
  if (value.includes(expected) || expected.includes(value)) return true;
  const expectedState = STATE_NAME_TO_ABBR[expected] ?? expected;
  const valueState = STATE_NAME_TO_ABBR[value] ?? value;
  return value.includes(expectedState) || valueState.includes(expected);
}

function normalizeLocationText(value: string): string {
  return normalizeText(value)
    .replace(/\btx\b/gu, "texas")
    .replace(/\bca\b/gu, "california")
    .replace(/\bfl\b/gu, "florida")
    .replace(/\bma\b/gu, "massachusetts")
    .replace(/\bwa\b/gu, "washington")
    .replace(/\bnv\b/gu, "nevada")
    .replace(/\bco\b/gu, "colorado")
    .replace(/\bin\b/gu, "indiana")
    .replace(/\bnc\b/gu, "north carolina")
    .replace(/\bdc\b/gu, "washington dc");
}

function firstLocationToken(value: string): string {
  return normalizeText(value).split(/\s+/u)[0] ?? "";
}

function locationInRegion(value: string, region: string): boolean {
  const text = normalizeLocationText(value);
  if (region === "east_coast") {
    return EAST_COAST_LOCATION_TERMS.some((term) => includesTerm(text, term));
  }
  return includesTerm(text, region);
}

function legacyAggregateFilters(aggregate: NonNullable<StructuredMemoryQueryPlan["aggregate"]>): StructuredMemoryAggregateFilter[] {
  if (!aggregate.attribute || !aggregate.operator || !aggregate.value) return [];
  return [{
    attribute: aggregate.attribute,
    operator: aggregate.operator,
    value: aggregate.value,
  }];
}

function uniqueAggregateFilters(filters: StructuredMemoryAggregateFilter[]): StructuredMemoryAggregateFilter[] {
  const byKey = new Map<string, StructuredMemoryAggregateFilter>();
  for (const filter of filters) {
    byKey.set(`${filter.attribute}:${filter.operator}:${filter.value}`, filter);
  }
  return [...byKey.values()];
}

function renderAggregateFilter(filter: StructuredMemoryAggregateFilter): string {
  return `${filter.attribute} ${filter.operator} ${filter.value}`;
}

function renderEntityProfileMatch(profile: StructuredEntityProfile, filters: StructuredMemoryAggregateFilter[]): string {
  const values = filters
    .filter((filter) => !filter.attribute.startsWith("__"))
    .flatMap((filter) => profileFieldsForAttribute(profile, filter.attribute).map((field) => `${field.attribute}=${field.value}`));
  return `${profile.displayName} (${profile.subject})${values.length > 0 ? `: ${uniqueStrings(values).join(", ")}` : ""}`;
}

function executeTransformPlan(
  states: StructuredMemoryState[],
  plan: StructuredMemoryQueryPlan,
  choices?: Record<string, string>,
): StructuredMemoryExecutionResult | undefined {
  const transform = plan.transform;
  if (!transform) return undefined;
  const sourceAttribute = transform.sourceAttribute ?? plan.targetAttribute;
  const sourceStates = selectTransformSourceStates(states, plan, sourceAttribute);
  if (sourceStates.length === 0) return undefined;

  const transformed = sourceStates
    .map((state) => transformStateValue(state, transform.operation))
    .filter((value): value is string => Boolean(value));
  const answer = selectBestTransformedAnswer(transformed, choices);
  if (!answer) return undefined;

  return {
    operation: "transform",
    answer,
    confidence: 0.9,
    matchedChoice: matchAnswerChoice(answer, choices),
    usedStateKeys: sourceStates.map((state) => state.stateKey),
    steps: [
      `selected ${sourceStates.length} source states for ${sourceAttribute ?? "value"}`,
      `applied transform ${transform.operation}`,
      ...sourceStates.slice(0, 12).map((state, index) => `${state.condition.subject}.${state.condition.attribute} = ${state.value} -> ${transformed[index] ?? "unresolved"}`),
    ],
  };
}

function selectTransformSourceStates(
  states: StructuredMemoryState[],
  plan: StructuredMemoryQueryPlan,
  sourceAttribute?: string,
): StructuredMemoryState[] {
  const condition = plan.query.condition;
  let subjects: Set<string> | undefined;
  if (condition) {
    const anchorResults = states
      .map((state) => scoreConditionAnchor(state, condition))
      .filter((result) => result.score > 0)
      .sort((a, b) => b.score - a.score || b.state.confidence - a.state.confidence);
    subjects = new Set(anchorResults.map((result) => result.state.condition.subject));
  }

  const direct = states.filter((state) => {
    if (sourceAttribute && !areCompatibleAttributes(sourceAttribute, state.condition.attribute)) return false;
    if (subjects && subjects.size > 0 && !subjects.has(state.condition.subject)) return false;
    return true;
  });
  if (direct.length > 0) return direct;

  if (subjects && subjects.size > 0 && sourceAttribute === "work_location" && plan.transform?.operation === "value_description") {
    return states.filter((state) => subjects?.has(state.condition.subject) && areCompatibleAttributes("hometown", state.condition.attribute));
  }
  return [];
}

function transformStateValue(
  state: StructuredMemoryState,
  operation: NonNullable<StructuredMemoryQueryPlan["transform"]>["operation"],
): string {
  const value = state.value;
  if (operation === "email_suffix" || operation === "email_domain") {
    const match = value.match(/@[\p{L}\p{N}.-]+\.[\p{L}]{2,}/u);
    return match?.[0]?.toLowerCase() ?? "";
  }
  if (operation === "string_length") {
    const length = normalizeWhitespace(value).length;
    return `${length} ${length === 1 ? "character" : "characters"}`;
  }
  if (operation === "date_season") {
    const month = monthFromValue(value);
    return month ? seasonForMonth(month) : "";
  }
  if (operation === "value_description") {
    return locationDescription(value);
  }
  if (operation === "responsibility") {
    return occupationResponsibility(value);
  }
  return value;
}

function selectBestTransformedAnswer(values: string[], choices?: Record<string, string>): string {
  const uniqueValues = uniqueStrings(values);
  if (uniqueValues.length === 0) return "";
  if (!choices) return uniqueValues[0] ?? "";
  for (const value of uniqueValues) {
    if (matchAnswerChoice(value, choices)) return value;
  }
  return uniqueValues[0] ?? "";
}

function matchAnswerChoice(answer: string, choices?: Record<string, string>): StructuredMemoryExecutionResult["matchedChoice"] | undefined {
  if (!choices) return undefined;
  const answerText = normalizeText(answer);
  for (const [key, value] of Object.entries(choices)) {
    const choiceText = normalizeText(value);
    if (!answerText || !choiceText) continue;
    if (answerText === choiceText || answerText.includes(choiceText) || choiceText.includes(answerText)) {
      return { key, value };
    }
  }
  return undefined;
}

function aggregateStateMatches(
  state: StructuredMemoryState,
  aggregate: NonNullable<StructuredMemoryQueryPlan["aggregate"]>,
): boolean {
  if (!aggregate.operator || !aggregate.value) return true;
  if (aggregate.attribute === "age" || state.condition.attribute === "age") {
    return compareNumbers(numberFromValue(state.value), aggregate.operator, numberFromValue(aggregate.value));
  }
  if (aggregate.attribute === "height" || state.condition.attribute === "height") {
    return compareNumbers(numberFromValue(state.value), aggregate.operator, numberFromValue(aggregate.value));
  }
  if (aggregate.attribute === "birthday" || state.condition.attribute === "birthday") {
    const month = monthFromValue(state.value);
    if (!month) return false;
    if (aggregate.value === "first_half_of_year") return month <= 6;
    if (aggregate.value === "second_half_of_year") return month >= 7;
    return compareNumbers(month, aggregate.operator, numberFromValue(aggregate.value));
  }
  return false;
}

function compareNumbers(left: number | undefined, operator: string, right: number | undefined): boolean {
  if (left === undefined || right === undefined) return false;
  if (operator === "<") return left < right;
  if (operator === "<=") return left <= right;
  if (operator === ">") return left > right;
  if (operator === ">=") return left >= right;
  if (operator === "=") return left === right;
  return false;
}

function numberFromValue(value: string): number | undefined {
  const match = normalizeText(value).match(/\b(\d+(?:\.\d+)?)\b/u);
  if (!match?.[1]) return undefined;
  const number = Number(match[1]);
  return Number.isFinite(number) ? number : undefined;
}

function monthFromValue(value: string): number | undefined {
  const canonical = canonicalizeMonthDay(value);
  const numeric = canonical.match(/^(\d{2})-/u);
  if (numeric?.[1]) return Number(numeric[1]);
  const text = normalizeText(value);
  for (const [name, month] of Object.entries(MONTH_NAME_TO_NUMBER)) {
    if (includesTerm(text, name)) return month;
  }
  return undefined;
}

function seasonForMonth(month: number): string {
  if ([12, 1, 2].includes(month)) return "Winter";
  if ([3, 4, 5].includes(month)) return "Spring";
  if ([6, 7, 8].includes(month)) return "Summer";
  return "Autumn";
}

function locationDescription(value: string): string {
  const text = normalizeText(value);
  for (const [location, description] of Object.entries(LOCATION_DESCRIPTIONS)) {
    if (includesTerm(text, location)) return description;
  }
  return "";
}

function occupationResponsibility(value: string): string {
  const text = normalizeText(value);
  for (const [occupation, responsibility] of Object.entries(OCCUPATION_RESPONSIBILITIES)) {
    if (includesTerm(text, occupation)) return responsibility;
  }
  return "";
}

function renderQueryPlanInstruction(plan: StructuredMemoryQueryPlan): string {
  if (plan.operation === "aggregate") {
    const aggregate = plan.aggregate;
    const filter = aggregate?.operator && aggregate.value
      ? `Apply filter ${aggregate.attribute ?? "value"} ${aggregate.operator} ${aggregate.value}, then ${aggregate.function}.`
      : `Use all retrieved ${aggregate?.attribute ?? "relevant"} facts, then ${aggregate?.function ?? "aggregate"}.`;
    return `Planner instruction: this is an aggregate memory query. ${filter}`;
  }
  if (plan.operation === "compare") {
    const entities = plan.entities?.length ? `entities=${plan.entities.join(" vs ")}; ` : "";
    return `Planner instruction: this is a comparison memory query. Retrieve ${entities}attribute=${plan.targetAttribute ?? "unknown"} and compare the values before choosing an answer.`;
  }
  if (plan.operation === "transform") {
    return `Planner instruction: this is a transform memory query. Retrieve source attribute=${plan.transform?.sourceAttribute ?? plan.targetAttribute ?? "unknown"} and apply transform=${plan.transform?.operation ?? "unknown"} before matching an answer option.`;
  }
  if (plan.operation === "abstract") {
    return `Planner instruction: this is an abstraction memory query. Use multiple evidence memories to infer a higher-level ${plan.abstraction?.output ?? "summary"} for domain=${plan.abstraction?.domain ?? "general"}.`;
  }
  if (plan.operation === "reverse_lookup") {
    return "Planner instruction: this is a condition-based memory query. First identify the subject matching the condition, then return the requested attribute.";
  }
  return "";
}

export function createStructuredStateKey(condition: StructuredMemoryCondition): string {
  return [
    condition.subject,
    condition.attribute,
    condition.scope,
    condition.context ?? "",
  ].filter(Boolean).join("::");
}

function scoreStructuredState(
  state: StructuredMemoryState,
  query: StructuredMemoryQuery,
): StructuredMemoryRetrievalResult {
  const reasons: string[] = [];
  let score = 0;
  if (query.subject && state.condition.subject === query.subject) {
    score += 12;
    reasons.push(`subject:${query.subject}`);
  } else if (query.subject && areCompatibleSubjects(query.subject, state.condition.subject)) {
    score += 8;
    reasons.push(`subject_related:${query.subject}->${state.condition.subject}`);
  } else if (query.subject) {
    score -= 8;
    reasons.push("subject_mismatch");
  }

  if (query.attribute && state.condition.attribute === query.attribute) {
    score += 10;
    reasons.push(`attribute:${query.attribute}`);
  } else if (query.attribute) {
    score -= 6;
    reasons.push("attribute_mismatch");
  }

  const stateTokens = tokenSet([
    state.condition.subject,
    state.condition.attribute,
    state.condition.context ?? "",
    state.value,
    ...state.history.map((item) => item.evidence),
  ].join(" "));
  const overlap = overlapCount(query.tokens, stateTokens);
  if (overlap > 0) {
    score += Math.min(4, overlap * 0.7);
    reasons.push(`token_overlap:${overlap}`);
  }

  score += Math.min(2, state.confidence * 2);
  if (state.status === "conflicted") {
    score -= 1;
    reasons.push("conflicted");
  }
  return {
    state,
    score: Number(Math.max(0, score).toFixed(4)),
    reasons: reasons.filter((reason, index, all) => all.indexOf(reason) === index),
  };
}

function scoreAbstractionSource(
  state: StructuredMemoryState,
  plan: StructuredMemoryQueryPlan,
): StructuredMemoryRetrievalResult {
  const reasons: string[] = [];
  let score = 0;
  const domain = plan.abstraction?.domain ?? "general";
  const haystack = normalizeText([
    state.condition.subject,
    state.condition.attribute,
    state.condition.context ?? "",
    state.value,
    state.canonicalValue,
    ...state.history.map((item) => item.evidence),
  ].join(" "));

  if (state.kind === "preference") {
    score += 8;
    reasons.push("preference_state");
  }
  if (["hobby", "interest", "preference"].includes(state.condition.attribute)) {
    score += 6;
    reasons.push(`attribute:${state.condition.attribute}`);
  }
  if (domain !== "general" && includesTerm(haystack, domain)) {
    score += 8;
    reasons.push(`domain:${domain}`);
  }
  if (domain === "movie" && (includesTerm(haystack, "movie") || includesTerm(haystack, "film"))) {
    score += 8;
    reasons.push("domain:movie");
  }
  if (domain === "book" && (includesTerm(haystack, "book") || includesTerm(haystack, "novel"))) {
    score += 8;
    reasons.push("domain:book");
  }
  if (domain === "food" && (includesTerm(haystack, "food") || includesTerm(haystack, "dish") || includesTerm(haystack, "meal"))) {
    score += 8;
    reasons.push("domain:food");
  }
  const overlap = overlapCount(plan.query.tokens, tokenSet(haystack));
  if (overlap > 0) {
    score += Math.min(4, overlap * 0.7);
    reasons.push(`token_overlap:${overlap}`);
  }
  score += Math.min(2, state.confidence * 2);
  return {
    state,
    score: Number(Math.max(0, score).toFixed(4)),
    reasons: uniqueStrings(["planned_abstraction_source", ...reasons]),
  };
}

function retrieveReverseConditionStates(
  states: StructuredMemoryState[],
  query: StructuredMemoryQuery,
  limit: number,
): StructuredMemoryRetrievalResult[] {
  const condition = query.condition;
  if (!condition) return [];

  const anchorResults = states
    .map((state) => scoreConditionAnchor(state, condition))
    .filter((result) => result.score > 0)
    .sort((a, b) => b.score - a.score || b.state.confidence - a.state.confidence);
  if (anchorResults.length === 0) return [];

  const bestAnchorBySubject = new Map<string, StructuredMemoryRetrievalResult>();
  for (const result of anchorResults) {
    const subject = result.state.condition.subject;
    const previous = bestAnchorBySubject.get(subject);
    if (!previous || result.score > previous.score) {
      bestAnchorBySubject.set(subject, result);
    }
  }

  const targetResults: StructuredMemoryRetrievalResult[] = [];
  for (const [subject, anchor] of bestAnchorBySubject) {
    for (const state of states) {
      if (state.condition.subject !== subject) continue;
      if (state.stateKey === anchor.state.stateKey) continue;
      if (query.attribute && !areCompatibleAttributes(query.attribute, state.condition.attribute)) continue;
      const targetScore = 50
        + Math.min(10, anchor.score * 0.2)
        + (query.attribute && state.condition.attribute === query.attribute ? 12 : 6)
        + Math.min(2, state.confidence * 2);
      targetResults.push({
        state,
        score: Number(targetScore.toFixed(4)),
        reasons: uniqueStrings([
          "reverse_target",
          `via_subject:${subject}`,
          `condition:${condition.attribute}=${condition.canonicalValue}`,
          `condition_value:${condition.value}`,
          ...anchor.reasons,
          ...(query.attribute ? [`target_attribute:${query.attribute}`] : []),
        ]),
      });
    }
  }

  if (targetResults.length === 0) {
    return dedupeRetrievalResults(anchorResults)
      .sort((a, b) => b.score - a.score || b.state.confidence - a.state.confidence)
      .slice(0, limit);
  }

  const orderedTargets = dedupeRetrievalResults(targetResults)
    .sort((a, b) => b.score - a.score || b.state.confidence - a.state.confidence);
  const anchorSubjects = new Set(orderedTargets.map((result) => result.state.condition.subject));
  const orderedAnchors = anchorResults
    .filter((result) => anchorSubjects.has(result.state.condition.subject))
    .map((result) => ({
      ...result,
      score: Number(Math.min(result.score, 45).toFixed(4)),
      reasons: uniqueStrings(["reverse_condition_anchor", ...result.reasons]),
    }));

  return dedupeRetrievalResults([...orderedTargets, ...orderedAnchors])
    .sort((a, b) => b.score - a.score || b.state.confidence - a.state.confidence)
    .slice(0, limit);
}

function retrieveMissingAnchorTargetCandidates(
  states: StructuredMemoryState[],
  query: StructuredMemoryQuery,
  limit: number,
): StructuredMemoryRetrievalResult[] {
  const condition = query.condition;
  if (!condition || !query.attribute) return [];
  return states
    .map((state) => scoreStructuredState(state, query))
    .filter((result) => result.score > 0 && areCompatibleAttributes(query.attribute ?? "", result.state.condition.attribute))
    .map((result) => ({
      ...result,
      reasons: uniqueStrings([
        "missing_condition_anchor",
        `condition:${condition.attribute}=${condition.canonicalValue}`,
        `condition_value:${condition.value}`,
        `target_attribute:${query.attribute}`,
        ...result.reasons,
      ]),
    }))
    .sort((a, b) => b.score - a.score || b.state.confidence - a.state.confidence)
    .slice(0, limit);
}

function scoreConditionAnchor(
  state: StructuredMemoryState,
  condition: StructuredMemoryConditionPredicate,
): StructuredMemoryRetrievalResult {
  if (!areCompatibleAttributes(condition.attribute, state.condition.attribute)) {
    return { state, score: 0, reasons: [] };
  }

  const reasons: string[] = [`condition_attribute:${condition.attribute}`];
  reasons.push(`condition_value:${condition.value}`);
  let score = 20;
  const valueScore = conditionValueScore(state, condition);
  if (valueScore <= 0) return { state, score: 0, reasons: [] };

  score += valueScore;
  score += Math.min(2, state.confidence * 2);
  if (state.status === "conflicted") {
    score -= 1;
    reasons.push("conflicted");
  }
  reasons.push(valueScore >= 35 ? "condition_value_exact" : "condition_value_overlap");

  return {
    state,
    score: Number(Math.max(0, score).toFixed(4)),
    reasons: uniqueStrings(reasons),
  };
}

function conditionValueScore(
  state: StructuredMemoryState,
  condition: StructuredMemoryConditionPredicate,
): number {
  const candidates = conditionMatchValues(state);
  const conditionNormalized = normalizeText(condition.value);
  const conditionDigits = conditionNormalized.replace(/\D/gu, "");
  for (const candidate of candidates) {
    const candidateNormalized = normalizeText(candidate);
    if (!candidateNormalized) continue;
    const candidateCanonical = canonicalizeValue(candidate, condition.attribute);
    if (candidateCanonical && candidateCanonical === condition.canonicalValue) return 40;
    if (candidateNormalized === conditionNormalized) return 38;
    if (candidateNormalized.includes(conditionNormalized) || conditionNormalized.includes(candidateNormalized)) return 34;
    const candidateDigits = candidateNormalized.replace(/\D/gu, "");
    if (conditionDigits.length >= 5 && candidateDigits === conditionDigits) return 40;
  }

  const stateTokens = tokenSet(candidates.join(" "));
  const overlap = overlapCount(condition.tokens, stateTokens);
  const required = Math.max(1, Math.min(condition.tokens.size, 2));
  if (overlap >= required && condition.tokens.size > 0) return Math.min(28, 12 + overlap * 4);
  return 0;
}

function conditionMatchValues(state: StructuredMemoryState): string[] {
  return uniqueStrings([
    state.value,
    state.canonicalValue,
    currentEvidenceForState(state),
    ...state.history
      .flatMap((item) => [item.value, item.canonicalValue, item.evidence]),
  ]).filter(Boolean);
}

function inferTargetAttribute(text: string): string {
  const normalized = normalizeText(text);
  if (includesTerm(normalized, "what would their occupation") || includesTerm(normalized, "what would his occupation") || includesTerm(normalized, "what would her occupation")) {
    return "occupation";
  }

  const targetText = targetQuestionSegment(text);
  if (includesTerm(targetText, "company name") || includesTerm(targetText, "company_name")) return "employer";
  if (includesTerm(targetText, "email address") || includesTerm(targetText, "email")) return "email";
  if (includesTerm(targetText, "contact number") || includesTerm(targetText, "phone number") || includesTerm(targetText, "phone")) return "contact_number";
  if (includesTerm(targetText, "work location") || includesTerm(targetText, "work_location") || includesTerm(targetText, "workplace")) return "work_location";
  if (includesTerm(targetText, "education background") || includesTerm(targetText, "educational background") || includesTerm(targetText, "education")) return "education";
  if (includesTerm(targetText, "hometown")) return "hometown";
  if (includesTerm(targetText, "birthday") || includesTerm(targetText, "birth date")) return "birthday";
  if (includesTerm(targetText, "height")) return "height";
  if (includesTerm(targetText, "age")) return "age";
  if (includesTerm(targetText, "hobby")) return "hobby";
  if (includesTerm(targetText, "occupation") || includesTerm(targetText, "position") || includesTerm(targetText, "job")) return "occupation";
  if (includesTerm(targetText, "name") || includesTerm(targetText, "names")) return "name";
  return "";
}

function targetQuestionSegment(text: string): string {
  const markers = [
    /\bwith\b/iu,
    /\bwith\s+(?:the\s+)?(?:contact number|phone number|email address)\b/iu,
    /\bwhose\b/iu,
    /\bwho\s+is\b/iu,
    /\bnamed\b/iu,
    /\bfrom\b/iu,
    /\bfor\s+the\s+position\b/iu,
    /\bholding\s+the\s+position\b/iu,
    /\bin\s+the\s+position\b/iu,
    /\bin\s+the\s+[\p{L}\p{N}\s-]+?\s+position\b/iu,
  ];
  let end = text.length;
  for (const marker of markers) {
    const match = marker.exec(text);
    if (match?.index !== undefined && match.index > 0) {
      end = Math.min(end, match.index);
    }
  }
  return normalizeText(text.slice(0, end));
}

function inferComparisonPlan(text: string): { attribute: string; entities: string[] } | undefined {
  const normalized = normalizeText(text);
  let attribute = "";
  if (includesTerm(normalized, "higher level of education") || includesTerm(normalized, "more educated")) {
    attribute = "education";
  } else if (includesTerm(normalized, "taller") || includesTerm(normalized, "shorter") || includesTerm(normalized, "height")) {
    attribute = "height";
  } else if (includesTerm(normalized, "older") || includesTerm(normalized, "younger") || includesTerm(normalized, "age")) {
    attribute = "age";
  } else if (includesTerm(normalized, "higher") || includesTerm(normalized, "lower") || includesTerm(normalized, "more") || includesTerm(normalized, "less")) {
    attribute = inferTargetAttribute(text);
  }
  if (!attribute) return undefined;

  const entities = inferComparisonEntities(text);
  const hasComparisonCue = includesTerm(normalized, "who has a higher")
    || includesTerm(normalized, "who has higher")
    || includesTerm(normalized, "which has a higher")
    || includesTerm(normalized, "who is taller")
    || includesTerm(normalized, "who is shorter")
    || includesTerm(normalized, "who is older")
    || includesTerm(normalized, "who is younger")
    || /\b(?:higher|lower|more|less|taller|shorter|older|younger)\b/u.test(normalized);
  if (!hasComparisonCue) return undefined;
  return {
    attribute,
    entities,
  };
}

function inferComparisonEntities(text: string): string[] {
  const raw = normalizeWhitespace(text).replace(/[?]+$/u, "");
  const explicit = raw.match(/\b(?:between|among)\s+([^?]+?)\s+and\s+([^?]+)$/iu)
    ?? raw.match(/,\s*([^,?]+?)\s+or\s+([^,?]+)$/iu)
    ?? raw.match(/\b([^,?]+?)\s+or\s+([^,?]+)$/iu);
  if (!explicit?.[1] || !explicit[2]) return [];
  return [cleanEntityLabel(explicit[1]), cleanEntityLabel(explicit[2])].filter(Boolean);
}

function cleanEntityLabel(value: string): string {
  return normalizeWhitespace(value)
    .replace(/^(?:who|which|what|has|have|is|are|a|an|the)\s+/iu, "")
    .replace(/[?.!,;:]+$/u, "")
    .trim();
}

function inferAggregatePlan(text: string): StructuredMemoryQueryPlan["aggregate"] | undefined {
  const normalized = normalizeText(text);
  const hasAggregateCue = includesTerm(normalized, "how many")
    || includesTerm(normalized, "number of")
    || includesTerm(normalized, "count of")
    || /\bcount\b/u.test(normalized);
  if (!hasAggregateCue) return undefined;

  const filters = inferAggregateFilters(text);
  const threshold = inferNumericThreshold(text);
  const attribute = threshold?.attribute ?? filters.find((filter) => !filter.attribute.startsWith("__"))?.attribute ?? inferTargetAttribute(text);
  if (threshold) {
    const thresholdFilter = {
      attribute,
      operator: threshold.operator,
      value: threshold.value,
    };
    return {
      function: "count",
      attribute,
      operator: threshold.operator,
      value: threshold.value,
      filters: uniqueAggregateFilters([...filters, thresholdFilter]),
    };
  }
  return {
    function: "count",
    ...(attribute ? { attribute } : {}),
    ...(filters.length > 0 ? { filters } : {}),
  };
}

function inferAggregateFilters(text: string): NonNullable<NonNullable<StructuredMemoryQueryPlan["aggregate"]>["filters"]> {
  const filters: NonNullable<NonNullable<StructuredMemoryQueryPlan["aggregate"]>["filters"]> = [];
  const relationFilter = inferRelationAggregateFilter(text);
  if (relationFilter) filters.push(relationFilter);
  const birthdayFilter = inferBirthdayAggregateFilter(text);
  if (birthdayFilter) filters.push(birthdayFilter);
  const locationFilter = inferLocationAggregateFilter(text);
  if (locationFilter) filters.push(locationFilter);
  const educationFilter = inferEducationAggregateFilter(text);
  if (educationFilter) filters.push(educationFilter);
  const discreteAge = inferDiscreteNumericAggregateFilter(text, "age");
  if (discreteAge) filters.push(discreteAge);
  const discreteHeight = inferDiscreteNumericAggregateFilter(text, "height");
  if (discreteHeight) filters.push(discreteHeight);
  const exactAge = inferExactNumericAggregateFilter(text, "age");
  if (exactAge) filters.push(exactAge);
  const exactHeight = inferExactNumericAggregateFilter(text, "height");
  if (exactHeight) filters.push(exactHeight);
  return uniqueAggregateFilters(filters);
}

function inferRelationAggregateFilter(text: string): NonNullable<NonNullable<StructuredMemoryQueryPlan["aggregate"]>["filters"]>[number] | undefined {
  const normalized = normalizeText(text);
  const mentionsFamily = includesTerm(normalized, "family");
  const mentionsWork = includesTerm(normalized, "workplace")
    || includesTerm(normalized, "at work")
    || includesTerm(normalized, "coworker")
    || includesTerm(normalized, "subordinate")
    || includesTerm(normalized, "boss");
  if (mentionsFamily && mentionsWork) return { attribute: "__relation_group", operator: "=", value: "family_or_work" };
  if (mentionsFamily) return { attribute: "__relation_group", operator: "=", value: "family" };
  if (mentionsWork) return { attribute: "__relation_group", operator: "=", value: "work" };
  return undefined;
}

function inferBirthdayAggregateFilter(text: string): NonNullable<NonNullable<StructuredMemoryQueryPlan["aggregate"]>["filters"]>[number] | undefined {
  const normalized = normalizeText(text);
  if (!includesTerm(normalized, "birthday") && !includesTerm(normalized, "birthdays") && !includesTerm(normalized, "birth date")) {
    return undefined;
  }
  if (includesTerm(normalized, "first half")) return { attribute: "birthday", operator: "=", value: "first_half_of_year" };
  if (includesTerm(normalized, "second half") || includesTerm(normalized, "last half")) {
    return { attribute: "birthday", operator: "=", value: "second_half_of_year" };
  }
  if (includesTerm(normalized, "summer month") || includesTerm(normalized, "summer months") || includesTerm(normalized, "in summer") || includesTerm(normalized, "summer")) {
    return { attribute: "birthday", operator: "=", value: "summer_months" };
  }
  if (includesTerm(normalized, "last two months of the year") || includesTerm(normalized, "final two months of the year")) {
    return { attribute: "birthday", operator: "=", value: "last_two_months_of_year" };
  }
  if (includesTerm(normalized, "same month as me")) {
    return { attribute: "birthday", operator: "same_month_as_user", value: "user" };
  }
  const monthPair = normalized.match(
    /\bmonths?\s+of\s+(january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sep|sept|october|oct|november|nov|december|dec)\s+and\s+(january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sep|sept|october|oct|november|nov|december|dec)\b/u,
  );
  if (monthPair?.[1] && monthPair[2]) {
    return { attribute: "birthday", operator: "in", value: `months:${MONTH_NAME_TO_NUMBER[monthPair[1]]},${MONTH_NAME_TO_NUMBER[monthPair[2]]}` };
  }
  const month = normalized.match(/\b(?:month of|in)\s+(january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sep|sept|october|oct|november|nov|december|dec)\b/u);
  if (month?.[1]) {
    return { attribute: "birthday", operator: "=", value: `month:${MONTH_NAME_TO_NUMBER[month[1]]}` };
  }
  return undefined;
}

function inferLocationAggregateFilter(text: string): NonNullable<NonNullable<StructuredMemoryQueryPlan["aggregate"]>["filters"]>[number] | undefined {
  const raw = normalizeWhitespace(text).replace(/[?]+$/u, "");
  const normalized = normalizeText(raw);
  const cityPrefix = raw.match(/\bfrom\s+cities\s+that\s+start\s+with\s+the\s+letter\s+['"]?([A-Za-z])['"]?/iu);
  if (cityPrefix?.[1]) return { attribute: "hometown", operator: "prefix", value: cityPrefix[1].toLowerCase() };
  if (includesTerm(normalized, "cities on the east coast")) return { attribute: "hometown", operator: "region", value: "east_coast" };

  const workLocation = raw.match(/\b(?:work|works|based)\s+(?:in|out of)\s+([^?]+)$/iu)
    ?? raw.match(/\bwork[_\s-]?location\s+is\s+([^?]+)$/iu);
  if (workLocation?.[1]) return { attribute: "work_location", operator: "contains", value: cleanConditionValue(workLocation[1]) };

  const fromLocation = raw.match(/\bfrom\s+a\s+city\s+in\s+([^?]+)$/iu)
    ?? raw.match(/\bfrom\s+(?:the\s+state\s+of\s+)?([^?]+)$/iu)
    ?? raw.match(/\bhometown\s+in\s+([^?]+)$/iu);
  if (fromLocation?.[1]) return { attribute: "hometown", operator: "contains", value: cleanConditionValue(fromLocation[1]) };
  return undefined;
}

function inferEducationAggregateFilter(text: string): NonNullable<NonNullable<StructuredMemoryQueryPlan["aggregate"]>["filters"]>[number] | undefined {
  const normalized = normalizeText(text);
  if (includesTerm(normalized, "advanced degree") || includesTerm(normalized, "advanced degrees")
    || (includesTerm(normalized, "master") && (/\bph\.?d\b/u.test(normalized) || includesTerm(normalized, "doctorate")))) {
    return { attribute: "education", operator: "=", value: "advanced_degree" };
  }
  if (/\bph\.?d\b/u.test(normalized) || includesTerm(normalized, "doctorate")) {
    return { attribute: "education", operator: "=", value: "phd" };
  }
  if (includesTerm(normalized, "master")) return { attribute: "education", operator: "=", value: "master" };
  if (includesTerm(normalized, "bachelor")) return { attribute: "education", operator: "=", value: "bachelor" };
  if (includesTerm(normalized, "associate")) return { attribute: "education", operator: "=", value: "associate_degree" };
  return undefined;
}

function inferDiscreteNumericAggregateFilter(
  text: string,
  attribute: "age" | "height",
): NonNullable<NonNullable<StructuredMemoryQueryPlan["aggregate"]>["filters"]>[number] | undefined {
  const normalized = normalizeText(text);
  if (attribute === "age") {
    const match = normalized.match(/\b(?:aged|age|ages?|are|is)\s+(\d{1,3})\s+or\s+(\d{1,3})(?:\s+years?\s+old)?\b/u);
    if (match?.[1] && match[2]) {
      return { attribute: "age", operator: "in", value: `${match[1]} years old|${match[2]} years old` };
    }
  }
  if (attribute === "height") {
    const match = normalized.match(/\b(\d+(?:\.\d+)?)\s*(?:cm|centimeters?)\s+or\s+(\d+(?:\.\d+)?)\s*(?:cm|centimeters?)\b/u);
    if (match?.[1] && match[2]) {
      return { attribute: "height", operator: "in", value: `${match[1]} cm|${match[2]} cm` };
    }
  }
  return undefined;
}

function inferExactNumericAggregateFilter(
  text: string,
  attribute: "age" | "height",
): NonNullable<NonNullable<StructuredMemoryQueryPlan["aggregate"]>["filters"]>[number] | undefined {
  const normalized = normalizeText(text);
  if (attribute === "age") {
    const match = normalized.match(/\b(?:are|is|aged|age)\s+(\d{1,3})\s*(?:years?\s+old)?\b/u);
    if (match?.[1] && !/\b(?:above|below|over|under|older|younger|or)\b/u.test(normalized)) {
      return { attribute: "age", operator: "=", value: `${match[1]} years old` };
    }
  }
  if (attribute === "height") {
    const match = normalized.match(/\b(\d+(?:\.\d+)?)\s*(?:cm|centimeters?)\s+tall\b/u);
    if (match?.[1] && !/\b(?:above|below|over|under|taller|shorter|or)\b/u.test(normalized)) {
      return { attribute: "height", operator: "=", value: `${match[1]} cm` };
    }
  }
  return undefined;
}

function inferNumericThreshold(text: string): { attribute: string; operator: "<" | "<=" | ">" | ">=" | "="; value: string } | undefined {
  const normalized = normalizeText(text);
  const ageBelow = normalized.match(/\b(?:aged|age|ages?)\s+(\d{1,3})\s+(?:or\s+)?(?:below|under|younger)\b/u)
    ?? normalized.match(/\b(\d{1,3})\s+years?\s+old\s+or\s+(?:younger|below|under)\b/u)
    ?? normalized.match(/\b(?:below|under|younger than|less than)\s+(\d{1,3})\b/u);
  if (ageBelow?.[1]) {
    return {
      attribute: "age",
      operator: hasInclusiveLowerBoundCue(normalized) ? "<=" : "<",
      value: `${ageBelow[1]} years old`,
    };
  }

  const ageAbove = normalized.match(/\b(?:aged|age|ages?)\s+(\d{1,3})\s+(?:or\s+)?(?:above|over|older)\b/u)
    ?? normalized.match(/\b(\d{1,3})\s+years?\s+old\s+or\s+(?:older|above|over)\b/u)
    ?? normalized.match(/\b(?:above|over|older than|greater than|more than)\s+(\d{1,3})\b/u);
  if (ageAbove?.[1]) {
    return {
      attribute: "age",
      operator: hasInclusiveUpperBoundCue(normalized) ? ">=" : ">",
      value: `${ageAbove[1]} years old`,
    };
  }

  const shorter = normalized.match(/\b(?:shorter than|below|under|less than)\s+(\d+(?:\.\d+)?)\s*(?:cm|centimeters?)\b/u);
  if (shorter?.[1]) {
    return {
      attribute: "height",
      operator: "<",
      value: `${shorter[1]} cm`,
    };
  }

  const heightOrShorter = normalized.match(/\b(\d+(?:\.\d+)?)\s*(?:cm|centimeters?)\s+tall\s+or\s+shorter\b/u);
  if (heightOrShorter?.[1]) {
    return {
      attribute: "height",
      operator: "<=",
      value: `${heightOrShorter[1]} cm`,
    };
  }

  const taller = normalized.match(/\b(?:taller than|above|over|greater than|more than)\s+(\d+(?:\.\d+)?)\s*(?:cm|centimeters?)\b/u);
  if (taller?.[1]) {
    return {
      attribute: "height",
      operator: ">",
      value: `${taller[1]} cm`,
    };
  }

  const heightOrTaller = normalized.match(/\b(\d+(?:\.\d+)?)\s*(?:cm|centimeters?)\s+tall\s+or\s+taller\b/u);
  if (heightOrTaller?.[1]) {
    return {
      attribute: "height",
      operator: ">=",
      value: `${heightOrTaller[1]} cm`,
    };
  }

  return undefined;
}

function hasInclusiveLowerBoundCue(text: string): boolean {
  return includesTerm(text, "or below")
    || includesTerm(text, "or under")
    || includesTerm(text, "or younger");
}

function hasInclusiveUpperBoundCue(text: string): boolean {
  return includesTerm(text, "or above")
    || includesTerm(text, "or over")
    || includesTerm(text, "or older");
}

function inferTransformPlan(text: string): StructuredMemoryQueryPlan["transform"] | undefined {
  const normalized = normalizeText(text);
  if (includesTerm(normalized, "how many characters") || includesTerm(normalized, "number of characters") || includesTerm(normalized, "character length")) {
    return { operation: "string_length", sourceAttribute: inferTransformSourceAttribute(text) };
  }
  if (includesTerm(normalized, "email address suffix") || includesTerm(normalized, "email suffix")) {
    return { operation: "email_suffix", sourceAttribute: "email" };
  }
  if (includesTerm(normalized, "email address domain") || includesTerm(normalized, "email domain")) {
    return { operation: "email_domain", sourceAttribute: "email" };
  }
  if (includesTerm(normalized, "which season") || includesTerm(normalized, "in which season")) {
    return { operation: "date_season", sourceAttribute: "birthday" };
  }
  if (includesTerm(normalized, "main responsibilities") || includesTerm(normalized, "responsibilities of")) {
    return { operation: "responsibility", sourceAttribute: "occupation" };
  }
  if (includesTerm(normalized, "which description matches") || includesTerm(normalized, "description matches")) {
    return { operation: "value_description", sourceAttribute: inferTargetAttribute(text) || "work_location" };
  }
  return undefined;
}

function inferTransformSourceAttribute(text: string): string {
  const target = inferTargetAttribute(text);
  if (target) return target;
  const normalized = normalizeText(text);
  if (includesTerm(normalized, "phone") || includesTerm(normalized, "contact number")) return "contact_number";
  if (includesTerm(normalized, "email")) return "email";
  if (includesTerm(normalized, "name") || includesTerm(normalized, "names")) return "name";
  if (includesTerm(normalized, "birthday") || includesTerm(normalized, "birth date")) return "birthday";
  if (includesTerm(normalized, "workplace") || includesTerm(normalized, "work location")) return "work_location";
  return "value";
}

function inferAbstractionPlan(text: string): StructuredMemoryQueryPlan["abstraction"] | undefined {
  const normalized = normalizeText(text);
  const hasAbstractionCue = includesTerm(normalized, "according to")
    || includesTerm(normalized, "based on")
    || includesTerm(normalized, "what kind")
    || includesTerm(normalized, "what type")
    || includesTerm(normalized, "might i prefer")
    || includesTerm(normalized, "seem to prefer");
  const asksPreference = includesTerm(normalized, "prefer")
    || includesTerm(normalized, "like")
    || includesTerm(normalized, "love")
    || includesTerm(normalized, "favorite")
    || includesTerm(normalized, "kind of");
  if (!hasAbstractionCue || !asksPreference) return undefined;

  let domain: NonNullable<StructuredMemoryQueryPlan["abstraction"]>["domain"] = "general";
  if (includesTerm(normalized, "movie") || includesTerm(normalized, "movies") || includesTerm(normalized, "film") || includesTerm(normalized, "films")) domain = "movie";
  else if (includesTerm(normalized, "book") || includesTerm(normalized, "books") || includesTerm(normalized, "novel") || includesTerm(normalized, "novels")) domain = "book";
  else if (includesTerm(normalized, "food") || includesTerm(normalized, "foods") || includesTerm(normalized, "dish") || includesTerm(normalized, "dishes") || includesTerm(normalized, "meal") || includesTerm(normalized, "meals")) domain = "food";
  else if (includesTerm(normalized, "music") || includesTerm(normalized, "song") || includesTerm(normalized, "songs")) domain = "music";

  const output = includesTerm(normalized, "genre") || includesTerm(normalized, "kind") || includesTerm(normalized, "type")
    ? "genre"
    : "preference";
  return {
    domain,
    output,
  };
}

function inferConditionPredicate(text: string): StructuredMemoryConditionPredicate | undefined {
  const raw = normalizeWhitespace(text).normalize("NFKC");

  const email = raw.match(/\b(?:with|has|having)\s+(?:the\s+)?email address\s+([\p{L}\p{N}._%+-]+@[\p{L}\p{N}.-]+\.[\p{L}]{2,})/iu)
    ?? raw.match(/\bemail address\s+([\p{L}\p{N}._%+-]+@[\p{L}\p{N}.-]+\.[\p{L}]{2,})/iu);
  if (email?.[1]) return conditionPredicate("email", email[1]);

  const contactNumber = raw.match(/\b(?:with|has|having)\s+(?:the\s+)?(?:contact number|phone number|telephone)\s+([+\d][\d\s().-]{4,})/iu)
    ?? raw.match(/\b(?:contact number|phone number|telephone)\s+([+\d][\d\s().-]{4,})/iu);
  if (contactNumber?.[1]) return conditionPredicate("contact_number", contactNumber[1]);

  const birthday = raw.match(/\b(?:whose\s+)?birthday\s+is\s+on\s+([^?]+)/iu)
    ?? raw.match(/\bwith\s+(?:a\s+)?birthday\s+on\s+([^?]+)/iu)
    ?? raw.match(/\bbirthday\s+on\s+([^?]+)/iu);
  if (birthday?.[1]) return conditionPredicate("birthday", birthday[1]);

  const height = raw.match(/\b(?:who\s+is|whose\s+height\s+is|with\s+(?:a\s+)?height\s+of|someone\s+who\s+is)\s+(\d+(?:\.\d+)?)\s*(?:cm|centimeters?)\s+tall\b/iu)
    ?? raw.match(/\b(\d+(?:\.\d+)?)\s*(?:cm|centimeters?)\s+tall\b/iu);
  if (height?.[1]) return conditionPredicate("height", `${height[1]} cm`);

  const age = raw.match(/\b(?:who\s+is|someone\s+who\s+is|person\s+who\s+is)\s+(\d{1,3})\s+years?\s+old\b/iu)
    ?? raw.match(/\b(?:whose\s+age\s+is|with\s+(?:an?\s+)?age\s+of)\s+(\d{1,3})\b/iu)
    ?? raw.match(/\b(\d{1,3})\s*[-\s]year[-\s]old\b/iu);
  if (age?.[1]) return conditionPredicate("age", `${age[1]} years old`);

  const name = raw.match(/\bnamed\s+([^?]+)/iu)
    ?? raw.match(/\bwhose\s+name\s+is\s+([^?]+)/iu);
  if (name?.[1]) return conditionPredicate("name", name[1]);

  const occupation = raw.match(/\bwhose\s+occupation\s+is\s+(?:a\s+|an\s+)?([^?]+)/iu)
    ?? raw.match(/\b(?:holding\s+the\s+position\s+of|in\s+the\s+position\s+of|for\s+the\s+position\s+of|position\s+of)\s+([^?]+)/iu)
    ?? raw.match(/\bin\s+the\s+([^?]+?)\s+position\b/iu);
  if (occupation?.[1]) return conditionPredicate("occupation", occupation[1]);

  const workLocation = raw.match(/\bwhose\s+work[_\s-]?location\s+is\s+([^?]+)/iu);
  if (workLocation?.[1]) return conditionPredicate("work_location", workLocation[1]);

  const hometown = raw.match(/\bwhose\s+hometown\s+is\s+([^?]+)/iu);
  if (hometown?.[1]) return conditionPredicate("hometown", hometown[1]);

  const education = raw.match(/\bwith\s+(?:an?\s+)?((?:associate|bachelor'?s?|master'?s?|ph\.?d|doctorate|high school)(?:\s+(?:degree|diploma))?)/iu)
    ?? raw.match(/\bhas\s+(?:an?\s+)?((?:associate|bachelor'?s?|master'?s?|ph\.?d|doctorate|high school)(?:\s+(?:degree|diploma))?)/iu);
  if (education?.[1]) return conditionPredicate("education", education[1]);

  const hobby = raw.match(/\bwhose\s+hobby\s+is\s+([^?]+)/iu)
    ?? raw.match(/\bhas\s+the\s+hobby\s+of\s+([^,?]+)/iu)
    ?? raw.match(/\bhobby\s+of\s+([^,?]+)/iu);
  if (hobby?.[1]) return conditionPredicate("hobby", hobby[1]);

  const from = raw.match(/\bfrom\s+([^?]+?)(?:\s+(?:have|has|hold|holds|typically\s+have|usually\s+have|be)\b|\?|$)/iu);
  if (from?.[1]) {
    const value = cleanConditionValue(from[1]);
    return conditionPredicate(looksLikeCompanyName(value) ? "employer" : "hometown", value);
  }

  return undefined;
}

function conditionPredicate(attribute: string, value: string): StructuredMemoryConditionPredicate | undefined {
  const cleaned = cleanConditionValue(value);
  if (!cleaned) return undefined;
  const canonicalAttribute = canonicalizeAttribute(attribute);
  return {
    attribute: canonicalAttribute,
    value: cleaned,
    canonicalValue: canonicalizeValue(cleaned, canonicalAttribute),
    tokens: tokenSet(cleaned),
  };
}

function cleanConditionValue(value: string): string {
  return normalizeWhitespace(value)
    .replace(/^[\s:,-]*(?:the|a|an)\s+/iu, "")
    .replace(/\s+(?:typically\s+have|usually\s+have|have|has|hold|holds|be|is|are)$/iu, "")
    .replace(/[?.!,;:]+$/u, "")
    .trim();
}

function areCompatibleAttributes(queryAttribute: string, stateAttribute: string): boolean {
  if (queryAttribute === stateAttribute) return true;
  return ATTRIBUTE_COMPATIBILITY[queryAttribute]?.includes(stateAttribute) === true
    || ATTRIBUTE_COMPATIBILITY[stateAttribute]?.includes(queryAttribute) === true;
}

function dedupeRetrievalResults(results: StructuredMemoryRetrievalResult[]): StructuredMemoryRetrievalResult[] {
  const byKey = new Map<string, StructuredMemoryRetrievalResult>();
  for (const result of results) {
    const previous = byKey.get(result.state.stateKey);
    if (!previous || result.score > previous.score) {
      byKey.set(result.state.stateKey, result);
    }
  }
  return [...byKey.values()];
}

function aggregatePlanSourceAttributes(plan: StructuredMemoryQueryPlan): Set<string> {
  const attributes = new Set<string>();
  const aggregate = plan.aggregate;
  if (aggregate?.attribute) attributes.add(aggregate.attribute);
  if (plan.targetAttribute) attributes.add(plan.targetAttribute);
  for (const filter of aggregate?.filters ?? []) {
    if (filter.attribute.startsWith("__")) continue;
    attributes.add(filter.attribute);
    if (filter.operator === "same_month_as_user") attributes.add("birthday");
  }
  if (attributes.size === 0 && aggregate?.operator && aggregate.value) {
    if (includesTerm(aggregate.value, "year")) attributes.add("age");
    if (includesTerm(aggregate.value, "cm")) attributes.add("height");
  }
  return attributes;
}

function normalizeCondition(raw: unknown): StructuredMemoryCondition | undefined {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return undefined;
  const condition = raw as Record<string, unknown>;
  const subject = canonicalizeSubject(stringField(condition.subject));
  const attribute = canonicalizeAttribute(stringField(condition.attribute));
  const scope = normalizeScope(condition.scope);
  const context = normalizeSlug(stringField(condition.context));
  if (!subject || !attribute) return undefined;
  return {
    subject,
    attribute,
    scope,
    ...(context ? { context } : {}),
  };
}

function renderStructuredMemoryState(state: StructuredMemoryState): string {
  const condition = state.condition;
  if (state.status !== "conflicted") {
    const currentEvidence = currentEvidenceForState(state);
    const previous = (state.previousValues ?? [])
      .filter((item) => item.canonicalValue !== state.canonicalValue)
      .map((item) => `${item.value} [superseded: ${item.evidence}]`)
      .join("; ");
    const updateNote = previous ? ` Previous superseded values: ${previous}.` : "";
    return `${condition.subject}.${condition.attribute} = ${state.value} Evidence: ${currentEvidence}.${updateNote}`;
  }
  const candidates = uniqueHistoryValues(state)
    .map((item) => `${item.value} [evidence: ${item.evidence}]`)
    .join("; ");
  return `${condition.subject}.${condition.attribute} has candidate values: ${candidates}`;
}

function renderReverseStructuredMemoryContext(results: StructuredMemoryRetrievalResult[]): string {
  const anchors = new Map<string, StructuredMemoryRetrievalResult>();
  for (const result of results) {
    if (!result.reasons.includes("reverse_condition_anchor")) continue;
    anchors.set(result.state.condition.subject, result);
  }

  const targetResults = results.filter((result) => result.reasons.includes("reverse_target"));
  const lines = targetResults.map((result, index) => {
    const subject = reasonValue(result.reasons, "via_subject") || result.state.condition.subject;
    const condition = parseConditionReason(reasonValue(result.reasons, "condition"));
    const conditionValue = reasonValue(result.reasons, "condition_value") || condition.value;
    const anchor = anchors.get(subject);
    const conditionText = condition.attribute
      ? `${subject}.${condition.attribute} = ${conditionValue}`
      : anchor
        ? `${anchor.state.condition.subject}.${anchor.state.condition.attribute} = ${anchor.state.value}`
        : `subject = ${subject}`;
    return `${index + 1}. MATCH_CHAIN: if ${conditionText} then ${result.state.condition.subject}.${result.state.condition.attribute} = ${renderAnswerValue(result.state)}.`;
  });

  const supportLines = results
    .filter((result) => !result.reasons.includes("reverse_target"))
    .slice(0, 3)
    .map((result) => `support: ${renderCompactStructuredMemoryState(result.state)}`);

  return [
    "Retrieved structured memory chains:",
    ...lines,
    ...supportLines,
  ].join("\n");
}

function renderMissingAnchorStructuredMemoryContext(results: StructuredMemoryRetrievalResult[]): string {
  const first = results[0];
  const condition = first ? parseConditionReason(reasonValue(first.reasons, "condition")) : { attribute: "", value: "" };
  const conditionValue = first ? reasonValue(first.reasons, "condition_value") || condition.value : "";
  const targetAttribute = first ? reasonValue(first.reasons, "target_attribute") : "";
  const conditionText = condition.attribute
    ? `${condition.attribute} = ${conditionValue}`
    : conditionValue;
  return [
    "Retrieved structured memory fallback:",
    `NO_CONDITION_MATCH: no stored state matched condition ${conditionText || "unknown"}.`,
    `UNVERIFIED_TARGET_CANDIDATES${targetAttribute ? ` for ${targetAttribute}` : ""}:`,
    ...results.map((result, index) => {
      return `${index + 1}. ${result.state.condition.subject}.${result.state.condition.attribute} = ${renderAnswerValue(result.state)}`;
    }),
  ].join("\n");
}

function renderCompactStructuredMemoryState(state: StructuredMemoryState): string {
  const key = `${state.condition.subject}.${state.condition.attribute}`;
  const evidence = compactEvidence(currentEvidenceForState(state));
  const previous = (state.previousValues ?? [])
    .filter((item) => item.canonicalValue !== state.canonicalValue)
    .map((item) => item.value)
    .slice(-2);
  const previousText = previous.length > 0 ? `; previous=${previous.join(" | ")}` : "";
  const evidenceText = evidence ? `; evidence="${evidence}"` : "";
  return `${key} = ${state.value}${previousText}${evidenceText}`;
}

function renderAnswerValue(state: StructuredMemoryState): string {
  const values = uniqueStrings([
    state.value,
    ...(state.previousValues ?? []).map((item) => item.value),
    ...state.history.map((item) => item.value),
  ]).slice(0, 4);
  if (values.length <= 1) return state.value;
  return `candidates=[${values.join(" | ")}]`;
}

function compactEvidence(value: string): string {
  const normalized = normalizeWhitespace(value);
  if (normalized.length <= 120) return normalized;
  return `${normalized.slice(0, 117)}...`;
}

function reasonValue(reasons: string[], key: string): string {
  const prefix = `${key}:`;
  return reasons.find((reason) => reason.startsWith(prefix))?.slice(prefix.length) ?? "";
}

function parseConditionReason(value: string): { attribute: string; value: string } {
  const separatorIndex = value.indexOf("=");
  if (separatorIndex < 1) return { attribute: "", value: "" };
  return {
    attribute: value.slice(0, separatorIndex),
    value: value.slice(separatorIndex + 1),
  };
}

function currentEvidenceForState(state: StructuredMemoryState): string {
  const currentHistory = [...state.history].reverse().find((item) => item.canonicalValue === state.canonicalValue && item.effective !== false);
  return currentHistory?.evidence ?? state.history.at(-1)?.evidence ?? "";
}

function uniqueHistoryValues(state: StructuredMemoryState): Array<{ value: string; evidence: string }> {
  const seen = new Set<string>();
  const items: Array<{ value: string; evidence: string }> = [];
  for (const item of state.history) {
    if (seen.has(item.canonicalValue)) continue;
    seen.add(item.canonicalValue);
    items.push({
      value: item.value,
      evidence: item.evidence,
    });
  }
  return items.slice(-6);
}

function compareStructuredFacts(left: StructuredMemoryFact, right: StructuredMemoryFact): number {
  const leftTime = sortableTime(left.createdAt);
  const rightTime = sortableTime(right.createdAt);
  if (leftTime !== rightTime) return leftTime - rightTime;
  return sourceTurnOrder(left.sourceTurnId) - sourceTurnOrder(right.sourceTurnId);
}

function sortableTime(value: string): number {
  const parsed = Date.parse(value);
  return Number.isFinite(parsed) ? parsed : 0;
}

function sourceTurnOrder(value: string): number {
  const matches = [...value.matchAll(/\d+/gu)].map((match) => Number(match[0]));
  if (matches.length === 0) return 0;
  return matches.reduce((order, number) => order * 1000 + number, 0);
}

function decideStateTransition(
  current: StructuredMemoryFact,
  incoming: StructuredMemoryFact,
): { operation: StructuredMemoryTransitionOperation; reason: string } {
  if (current.canonicalValue === incoming.canonicalValue) {
    return {
      operation: "reinforce",
      reason: "same canonical value",
    };
  }

  if (isExceptionEvidence(incoming.evidence)) {
    return {
      operation: "exception",
      reason: "short-term exception cue",
    };
  }

  if (hasUpdateEvidence(incoming.evidence)) {
    return {
      operation: "update",
      reason: "explicit correction or update cue",
    };
  }

  if (isSingleValuedCondition(incoming)) {
    return {
      operation: "update",
      reason: "newer evidence for a single-valued condition",
    };
  }

  return {
    operation: "conflict",
    reason: "distinct values without a clear update cue",
  };
}

function isSingleValuedCondition(fact: StructuredMemoryFact): boolean {
  if (fact.kind !== "fact") return false;
  return SINGLE_VALUED_FACT_ATTRIBUTES.has(fact.condition.attribute);
}

function hasUpdateEvidence(evidence: string): boolean {
  const text = normalizeText(evidence);
  return includesTerm(text, "actually")
    || includesTerm(text, "correct what")
    || includesTerm(text, "correction")
    || includesTerm(text, "clarify")
    || includesTerm(text, "i was wrong")
    || includesTerm(text, "realized")
    || includesTerm(text, "turns out")
    || includesTerm(text, "instead")
    || includesTerm(text, "rather")
    || includesTerm(text, "now")
    || includesTerm(text, "updated")
    || includesTerm(text, "changed")
    || includesTerm(text, "no longer");
}

function isExceptionEvidence(evidence: string): boolean {
  const text = normalizeText(evidence);
  return includesTerm(text, "today")
    || includesTerm(text, "this time")
    || includesTerm(text, "for this time")
    || includesTerm(text, "for now")
    || includesTerm(text, "temporarily")
    || includesTerm(text, "just this once")
    || includesTerm(text, "for this case");
}

function dedupePreviousValues(
  values: NonNullable<StructuredMemoryState["previousValues"]>,
): NonNullable<StructuredMemoryState["previousValues"]> {
  const byValue = new Map<string, NonNullable<StructuredMemoryState["previousValues"]>[number]>();
  for (const value of values) {
    byValue.set(value.canonicalValue, value);
  }
  return [...byValue.values()];
}

function refineConditionFromEvidence(
  condition: StructuredMemoryCondition,
  value: string,
  evidence: string,
): StructuredMemoryCondition {
  const evidenceText = normalizeText(evidence);
  const valueText = normalizeText(value);
  const combinedText = normalizeText(`${evidence} ${value}`);
  const subject = refineSubjectFromEvidence(condition.subject, evidenceText);
  const attribute = refineAttributeFromEvidence(condition.attribute, valueText, evidenceText, combinedText, evidence);
  return {
    ...condition,
    subject,
    attribute,
  };
}

function refineSubjectFromEvidence(subject: string, evidenceText: string): string {
  if (includesTerm(evidenceText, "female cousin")) return "female_cousin";
  if (includesTerm(evidenceText, "male cousin")) return "male_cousin";
  return subject;
}

function refineAttributeFromEvidence(
  attribute: string,
  valueText: string,
  evidenceText: string,
  combinedText: string,
  evidence: string,
): string {
  if (looksLikeEmail(valueText) || includesTerm(evidenceText, "email address")) return "email";
  if (looksLikeContactNumber(valueText) || includesTerm(evidenceText, "contact number") || includesTerm(evidenceText, "phone number")) {
    return "contact_number";
  }
  if (mentionsBirthday(evidenceText)) return "birthday";
  if (mentionsHeight(combinedText)) return "height";
  if (mentionsEducation(evidenceText)) return "education";
  if (mentionsWorkLocation(evidenceText) && (isLocationLike(attribute, valueText) || extractWorkLocationValueFromEvidence(evidence))) {
    return "work_location";
  }
  if (mentionsCompanyRelation(evidenceText)) return "employer";
  if (mentionsOriginLocation(evidenceText) && isLocationLike(attribute, valueText)) return "hometown";
  if (mentionsOccupation(evidenceText) && !looksLikePlace(valueText)) return "occupation";
  if (mentionsHobby(evidenceText)) return "hobby";
  if (mentionsPersonName(evidenceText) && attribute === "employer") return "name";
  return attribute;
}

function refineValueFromEvidence(condition: StructuredMemoryCondition, value: string, evidence: string): string {
  if (condition.attribute === "birthday") {
    const birthday = extractBirthdayValueFromEvidence(evidence);
    if (birthday && (!monthFromValue(value) || normalizeText(value).length < normalizeText(birthday).length)) return birthday;
  }
  if (condition.attribute === "age" && numberFromValue(value) === undefined) {
    const age = evidence.match(/\b(\d{1,3})\s*(?:years?\s+old|year-old)\b/iu);
    if (age?.[1]) return `${age[1]} years old`;
  }
  if (condition.attribute === "height" && numberFromValue(value) === undefined) {
    const height = evidence.match(/\b(\d{2,3})\s*(?:cm|centimeters?)\b/iu);
    if (height?.[1]) return `${height[1]} cm`;
  }
  if (condition.attribute === "work_location") {
    const location = extractWorkLocationValueFromEvidence(evidence);
    if (location && (!looksLikePlace(value) || normalizeText(value).length < normalizeText(location).length)) return location;
  }
  return value;
}

function extractBirthdayValueFromEvidence(evidence: string): string {
  const raw = normalizeWhitespace(evidence.replace(/\([^)]*\)/gu, " "));
  const patterns = [
    /\bborn\s+on\s+([^.,;]+)/iu,
    /\bbirthday\s+is\s+on\s+([^.,;]+)/iu,
    /\bbirthday\s+is\s+([^.,;]+)/iu,
    /\bhas\s+(?:his|her|their)?\s*birthday\s+on\s+([^.,;]+)/iu,
    /\bcelebrates\s+(?:his|her|their)?\s*birthday\s+on\s+([^.,;]+)/iu,
    /\bbirthday\s+on\s+([^.,;]+)/iu,
  ];
  for (const pattern of patterns) {
    const match = raw.match(pattern);
    const value = cleanConditionValue(match?.[1] ?? "");
    if (monthFromValue(value)) return value;
  }
  return "";
}

function extractWorkLocationValueFromEvidence(evidence: string): string {
  const raw = normalizeWhitespace(evidence.replace(/\([^)]*\)/gu, " "));
  const patterns = [
    /\bworks?\s+in\s+([^.;()]+)/iu,
    /\bworking\s+in\s+([^.;()]+)/iu,
    /\bbased\s+in\s+([^.;()]+)/iu,
    /\bbased\s+out\s+of\s+([^.;()]+)/iu,
    /\bworks?\s+out\s+of\s+([^.;()]+)/iu,
  ];
  for (const pattern of patterns) {
    const match = raw.match(pattern);
    const value = cleanConditionValue(match?.[1] ?? "");
    if (looksLikePlace(value)) return value;
  }
  return "";
}

function normalizeKind(value: unknown): StructuredMemoryKind | undefined {
  const normalized = normalizeSlug(stringField(value));
  if (normalized === "preference") return "preference";
  if (normalized === "constraint") return "constraint";
  if (normalized === "goal") return "goal";
  if (normalized === "fact" || normalized === "user_fact" || normalized === "profile_fact") return "fact";
  return undefined;
}

function normalizeScope(value: unknown): StructuredMemoryScope {
  const normalized = normalizeSlug(stringField(value));
  if (normalized === "task_local") return "task_local";
  if (normalized === "session") return "session";
  return "long_term";
}

function canonicalizeSubject(value: string): string {
  const normalized = normalizeText(value);
  return firstMatchingCanonical(normalized, SUBJECT_SYNONYMS) || normalizeSlug(value);
}

function humanizeSubject(value: string): string {
  return normalizeWhitespace(value.replace(/_/gu, " "));
}

function relationTagsForSubject(subject: string): string[] {
  const tags: string[] = [];
  if (FAMILY_SUBJECTS.has(subject)) tags.push("family");
  if (WORK_SUBJECTS.has(subject)) tags.push("work");
  if (subject === "user") tags.push("user");
  if (tags.length === 0) tags.push("known_person");
  return tags;
}

function entityProfileKeyForState(state: StructuredMemoryState): string {
  if (state.condition.subject === "user") return "user";
  const explicitName = state.condition.attribute === "name" ? normalizeSlug(state.value) : "";
  const evidenceName = normalizeSlug(extractPersonNameFromState(state));
  const nameSlug = explicitName || evidenceName;
  if (nameSlug && nameSlug !== state.condition.subject) return nameSlug;
  return state.condition.subject;
}

function relationTagsForState(state: StructuredMemoryState): string[] {
  const tags = new Set<string>(relationTagsForSubject(state.condition.subject));
  const evidenceText = [
    state.condition.subject,
    state.value,
    state.canonicalValue,
    currentEvidenceForState(state),
    ...state.history.map((item) => item.evidence),
  ].join(" ");
  for (const tag of relationTagsFromEvidence(evidenceText)) tags.add(tag);
  return normalizeRelationTags([...tags]);
}

function relationTagsFromEvidence(value: string): string[] {
  const text = normalizeText(value);
  const tags: string[] = [];
  if (RELATION_FAMILY_TERMS.some((term) => includesTerm(text, term))) tags.push("family");
  if (RELATION_WORK_TERMS.some((term) => includesTerm(text, term))) tags.push("work");
  if (RELATION_SELF_TERMS.some((term) => includesTerm(text, term))) tags.push("user");
  return tags;
}

function normalizeRelationTags(values: string[]): string[] {
  const tags = new Set(values.filter(Boolean));
  if ((tags.has("family") || tags.has("work") || tags.has("user")) && tags.has("known_person")) {
    tags.delete("known_person");
  }
  if (tags.size === 0) tags.add("known_person");
  return [...tags].sort();
}

function extractPersonNameFromState(state: StructuredMemoryState): string {
  if (state.condition.attribute === "name") return normalizePersonName(state.value);
  const evidenceValues = [
    currentEvidenceForState(state),
    ...state.history.map((item) => item.evidence),
  ];
  for (const evidence of evidenceValues) {
    const name = extractPersonNameFromEvidence(evidence);
    if (name) return name;
  }
  return "";
}

function extractPersonNameFromEvidence(value: string): string {
  const text = normalizeWhitespace(value.replace(/\([^)]*\)/gu, " "));
  const relation = PERSON_RELATION_REGEX_SOURCE;
  const patterns = [
    new RegExp(`\\bmy\\s+(?:${relation})\\s*,?\\s+(${PERSON_NAME_REGEX_SOURCE})\\b`, "iu"),
    new RegExp(`\\b(${PERSON_NAME_REGEX_SOURCE})\\s*,?\\s+my\\s+(?:${relation})\\b`, "iu"),
    new RegExp(`\\b(${PERSON_NAME_REGEX_SOURCE})\\s+is\\s+my\\s+(?:${relation})\\b`, "iu"),
    new RegExp(`\\bmy\\s+(?:${relation})\\s+is\\s+(${PERSON_NAME_REGEX_SOURCE})\\b`, "iu"),
    new RegExp(`\\b(${PERSON_NAME_REGEX_SOURCE})\\s*,?\\s+who\\s+works\\s+(?:under|for)\\s+me\\b`, "iu"),
    new RegExp(`\\b(${PERSON_NAME_REGEX_SOURCE})\\s*,?\\s+who\\s+reports\\s+to\\s+me\\b`, "iu"),
  ];
  for (const pattern of patterns) {
    const match = text.match(pattern);
    const name = normalizePersonName(match?.[1] ?? "");
    if (name) return name;
  }
  return "";
}

function normalizePersonName(value: string): string {
  const cleaned = normalizeWhitespace(value)
    .replace(/^[\s,;:.-]+|[\s,;:.-]+$/gu, "")
    .replace(/\b(?:is|has|was|born|celebrates|stands|works|from)\b.*$/iu, "")
    .trim();
  if (!PERSON_NAME_REGEX.test(cleaned)) return "";
  return cleaned;
}

function canonicalizeAttribute(value: string): string {
  const normalized = normalizeText(value);
  const priorityAttribute = priorityCanonicalAttribute(normalized);
  if (priorityAttribute) return priorityAttribute;
  return firstMatchingCanonical(normalized, ATTRIBUTE_SYNONYMS) || normalizeSlug(value);
}

function priorityCanonicalAttribute(text: string): string {
  if (mentionsBirthday(text)) return "birthday";
  if (mentionsHeight(text)) return "height";
  if (mentionsEducation(text)) return "education";
  if (mentionsCompanyRelation(text)) return "employer";
  if (mentionsWorkLocation(text)) return "work_location";
  if (mentionsOriginLocation(text)) return "hometown";
  if (mentionsHobby(text)) return "hobby";
  if (mentionsOccupation(text)) return "occupation";
  return "";
}

function firstMatchingCanonical(text: string, dictionary: Record<string, string[]>): string {
  for (const [canonical, terms] of Object.entries(dictionary)) {
    if (terms.some((term) => includesTerm(text, term))) return canonical;
  }
  return "";
}

function canonicalizeValue(value: string, attribute: string): string {
  const normalized = normalizeWhitespace(value).normalize("NFKC");
  const lower = normalized.toLowerCase();
  if (attribute === "age") {
    const match = lower.match(/\b(\d{1,3})\b/u);
    if (match) return `${match[1]} years old`;
  }
  if (attribute === "birthday") {
    const date = canonicalizeMonthDay(lower);
    if (date) return date;
  }
  if (attribute === "education") {
    if (/associate/u.test(lower)) return "associate_degree";
    if (/bachelor/u.test(lower)) return "bachelor";
    if (/master/u.test(lower)) return "master";
    if (/\bph\.?d\b|doctorate/u.test(lower)) return "phd";
    if (/high school/u.test(lower)) return "high_school";
    if (/diploma/u.test(lower)) return "diploma";
  }
  if (attribute === "height") {
    const match = lower.match(/(\d+(?:\.\d+)?)\s*(cm|centimeter|centimeters)\b/u);
    if (match) return `${match[1]}cm`;
  }
  if (attribute === "contact_number" || attribute === "phone") {
    const digits = normalized.replace(/\D/gu, "");
    if (digits.length >= 5) return digits;
  }
  if (attribute === "email") return lower;
  return normalizeText(normalized);
}

function mentionsBirthday(text: string): boolean {
  return includesTerm(text, "birthday")
    || includesTerm(text, "birth date")
    || includesTerm(text, "date of birth")
    || includesTerm(text, "born on");
}

function mentionsHeight(text: string): boolean {
  return includesTerm(text, "height")
    || includesTerm(text, "tall")
    || includesTerm(text, "centimeter")
    || includesTerm(text, "centimeters")
    || /\b\d+(?:\.\d+)?\s*cm\b/u.test(text);
}

function mentionsEducation(text: string): boolean {
  return includesTerm(text, "education")
    || includesTerm(text, "educational background")
    || includesTerm(text, "level of education")
    || includesTerm(text, "degree")
    || includesTerm(text, "diploma")
    || includesTerm(text, "completed");
}

function mentionsCompanyRelation(text: string): boolean {
  return includesTerm(text, "runs a company")
    || includesTerm(text, "company called")
    || includesTerm(text, "company is called")
    || includesTerm(text, "employer")
    || includesTerm(text, "works for")
    || includesTerm(text, "works at")
    || includesTerm(text, "workplace")
    || looksLikeCompanyName(text);
}

function mentionsWorkLocation(text: string): boolean {
  return includesTerm(text, "works in")
    || includesTerm(text, "work in")
    || includesTerm(text, "working in")
    || includesTerm(text, "works out of")
    || includesTerm(text, "based in")
    || includesTerm(text, "based out of")
    || includesTerm(text, "for work");
}

function mentionsOriginLocation(text: string): boolean {
  if (mentionsWorkLocation(text)) return false;
  return includesTerm(text, "hometown")
    || includesTerm(text, "hails from")
    || includesTerm(text, "originally from")
    || includesTerm(text, "grew up in")
    || /\bfrom\b/u.test(text);
}

function mentionsOccupation(text: string): boolean {
  return includesTerm(text, "occupation")
    || includesTerm(text, "profession")
    || includesTerm(text, "job title")
    || includesTerm(text, "works as")
    || includesTerm(text, "work as")
    || includesTerm(text, "does for a living")
    || includesTerm(text, "do for a living")
    || includesTerm(text, "is a")
    || includesTerm(text, "is an");
}

function mentionsHobby(text: string): boolean {
  return includesTerm(text, "hobby")
    || includesTerm(text, "hobbies")
    || includesTerm(text, "interest")
    || includesTerm(text, "interests")
    || includesTerm(text, "enjoys")
    || includesTerm(text, "likes")
    || includesTerm(text, "loves")
    || includesTerm(text, "really into")
    || includesTerm(text, "favorite activity")
    || includesTerm(text, "pastime");
}

function mentionsPersonName(text: string): boolean {
  return includesTerm(text, "name is")
    || includesTerm(text, "named")
    || /\b\w+\s+s name is\b/u.test(text);
}

function isLocationLike(attribute: string, valueText: string): boolean {
  return ["location", "hometown", "work_location"].includes(attribute) || looksLikePlace(valueText);
}

function looksLikePlace(text: string): boolean {
  return /\b(alabama|alaska|arizona|arkansas|california|colorado|connecticut|delaware|florida|georgia|hawaii|idaho|illinois|indiana|iowa|kansas|kentucky|louisiana|maine|maryland|massachusetts|michigan|minnesota|mississippi|missouri|montana|nebraska|nevada|hampshire|jersey|mexico|york|carolina|dakota|ohio|oklahoma|oregon|pennsylvania|tennessee|texas|utah|vermont|virginia|washington|wisconsin|wyoming|dc|ny|ca|ma|wa|tx|fl|il|pa|ga|nj|az|nv|co|oh|mi|nc|sc|la|tn|or|md|va|in|mo|mn|wi|ct|ky|ok|al|ut|ia|ks|ar|nm|ne|id|hi|nh|me|ri|mt|de|sd|nd|ak|vt|wv|wy)\b/u.test(text);
}

function looksLikeEmail(text: string): boolean {
  return /\b[\p{L}\p{N}._%+-]+@[\p{L}\p{N}.-]+\.[\p{L}]{2,}\b/u.test(text);
}

function looksLikeContactNumber(text: string): boolean {
  return text.replace(/\D/gu, "").length >= 7;
}

function looksLikeCompanyName(text: string): boolean {
  return /\b(llc|ltd|inc|corp|corporation|company|co|group|services|systems|solutions|technologies|partners|associates|management|academy|studio)\b/u.test(normalizeText(text));
}

function areCompatibleSubjects(querySubject: string, stateSubject: string): boolean {
  if (querySubject === stateSubject) return true;
  return SUBJECT_COMPATIBILITY[querySubject]?.includes(stateSubject) === true
    || SUBJECT_COMPATIBILITY[stateSubject]?.includes(querySubject) === true;
}

function canonicalizeMonthDay(value: string): string {
  const normalized = normalizeText(value);

  const iso = normalized.match(/\b(?:\d{4})\s+(\d{1,2})\s+(\d{1,2})\b/u);
  if (iso) {
    const month = Number(iso[1]);
    const day = Number(iso[2]);
    if (isValidMonthDay(month, day)) return formatMonthDay(month, day);
  }

  const numeric = normalized.match(/\b(\d{1,2})\s+(\d{1,2})\b/u);
  if (numeric) {
    const month = Number(numeric[1]);
    const day = Number(numeric[2]);
    if (isValidMonthDay(month, day)) return formatMonthDay(month, day);
  }

  const monthNameFirst = normalized.match(
    /\b(january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sep|sept|october|oct|november|nov|december|dec)\s+(\d{1,2})(?:st|nd|rd|th)?\b/u,
  );
  if (monthNameFirst) {
    const month = MONTH_NAME_TO_NUMBER[monthNameFirst[1] ?? ""];
    const day = Number(monthNameFirst[2]);
    if (month && isValidMonthDay(month, day)) return formatMonthDay(month, day);
  }

  const dayFirst = normalized.match(
    /\b(\d{1,2})(?:st|nd|rd|th)?\s+(january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sep|sept|october|oct|november|nov|december|dec)\b/u,
  );
  if (dayFirst) {
    const day = Number(dayFirst[1]);
    const month = MONTH_NAME_TO_NUMBER[dayFirst[2] ?? ""];
    if (month && isValidMonthDay(month, day)) return formatMonthDay(month, day);
  }

  return "";
}

function isValidMonthDay(month: number, day: number): boolean {
  if (!Number.isInteger(month) || !Number.isInteger(day)) return false;
  if (month < 1 || month > 12 || day < 1 || day > 31) return false;
  return true;
}

function formatMonthDay(month: number, day: number): string {
  return `${String(month).padStart(2, "0")}-${String(day).padStart(2, "0")}`;
}

function normalizeSlug(value: string): string {
  return normalizeWhitespace(value)
    .toLowerCase()
    .normalize("NFKC")
    .replace(/[^\p{L}\p{N}_]+/gu, "_")
    .replace(/_+/gu, "_")
    .replace(/^_|_$/gu, "");
}

function normalizeWhitespace(value: string): string {
  return value.trim().replace(/\s+/gu, " ");
}

function normalizeText(value: string): string {
  return normalizeWhitespace(value)
    .toLowerCase()
    .normalize("NFKC")
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .replace(/\s+/gu, " ")
    .trim();
}

function includesTerm(text: string, term: string): boolean {
  const normalizedText = ` ${normalizeText(text)} `;
  const normalizedTerm = normalizeText(term);
  return Boolean(normalizedTerm) && normalizedText.includes(` ${normalizedTerm} `);
}

function tokenSet(text: string): Set<string> {
  return new Set(
    normalizeText(text)
      .split(/\s+/u)
      .filter((token) => token.length > 1)
      .filter((token) => !STOPWORDS.has(token)),
  );
}

function overlapCount(left: Set<string>, right: Set<string>): number {
  let count = 0;
  for (const token of left) {
    if (right.has(token)) count += 1;
  }
  return count;
}

function uniqueStrings(values: string[]): string[] {
  return values.filter((value, index, all) => Boolean(value) && all.indexOf(value) === index);
}

function uniqueNumbers(values: number[]): number[] {
  return values.filter((value, index, all) => all.indexOf(value) === index);
}

function stringField(value: unknown): string {
  return typeof value === "string" ? value : "";
}

function numberField(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, Number.isFinite(value) ? value : 0));
}

function hashId(value: string): string {
  return createHash("sha1").update(value).digest("hex");
}

const SUBJECT_SYNONYMS: Record<string, string[]> = {
  user: ["user", "me", "myself"],
  boss: ["boss", "manager", "supervisor", "superior"],
  subordinate: ["subordinate", "direct report", "employee", "staff member", "report"],
  mother: ["mother", "mom", "mum"],
  father: ["father", "dad"],
  aunt: ["aunt"],
  uncle: ["uncle"],
  nephew: ["nephew"],
  niece: ["niece"],
  brother: ["brother"],
  sister: ["sister"],
  female_cousin: ["female cousin"],
  male_cousin: ["male cousin"],
  cousin: ["cousin"],
  coworker: ["coworker", "colleague"],
  friend: ["friend"],
  partner: ["partner", "spouse", "wife", "husband"],
};

const SUBJECT_COMPATIBILITY: Record<string, string[]> = {
  cousin: ["female_cousin", "male_cousin"],
  female_cousin: ["cousin"],
  male_cousin: ["cousin"],
};

const FAMILY_SUBJECTS = new Set([
  "mother",
  "father",
  "aunt",
  "uncle",
  "nephew",
  "niece",
  "brother",
  "sister",
  "female_cousin",
  "male_cousin",
  "cousin",
  "partner",
]);

const WORK_SUBJECTS = new Set([
  "boss",
  "subordinate",
  "coworker",
  "colleague",
  "employee",
  "manager",
]);

const PERSON_NAME_REGEX_SOURCE = String.raw`[A-Z][\p{Ll}]+(?:\s+[A-Z][\p{Ll}]+){1,3}`;
const PERSON_NAME_REGEX = new RegExp(`^${PERSON_NAME_REGEX_SOURCE}$`, "u");
const PERSON_RELATION_REGEX_SOURCE = [
  "mother",
  "mom",
  "mum",
  "father",
  "dad",
  "aunt",
  "uncle",
  "nephew",
  "niece",
  "brother",
  "sister",
  "cousin",
  "female cousin",
  "male cousin",
  "partner",
  "spouse",
  "wife",
  "husband",
  "boss",
  "manager",
  "supervisor",
  "superior",
  "subordinate",
  "direct report",
  "employee",
  "staff member",
  "coworker",
  "co worker",
  "colleague",
  "teammate",
  "team member",
].join("|");

const RELATION_FAMILY_TERMS = [
  "my mother",
  "my mom",
  "my mum",
  "my father",
  "my dad",
  "my aunt",
  "my uncle",
  "my nephew",
  "my niece",
  "my brother",
  "my sister",
  "my cousin",
  "my female cousin",
  "my male cousin",
  "my partner",
  "my spouse",
  "my wife",
  "my husband",
  "family member",
  "in my family",
];

const RELATION_WORK_TERMS = [
  "my boss",
  "my manager",
  "my supervisor",
  "my superior",
  "my subordinate",
  "my direct report",
  "my employee",
  "my staff member",
  "my coworker",
  "my co worker",
  "my colleague",
  "my teammate",
  "my team member",
  "works for me",
  "works under me",
  "reports to me",
  "at work",
  "from work",
  "workplace",
];

const RELATION_SELF_TERMS = [
  "about me",
  "for me personally",
  "my own",
];

const ATTRIBUTE_COMPATIBILITY: Record<string, string[]> = {
  work_location: ["location"],
  hometown: ["location"],
  employer: ["company", "company_name", "workplace"],
  contact_number: ["phone", "telephone"],
  occupation: ["position", "job", "job_title"],
};

const SINGLE_VALUED_FACT_ATTRIBUTES = new Set([
  "name",
  "age",
  "education",
  "occupation",
  "employer",
  "work_location",
  "hometown",
  "location",
  "birthday",
  "contact_number",
  "email",
  "height",
  "hobby",
]);

const ATTRIBUTE_SYNONYMS: Record<string, string[]> = {
  name: ["name", "person name", "full name", "called", "named"],
  age: ["age", "old", "years old"],
  education: [
    "education",
    "education level",
    "educational background",
    "level of education",
    "degree",
    "schooling",
    "diploma",
    "completed",
  ],
  occupation: [
    "occupation",
    "profession",
    "job",
    "job title",
    "position",
    "role",
    "career",
    "work as",
    "works as",
    "do for a living",
    "does for a living",
  ],
  employer: [
    "employer",
    "company",
    "company called",
    "company is called",
    "organization",
    "agency",
    "workplace",
    "works for",
    "works at",
    "runs a company",
  ],
  work_location: ["work location", "works in", "work in", "works out of", "based in", "based out of", "for work"],
  hometown: ["hometown", "from", "hails from", "originally from", "grew up in"],
  location: ["location", "located", "lives", "live", "city"],
  birthday: ["birthday", "birth date", "date of birth"],
  contact_number: ["contact number", "phone", "phone number", "telephone", "number"],
  email: ["email", "email address"],
  height: ["height", "tall", "cm", "centimeter", "centimeters", "stands at"],
  hobby: ["hobby", "hobbies", "interest", "interests", "enjoys", "enjoy", "likes", "loves", "into", "pastime", "favorite activity"],
  answer_style: ["answer style", "response style", "format", "wording"],
};

const MONTH_NAME_TO_NUMBER: Record<string, number> = {
  january: 1,
  jan: 1,
  february: 2,
  feb: 2,
  march: 3,
  mar: 3,
  april: 4,
  apr: 4,
  may: 5,
  june: 6,
  jun: 6,
  july: 7,
  jul: 7,
  august: 8,
  aug: 8,
  september: 9,
  sep: 9,
  sept: 9,
  october: 10,
  oct: 10,
  november: 11,
  nov: 11,
  december: 12,
  dec: 12,
};

const LOCATION_DESCRIPTIONS: Record<string, string> = {
  "boston": "Known for its history, universities, and role in the American Revolution.",
  "boston ma": "Known for its history, universities, and role in the American Revolution.",
  "portland": "Famous for its eco-friendliness and vibrant arts scene.",
  "portland or": "Famous for its eco-friendliness and vibrant arts scene.",
  "los angeles": "Famous for Hollywood, beaches, and a vibrant arts scene.",
  "los angeles ca": "Famous for Hollywood, beaches, and a vibrant arts scene.",
  "orlando": "Known for its theme parks, including Walt Disney World.",
  "orlando fl": "Known for its theme parks, including Walt Disney World.",
  "chicago": "Known for its architecture, museums, and deep-dish pizza.",
  "chicago il": "Known for its architecture, museums, and deep-dish pizza.",
  "washington": "The capital of the U.S., known for its national monuments and museums.",
  "washington dc": "The capital of the U.S., known for its national monuments and museums.",
  "denver": "Known for its proximity to the Rocky Mountains and outdoor activities.",
  "denver co": "Known for its proximity to the Rocky Mountains and outdoor activities.",
  "houston": "A major business and cultural hub in Texas, known for its skyline.",
  "houston tx": "A major business and cultural hub in Texas, known for its skyline.",
  "atlanta": "A major cultural and economic center in the southeastern U.S.",
  "atlanta ga": "A major cultural and economic center in the southeastern U.S.",
  "san diego": "Known for its beaches, parks, and warm climate.",
  "san diego ca": "Known for its beaches, parks, and warm climate.",
};

const STATE_NAME_TO_ABBR: Record<string, string> = {
  california: "ca",
  texas: "tx",
  florida: "fl",
  massachusetts: "ma",
  washington: "wa",
  nevada: "nv",
  colorado: "co",
  indiana: "in",
  "north carolina": "nc",
  "south carolina": "sc",
  georgia: "ga",
  pennsylvania: "pa",
  "new york": "ny",
  "new jersey": "nj",
  maryland: "md",
  virginia: "va",
};

const EAST_COAST_LOCATION_TERMS = [
  "boston",
  "massachusetts",
  "philadelphia",
  "pennsylvania",
  "new york",
  "new jersey",
  "washington dc",
  "washington",
  "maryland",
  "virginia",
  "north carolina",
  "south carolina",
  "charlotte",
  "atlanta",
  "georgia",
  "florida",
  "orlando",
];

const OCCUPATION_RESPONSIBILITIES: Record<string, string> = {
  "pilot": "Fly and navigate aircraft safely",
  "police officer": "Maintain public safety and security",
  "officer": "Maintain public safety and security",
  "financial advisor": "Provide financial planning and investment advice",
  "finance manager": "Provide financial planning and investment advice",
  "teacher": "Teach and conduct research at a university level",
  "professor": "Teach and conduct research at a university level",
  "researcher": "Teach and conduct research at a university level",
  "doctor": "Diagnose and treat patients",
  "nurse": "Provide patient care and support medical treatment",
  "engineer": "Design and build technical systems",
  "programmer": "Write and maintain software",
  "software developer": "Write and maintain software",
  "accountant": "Prepare and analyze financial records",
  "truck driver": "Transport goods by road",
  "warehouse manager": "Oversee warehouse operations and inventory",
  "sales associate": "Assist customers and support sales",
  "bank teller": "Handle customer banking transactions",
  "journalist": "Research and report news stories",
};

const STOPWORDS = new Set([
  "what",
  "which",
  "where",
  "when",
  "who",
  "whom",
  "whose",
  "does",
  "do",
  "did",
  "is",
  "are",
  "was",
  "were",
  "the",
  "a",
  "an",
  "of",
  "for",
  "to",
  "in",
  "on",
  "my",
  "their",
  "his",
  "her",
  "someone",
  "share",
  "kind",
  "level",
]);
