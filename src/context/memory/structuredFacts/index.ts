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
    validFrom?: string;
    validTo?: string;
    replacedAt: string;
  }>;
  exceptions?: Array<{
    value: string;
    canonicalValue: string;
    evidence: string;
    sourceTurnId: string;
    scope: StructuredMemoryScope;
    context?: string;
    validFrom: string;
    validTo?: string;
    confidence: number;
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
    sourceRole?: string;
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
  sourceTurnId: string;
  stateKey: string;
  confidence: number;
  lastSeenAt: string;
  countable: boolean;
  countableReason: string;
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

export type EvidenceAwareStateRebuildOptions = {
  sourceTimestamps?: Record<string, string>;
  preserveFullHistory?: boolean;
};

export type EvidenceAwareStateRebuildResult = {
  facts: StructuredMemoryFact[];
  states: StructuredMemoryState[];
  diagnostics: {
    sourceFactCount: number;
    derivedTemporalFactCount: number;
    stateCount: number;
    conflictedStateCount: number;
    transitionCounts: Record<StructuredMemoryTransitionOperation, number>;
  };
};

export type StructuredMemoryConditionPredicate = {
  attribute: string;
  value: string;
  canonicalValue: string;
  tokens: Set<string>;
};

export type StructuredMemoryQuery = {
  rawText?: string;
  subject?: string;
  attribute?: string;
  tokens: Set<string>;
  condition?: StructuredMemoryConditionPredicate;
  temporal?: {
    relation: "previous" | "before" | "at";
    timestamp?: string;
  };
};

export type StructuredMemoryQueryOperation =
  | "direct_lookup"
  | "reverse_lookup"
  | "compare"
  | "aggregate"
  | "transform"
  | "recommendation"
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
      | "digit_sum"
      | "value_description"
      | "responsibility"
      | "date_season"
      | "unknown";
    sourceAttribute?: string;
    digitCount?: number;
  };
  recommendation?: {
    domains: Array<"movie" | "book" | "food">;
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
  aggregateAudit?: StructuredAggregateExecutionAudit;
};

export type StructuredAggregateExecutionAudit = {
  filters: string[];
  totalProfiles: number;
  countableProfiles: number;
  matchedProfiles: number;
  excludedProfiles: number;
  matched: StructuredAggregateProfileAuditRow[];
  excludedSample: StructuredAggregateProfileAuditRow[];
};

export type StructuredAggregateProfileAuditRow = {
  entityId: string;
  displayName: string;
  subject: string;
  relationTags: string[];
  matchedFields: Array<{
    attribute: string;
    value: string;
    canonicalValue: string;
    stateKey: string;
    sourceTurnId: string;
    confidence: number;
    evidence: string;
  }>;
  reason: string;
};

export type StructuredMemoryRetrievalResult = {
  state: StructuredMemoryState;
  score: number;
  reasons: string[];
};

export type StructuredReflectiveEvidence = {
  factId: string;
  sourceTurnId: string;
  sourceRole: string;
  subject: string;
  attribute: string;
  context?: string;
  value: string;
  evidence: string;
  score: number;
  reasons: string[];
};

export type StructuredReflectiveEvidenceBundle = {
  domain: NonNullable<StructuredMemoryQueryPlan["abstraction"]>["domain"];
  output: NonNullable<StructuredMemoryQueryPlan["abstraction"]>["output"];
  evidence: StructuredReflectiveEvidence[];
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

/**
 * Build an interface-compatible flat-memory view for ablation experiments.
 * The original facts are not mutated or persisted.
 */
export function removeStructuredMemoryConditionalRepresentation(
  facts: StructuredMemoryFact[],
): StructuredMemoryFact[] {
  return facts.map((fact) => {
    const flatValue = [
      `subject=${fact.condition.subject}`,
      `attribute=${fact.condition.attribute}`,
      ...(fact.condition.context ? [`context=${fact.condition.context}`] : []),
      `value=${fact.value}`,
    ].join("; ");
    const condition: StructuredMemoryCondition = {
      subject: "memory",
      attribute: "fact",
      scope: "long_term",
    };
    return {
      ...fact,
      condition,
      value: flatValue,
      canonicalValue: normalizeText(flatValue),
      stateKey: `flat::${fact.factId}`,
    };
  });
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

/**
 * Rebuild states from persisted facts without another extraction call.
 * This keeps the legacy builder unchanged and is intended for offline validation
 * before the policy is enabled in the online write path.
 */
export function rebuildEvidenceAwareStructuredMemoryStates(
  sourceFacts: StructuredMemoryFact[],
  options: EvidenceAwareStateRebuildOptions = {},
): EvidenceAwareStateRebuildResult {
  const derivedTemporalFacts = deriveTemporalFacts(sourceFacts, options.sourceTimestamps ?? {});
  const facts = [...sourceFacts, ...derivedTemporalFacts];
  const groups = new Map<string, StructuredMemoryFact[]>();
  for (const fact of facts) {
    const stateKey = evidenceAwareStateKey(fact);
    const group = groups.get(stateKey) ?? [];
    group.push(fact);
    groups.set(stateKey, group);
  }

  const states = [...groups.entries()]
    .map(([stateKey, group]) => resolveStructuredMemoryState(stateKey, group, {
      equivalentValues: lexicallyEquivalentStateValues,
      historyLimit: options.preserveFullHistory ? Number.POSITIVE_INFINITY : 40,
      previousValueLimit: options.preserveFullHistory ? Number.POSITIVE_INFINITY : 20,
      transitionLimit: options.preserveFullHistory ? Number.POSITIVE_INFINITY : 40,
    }))
    .sort((a, b) => {
      if (a.condition.subject !== b.condition.subject) return a.condition.subject.localeCompare(b.condition.subject);
      if (a.condition.attribute !== b.condition.attribute) return a.condition.attribute.localeCompare(b.condition.attribute);
      return Date.parse(b.lastSeenAt) - Date.parse(a.lastSeenAt);
    });

  const transitionCounts: Record<StructuredMemoryTransitionOperation, number> = {
    create: 0,
    reinforce: 0,
    update: 0,
    exception: 0,
    conflict: 0,
  };
  for (const state of states) {
    for (const transition of state.transitions ?? []) transitionCounts[transition.operation] += 1;
  }
  return {
    facts,
    states,
    diagnostics: {
      sourceFactCount: sourceFacts.length,
      derivedTemporalFactCount: derivedTemporalFacts.length,
      stateCount: states.length,
      conflictedStateCount: states.filter((state) => state.status === "conflicted").length,
      transitionCounts,
    },
  };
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
      const currentHistory = currentHistoryForState(state);
      const countability = countabilityForStateField(state);
      const field: StructuredEntityProfileField = {
        attribute: state.condition.attribute,
        value: state.value,
        canonicalValue: state.canonicalValue,
        evidence: currentHistory?.evidence ?? "",
        sourceTurnId: currentHistory?.sourceTurnId ?? "",
        stateKey: state.stateKey,
        confidence: state.confidence,
        lastSeenAt: state.lastSeenAt,
        countable: countability.countable,
        countableReason: countability.reason,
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
  options: {
    equivalentValues?: (left: StructuredMemoryFact, right: StructuredMemoryFact) => boolean;
    historyLimit?: number;
    previousValueLimit?: number;
    transitionLimit?: number;
  } = {},
): StructuredMemoryState {
  const ordered = [...group].sort(compareStructuredFacts);
  const first = ordered[0]!;
  let current = first;
  let currentValidFrom = first.createdAt;
  let status: StructuredMemoryState["status"] = first.confidence >= 0.5 ? "active" : "pending";
  const activeFactIds = new Set<string>([first.factId]);
  const previousValues: NonNullable<StructuredMemoryState["previousValues"]> = [];
  const exceptions: NonNullable<StructuredMemoryState["exceptions"]> = [];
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
    const decision = decideStateTransition(current, incoming, options.equivalentValues);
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
      exceptions.push({
        value: incoming.value,
        canonicalValue: incoming.canonicalValue,
        evidence: incoming.evidence,
        sourceTurnId: incoming.sourceTurnId,
        scope: incoming.condition.scope,
        ...(inferScopedExceptionContext(incoming.evidence) ?? incoming.condition.context
          ? { context: inferScopedExceptionContext(incoming.evidence) ?? incoming.condition.context }
          : {}),
        validFrom: incoming.createdAt,
        confidence: incoming.confidence,
      });
      effectiveByFactId.set(incoming.factId, true);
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
        validFrom: currentValidFrom,
        validTo: incoming.createdAt,
        replacedAt: incoming.createdAt,
      });
      activeFactIds.clear();
      activeFactIds.add(incoming.factId);
      effectiveByFactId.set(incoming.factId, true);
      current = incoming;
      currentValidFrom = incoming.createdAt;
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
    ...(previousValues.length > 0
      ? { previousValues: takeLast(dedupePreviousValues(previousValues), options.previousValueLimit ?? 10) }
      : {}),
    ...(exceptions.length > 0
      ? { exceptions: takeLast(exceptions, options.historyLimit ?? 20) }
      : {}),
    transitions: takeLast(transitions, options.transitionLimit ?? 20),
    history: takeLast(ordered, options.historyLimit ?? 20).map((fact) => ({
      value: fact.value,
      canonicalValue: fact.canonicalValue,
      evidence: fact.evidence,
      sourceTurnId: fact.sourceTurnId,
      sourceRole: fact.sourceRole,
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
  const temporal = inferStructuredMemoryTemporalQuery(text);
  return {
    rawText: normalizeWhitespace(text),
    ...(condition ? {} : { subject: canonicalizeSubject(normalized) }),
    ...(attribute ? { attribute } : {}),
    tokens: tokenSet(normalized),
    ...(condition ? { condition } : {}),
    ...(temporal ? { temporal } : {}),
  };
}

export function inferStructuredMemoryQueryPlan(input: {
  question: string;
  choices?: Record<string, string>;
}): StructuredMemoryQueryPlan {
  const question = normalizeWhitespace(input.question);
  const query = inferStructuredMemoryQuery(question);
  const reasons: string[] = [];

  const recommendation = inferRecommendationPlan(question);
  if (recommendation) {
    reasons.push("recommendation_query");
    for (const domain of recommendation.domains) reasons.push(`domain:${domain}`);
    return {
      operation: "recommendation",
      shouldExecute: true,
      confidence: 0.86,
      query,
      reasons: uniqueStrings(reasons),
      recommendation,
    };
  }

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

  if (query.condition && query.attribute) {
    reasons.push("condition_lookup_query");
    return {
      operation: "reverse_lookup",
      shouldExecute: true,
      confidence: 0.86,
      query,
      reasons: uniqueStrings(reasons),
      targetAttribute: query.attribute,
    };
  }

  const directEventLookup = inferDirectEventLookupPlan(question);
  if (directEventLookup) {
    reasons.push("direct_event_lookup");
    reasons.push(`target_attribute:${directEventLookup.attribute}`);
    return {
      operation: "direct_lookup",
      shouldExecute: true,
      confidence: 0.84,
      query: {
        subject: directEventLookup.subject,
        attribute: directEventLookup.attribute,
        tokens: tokenSet(question),
      },
      reasons: uniqueStrings(reasons),
      targetAttribute: directEventLookup.attribute,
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
      shouldExecute: true,
      confidence: 0.82,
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
  choices?: Record<string, string>,
): StructuredMemoryRetrievalResult[] {
  const activeStates = states.filter((state) => state.status !== "pending");
  if (plan.operation === "recommendation") {
    return activeStates
      .map((state) => scoreRecommendationState(state, plan))
      .filter((result) => result.score > 0)
      .sort((a, b) => b.score - a.score || b.state.confidence - a.state.confidence)
      .slice(0, limit);
  }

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

  if (plan.operation === "abstract") {
    return activeStates
      .map((state) => scoreAbstractionSource(state, plan))
      .filter((result) => result.score > 0)
      .sort((a, b) => b.score - a.score || b.state.confidence - a.state.confidence)
      .slice(0, limit);
  }

  if (["direct_lookup", "reverse_lookup", "compare", "transform"].includes(plan.operation)) {
    const choiceResults = retrieveChoiceSupportedStates(activeStates, plan, choices, limit);
    const plannedResults = retrieveEntityAttributeQueryPlanStates(activeStates, plan, limit);
    if (plan.operation === "reverse_lookup") {
      return dedupeRetrievalResults([
        ...retrieveStructuredMemoryStates(states, plan.query, limit),
        ...plannedResults,
        ...choiceResults,
      ])
        .sort((a, b) => b.score - a.score || b.state.confidence - a.state.confidence)
        .slice(0, limit);
    }
    const combined = dedupeRetrievalResults([...choiceResults, ...plannedResults])
      .sort((a, b) => b.score - a.score || b.state.confidence - a.state.confidence);
    if (combined.length > 0) return combined.slice(0, limit);
  }

  return retrieveStructuredMemoryStates(states, plan.query, limit);
}

export function structuredMemoryRetrievalBudget(plan: StructuredMemoryQueryPlan): number {
  if (plan.operation === "direct_lookup") return 12;
  if (plan.operation === "reverse_lookup") return 16;
  if (plan.operation === "transform") return 10;
  if (plan.operation === "compare") return Math.max(12, Math.min(32, (plan.entities?.length ?? 2) * 6));
  if (plan.operation === "aggregate") return 64;
  if (plan.operation === "recommendation") return 20;
  if (plan.operation === "abstract") return 24;
  return 12;
}

/**
 * Fuse exact structured matching with semantic evidence matching. Answer
 * choices are intentionally excluded: they may map an executed answer to an
 * option, but must not decide which memories are retrieved.
 */
export function retrieveHybridStructuredMemoryStates(
  states: StructuredMemoryState[],
  plan: StructuredMemoryQueryPlan,
  limit = structuredMemoryRetrievalBudget(plan),
): StructuredMemoryRetrievalResult[] {
  const activeStates = states.filter((state) => state.status !== "pending");
  const poolLimit = Math.max(24, limit * 3);
  const planned = retrieveStructuredMemoryStatesForQueryPlan(activeStates, plan, poolLimit);
  const semantic = activeStates
    .map((state) => scoreSemanticStateForPlan(state, plan))
    .filter((result) => result.score > 0)
    .sort((a, b) => b.score - a.score || b.state.confidence - a.state.confidence)
    .slice(0, poolLimit);
  const lexical = retrieveStructuredMemoryStates(activeStates, plan.query, poolLimit);

  const fused = new Map<string, {
    state: StructuredMemoryState;
    score: number;
    strongestChannelScore: number;
    structuralPriority: number;
    reasons: string[];
  }>();
  const channels = [
    { name: "structured", weight: 2, rows: planned },
    { name: "semantic", weight: 1.2, rows: semantic },
    { name: "lexical", weight: 0.7, rows: lexical },
  ];
  for (const channel of channels) {
    for (let index = 0; index < channel.rows.length; index += 1) {
      const row = channel.rows[index]!;
      const key = row.state.stateKey;
      const previous = fused.get(key) ?? {
        state: row.state,
        score: 0,
        strongestChannelScore: 0,
        structuralPriority: 0,
        reasons: [],
      };
      previous.score += channel.weight / (20 + index + 1);
      previous.strongestChannelScore = Math.max(previous.strongestChannelScore, row.score);
      previous.structuralPriority = Math.max(
        previous.structuralPriority,
        hybridStructuralPriority(row, plan),
      );
      previous.reasons.push(`hybrid_channel:${channel.name}`, ...row.reasons);
      fused.set(key, previous);
    }
  }

  return [...fused.values()]
    .sort((a, b) => b.structuralPriority - a.structuralPriority
      || b.score - a.score
      || b.strongestChannelScore - a.strongestChannelScore
      || b.state.confidence - a.state.confidence)
    .slice(0, limit)
    .map((item) => ({
      state: item.state,
      score: Number((item.score * 1_000).toFixed(4)),
      reasons: uniqueStrings(["hybrid_rrf", ...item.reasons]),
    }));
}

function hybridStructuralPriority(
  result: StructuredMemoryRetrievalResult,
  plan: StructuredMemoryQueryPlan,
): number {
  if (result.reasons.includes("reverse_target")) return 5;
  if (plan.targetAttribute && areCompatibleAttributes(plan.targetAttribute, result.state.condition.attribute)) return 4;
  if (result.reasons.some((reason) => reason.startsWith("condition_value_exact"))) return 3;
  if (result.reasons.some((reason) => reason.startsWith("condition:"))) return 2;
  if (result.reasons.some((reason) => reason.startsWith("planned_"))) return 1;
  return 0;
}

/**
 * Reflective queries need the episodic evidence archive, not only the latest
 * value retained by the state machine. The latter can legitimately replace an
 * old value while the old episode still matters for preference induction.
 */
export function buildStructuredReflectiveEvidenceBundle(input: {
  facts: StructuredMemoryFact[];
  plan: StructuredMemoryQueryPlan;
  limit?: number;
  neighborDistance?: number;
}): StructuredReflectiveEvidenceBundle | undefined {
  if (input.plan.operation !== "abstract") return undefined;
  const domain = input.plan.abstraction?.domain ?? "general";
  const output = input.plan.abstraction?.output ?? "summary";
  const limit = Math.max(1, input.limit ?? 18);
  const neighborDistance = Math.max(0, input.neighborDistance ?? 2);
  const anchors = input.facts
    .map((fact) => ({ fact, score: scoreReflectiveFact(fact, domain) }))
    .filter((row) => row.score.domainSignal > 0);

  const scored = input.facts.flatMap((fact) => {
    const direct = scoreReflectiveFact(fact, domain);
    const neighbor = direct.domainSignal > 0
      ? undefined
      : nearestReflectiveAnchor(fact, anchors, neighborDistance);
    if (direct.score <= 0 && !neighbor) return [];
    if (direct.domainSignal <= 0 && (!neighbor || direct.affinitySignal <= 0)) return [];
    const score = direct.score + (neighbor ? 7 - neighbor.distance : 0);
    return [{
      fact,
      score,
      reasons: uniqueStrings([
        ...direct.reasons,
        ...(neighbor ? [`neighbor_of_domain_anchor:${neighbor.anchor.fact.sourceTurnId}`, `turn_distance:${neighbor.distance}`] : []),
      ]),
    }];
  });

  const deduped = new Map<string, (typeof scored)[number]>();
  for (const row of scored) {
    const key = normalizeText(row.fact.evidence) || `${row.fact.sourceTurnId}:${normalizeText(row.fact.value)}`;
    const previous = deduped.get(key);
    if (!previous || row.score > previous.score) deduped.set(key, row);
  }
  const selected = [...deduped.values()]
    .sort((a, b) => b.score - a.score
      || b.fact.confidence - a.fact.confidence
      || compareSourceTurnIds(a.fact.sourceTurnId, b.fact.sourceTurnId))
    .slice(0, limit)
    .sort((a, b) => compareSourceTurnIds(a.fact.sourceTurnId, b.fact.sourceTurnId));
  if (selected.length === 0) return undefined;

  return {
    domain,
    output,
    evidence: selected.map(({ fact, score, reasons }) => ({
      factId: fact.factId,
      sourceTurnId: fact.sourceTurnId,
      sourceRole: fact.sourceRole,
      subject: fact.condition.subject,
      attribute: fact.condition.attribute,
      ...(fact.condition.context ? { context: fact.condition.context } : {}),
      value: fact.value,
      evidence: fact.evidence,
      score: Number(score.toFixed(4)),
      reasons,
    })),
  };
}

export function renderStructuredReflectiveEvidenceBundle(
  bundle: StructuredReflectiveEvidenceBundle | undefined,
): string {
  if (!bundle || bundle.evidence.length === 0) return "";
  return [
    "Reflective memory evidence bundle:",
    `domain=${bundle.domain ?? "general"}; output=${bundle.output ?? "summary"}; evidence_count=${bundle.evidence.length}`,
    "These are source-grounded episodes, not a precomputed conclusion.",
    "Infer the recurring preference from multiple relevant episodes. Ignore isolated unrelated details.",
    "Evidence:",
    ...bundle.evidence.map((item, index) => {
      const context = item.context ? `; context=${item.context}` : "";
      return `${index + 1}. [${item.sourceTurnId}; role=${item.sourceRole}] ${item.subject}.${item.attribute}${context} -> ${item.value}; quote=${JSON.stringify(item.evidence)}`;
    }),
  ].join("\n");
}

function scoreReflectiveFact(
  fact: StructuredMemoryFact,
  domain: NonNullable<StructuredMemoryQueryPlan["abstraction"]>["domain"],
): { score: number; domainSignal: number; affinitySignal: number; reasons: string[] } {
  const reasons: string[] = [];
  const structuralText = normalizeText([
    fact.condition.attribute,
    fact.condition.context ?? "",
    fact.value,
  ].join(" "));
  const evidenceText = normalizeText(fact.evidence);
  const terms = reflectiveDomainTerms(domain);
  const structuralDomain = domain === "general" || terms.some((term) => includesTerm(structuralText, term));
  const evidenceDomain = domain === "general" || terms.some((term) => includesTerm(evidenceText, term));
  let domainSignal = 0;
  if (structuralDomain) {
    domainSignal += domain === "general" ? 2 : 12;
    reasons.push("structured_domain_match");
  }
  if (evidenceDomain) {
    domainSignal += domain === "general" ? 2 : 10;
    reasons.push("evidence_domain_match");
  }

  const affinitySignal = reflectiveAffinitySignal(`${fact.value} ${fact.evidence}`);
  if (affinitySignal > 0) reasons.push("explicit_affinity_evidence");
  let score = domainSignal + affinitySignal;
  if (fact.kind === "preference") {
    score += 5;
    reasons.push("preference_fact");
  }
  if (fact.condition.subject === "user") {
    score += 4;
    reasons.push("user_subject");
  }
  if (normalizeText(fact.sourceRole) !== "assistant") {
    score += 2;
    reasons.push("non_assistant_source");
  }
  score += Math.min(2, fact.confidence * 2);
  return { score, domainSignal, affinitySignal, reasons };
}

function reflectiveDomainTerms(
  domain: NonNullable<StructuredMemoryQueryPlan["abstraction"]>["domain"],
): string[] {
  if (domain === "movie") return ["movie", "movies", "film", "films", "cinema"];
  if (domain === "book") return ["book", "books", "novel", "novels", "reading", "read"];
  if (domain === "food") return ["food", "foods", "dish", "dishes", "meal", "meals", "flavor", "taste"];
  if (domain === "music") return ["music", "song", "songs", "album", "albums", "listen"];
  return [];
}

function reflectiveAffinitySignal(text: string): number {
  const normalized = normalizeText(text);
  const strong = [
    "favorite",
    "favourite",
    "really enjoy",
    "really like",
    "really love",
    "really into",
    "huge fan",
    "big fan",
    "prefer",
    "amazing",
  ];
  if (strong.some((cue) => includesTerm(normalized, cue))) return 9;
  const weak = ["enjoy", "like", "love", "recommend", "interested in", "looking for"];
  return weak.some((cue) => includesTerm(normalized, cue)) ? 5 : 0;
}

function nearestReflectiveAnchor(
  fact: StructuredMemoryFact,
  anchors: Array<{
    fact: StructuredMemoryFact;
    score: ReturnType<typeof scoreReflectiveFact>;
  }>,
  maxDistance: number,
): { anchor: (typeof anchors)[number]; distance: number } | undefined {
  const position = parseSourceTurnPosition(fact.sourceTurnId);
  if (!position) return undefined;
  let best: { anchor: (typeof anchors)[number]; distance: number } | undefined;
  for (const anchor of anchors) {
    const anchorPosition = parseSourceTurnPosition(anchor.fact.sourceTurnId);
    if (!anchorPosition || anchorPosition.session !== position.session) continue;
    const distance = Math.abs(anchorPosition.turn - position.turn);
    if (distance > maxDistance || (best && distance >= best.distance)) continue;
    best = { anchor, distance };
  }
  return best;
}

function parseSourceTurnPosition(sourceTurnId: string): { session: string; turn: number } | undefined {
  const parts = sourceTurnId.split(":");
  const numericIndex = parts.findIndex((part, index) => index > 0 && /^\d+$/u.test(part));
  if (numericIndex < 0) return undefined;
  return {
    session: parts.slice(0, numericIndex).join(":"),
    turn: Number(parts[numericIndex]),
  };
}

function compareSourceTurnIds(left: string, right: string): number {
  const a = parseSourceTurnPosition(left);
  const b = parseSourceTurnPosition(right);
  if (!a || !b) return left.localeCompare(right);
  return a.session.localeCompare(b.session) || a.turn - b.turn || left.localeCompare(right);
}

function retrieveChoiceSupportedStates(
  activeStates: StructuredMemoryState[],
  plan: StructuredMemoryQueryPlan,
  choices: Record<string, string> | undefined,
  limit: number,
): StructuredMemoryRetrievalResult[] {
  if (!choices || Object.keys(choices).length === 0) return [];
  const rows = activeStates
    .map((state) => scoreChoiceSupportedState(state, choices, plan))
    .filter((result) => result.score > 0)
    .sort((a, b) => b.score - a.score || b.state.confidence - a.state.confidence)
    .slice(0, Math.max(limit, 12));
  return dedupeRetrievalResults(rows).slice(0, limit);
}

function scoreChoiceSupportedState(
  state: StructuredMemoryState,
  choices: Record<string, string>,
  plan: StructuredMemoryQueryPlan,
): StructuredMemoryRetrievalResult {
  const reasons: string[] = [];
  let score = 0;
  const stateText = normalizeText(queryPlanStateSearchText(state));
  const queryTokens = plan.query.tokens;
  for (const [key, value] of Object.entries(choices)) {
    const choiceScore = choiceSupportScore(value, stateText);
    if (choiceScore <= 0) continue;
    score = Math.max(score, choiceScore);
    reasons.push(`choice_supported:${key}`);
  }
  if (score <= 0) return { state, score: 0, reasons: [] };

  const queryOverlap = overlapCount(queryTokens, tokenSet(queryPlanStateSearchText(state)));
  if (queryOverlap > 0) {
    score += Math.min(8, queryOverlap * 1.5);
    reasons.push(`query_overlap:${queryOverlap}`);
  }
  if (plan.targetAttribute && areCompatibleAttributes(plan.targetAttribute, state.condition.attribute)) {
    score += 10;
    reasons.push(`target_attribute:${plan.targetAttribute}`);
  }
  if (state.condition.subject === "user") {
    score += 2;
    reasons.push("subject:user");
  }
  score += Math.min(2, state.confidence * 2);
  return {
    state,
    score: Number(score.toFixed(4)),
    reasons: uniqueStrings(["choice_supported_source", ...reasons]),
  };
}

function choiceSupportScore(choiceValue: string, stateText: string): number {
  const parts = splitChoiceValueIntoSemanticParts(choiceValue);
  let best = 0;
  for (const part of parts) {
    const normalizedPart = normalizeText(part);
    if (!normalizedPart) continue;
    if (stateText.includes(normalizedPart)) {
      best = Math.max(best, normalizedPart.length > 30 ? 86 : 78);
      continue;
    }
    const partTokens = tokenSet(part);
    if (partTokens.size === 0) continue;
    const overlap = overlapCount(partTokens, tokenSet(stateText));
    const required = partTokens.size <= 2 ? partTokens.size : Math.max(2, Math.ceil(partTokens.size * 0.55));
    if (overlap >= required) {
      best = Math.max(best, 32 + overlap * 4);
    }
  }
  return best;
}

function splitChoiceValueIntoSemanticParts(value: string): string[] {
  const normalizedValue = normalizeWhitespace(value);
  return uniqueStrings(
    normalizedValue
      .split(/\s*(?:;|\||\n)\s*/u)
      .flatMap((part) => {
        const normalized = normalizeWhitespace(part);
        if (!normalized) return [];
        const sentenceParts = normalized.length > 140
          ? normalized.split(/(?<=[.!?])\s+/u)
          : [normalized];
        return [
          normalized,
          ...sentenceParts,
          ...sentenceParts.flatMap(extractChoiceSupportPhrases),
        ];
      })
      .map((part) => part.trim())
      .filter((part) => normalizeText(part).length >= 3),
  );
}

function extractChoiceSupportPhrases(sentence: string): string[] {
  const phrases: string[] = [];
  const cleaned = normalizeWhitespace(sentence);
  if (!cleaned) return phrases;

  const leadingEntity = cleaned.match(/^(.{3,90}?)\s+(?:has|have|is|are|was|were|offers|delivers|works|exceeded|provides|features|keeps|makes|fits|stands|comes|brings)\b/iu);
  if (leadingEntity?.[1]) phrases.push(leadingEntity[1]);

  for (const match of cleaned.matchAll(/\b(?:The\s+)?[A-Z][A-Za-z0-9&'’-]*(?:\s+[A-Z][A-Za-z0-9&'’-]*){1,6}\b/gu)) {
    if (match[0]) phrases.push(match[0]);
  }

  const clauseParts = cleaned
    .split(/\s*(?:,|;|\bbut\b|\balthough\b|\bwhile\b|\bwhereas\b|\band\b)\s*/iu)
    .map((part) => normalizeWhitespace(part))
    .filter((part) => {
      const tokens = normalizeText(part).split(/\s+/u).filter(Boolean);
      return tokens.length >= 3 && tokens.length <= 12;
    });
  phrases.push(...clauseParts);

  return phrases;
}

function retrieveEntityAttributeQueryPlanStates(
  activeStates: StructuredMemoryState[],
  plan: StructuredMemoryQueryPlan,
  limit: number,
): StructuredMemoryRetrievalResult[] {
  const attributes = queryPlanRetrievalAttributes(plan);
  const labels = queryPlanEntityLabels(plan);
  const condition = plan.query.condition;
  const conditionResults = condition
    ? retrieveReverseConditionStates(activeStates, plan.query, limit)
    : [];
  const scoredResults = activeStates
    .map((state) => scoreEntityAttributeQueryPlanState(state, attributes, labels, condition))
    .filter((result) => result.score > 0);
  return dedupeRetrievalResults([...conditionResults, ...scoredResults])
    .sort((a, b) => b.score - a.score
      || b.state.confidence - a.state.confidence
      || a.state.condition.subject.localeCompare(b.state.condition.subject)
      || a.state.condition.attribute.localeCompare(b.state.condition.attribute))
    .slice(0, limit);
}

function queryPlanRetrievalAttributes(plan: StructuredMemoryQueryPlan): Set<string> {
  const attributes = new Set<string>();
  if (plan.targetAttribute) attributes.add(plan.targetAttribute);
  if (plan.query.attribute) attributes.add(plan.query.attribute);
  if (plan.transform?.sourceAttribute) attributes.add(plan.transform.sourceAttribute);
  if (plan.aggregate?.attribute) attributes.add(plan.aggregate.attribute);
  for (const filter of plan.aggregate?.filters ?? []) {
    if (!filter.attribute.startsWith("__")) attributes.add(filter.attribute);
  }
  return attributes;
}

function queryPlanEntityLabels(plan: StructuredMemoryQueryPlan): string[] {
  const labels: string[] = [];
  labels.push(...(plan.entities ?? []));
  if (plan.query.subject && !isUnsafeDirectLookupSubject(plan.query.subject)) {
    labels.push(plan.query.subject);
    labels.push(humanizeSubject(plan.query.subject));
  }
  if (plan.query.condition?.value) labels.push(plan.query.condition.value);
  return uniqueStrings(labels.map(normalizeWhitespace).filter(isUsefulQueryPlanLabel));
}

function isUsefulQueryPlanLabel(label: string): boolean {
  const normalized = normalizeText(label);
  if (!normalized || normalized.length < 3 || normalized.length > 120) return false;
  if (["user", "event", "activity", "person", "people", "thing", "something"].includes(normalized)) return false;
  return true;
}

function scoreEntityAttributeQueryPlanState(
  state: StructuredMemoryState,
  attributes: Set<string>,
  labels: string[],
  condition: StructuredMemoryConditionPredicate | undefined,
): StructuredMemoryRetrievalResult {
  const reasons: string[] = [];
  let score = 0;

  for (const attribute of attributes) {
    if (!areCompatibleAttributes(attribute, state.condition.attribute)) continue;
    score += state.condition.attribute === attribute ? 32 : 28;
    reasons.push(`planned_attribute:${attribute}`);
    reasons.push(`source_attribute:${state.condition.attribute}`);
    break;
  }

  const labelMatch = bestQueryPlanLabelMatch(state, labels);
  if (labelMatch.score > 0) {
    score += labelMatch.score;
    reasons.push(`entity_label:${labelMatch.label}`);
  }

  if (condition && areCompatibleAttributes(condition.attribute, state.condition.attribute)) {
    const valueScore = conditionValueScore(state, condition);
    if (valueScore > 0) {
      score += 35 + Math.min(20, valueScore);
      reasons.push(`condition:${condition.attribute}=${condition.canonicalValue}`);
      reasons.push(valueScore >= 35 ? "condition_value_exact" : "condition_value_overlap");
    }
  }

  if (score <= 0) return { state, score: 0, reasons: [] };
  score += Math.min(2, state.confidence * 2);
  if (state.status === "conflicted") {
    score -= 1;
    reasons.push("conflicted");
  }
  return {
    state,
    score: Number(Math.max(0, score).toFixed(4)),
    reasons: uniqueStrings(["planned_entity_attribute_source", ...reasons]),
  };
}

function bestQueryPlanLabelMatch(
  state: StructuredMemoryState,
  labels: string[],
): { score: number; label: string } {
  let best = { score: 0, label: "" };
  if (labels.length === 0) return best;
  const stateText = normalizeText(queryPlanStateSearchText(state));
  const stateTokens = tokenSet(stateText);
  for (const label of labels) {
    const normalizedLabel = normalizeText(label);
    if (!normalizedLabel) continue;
    let score = 0;
    if (stateText.includes(normalizedLabel)) {
      score = 48;
    } else {
      const labelTokens = tokenSet(label);
      const overlap = overlapCount(labelTokens, stateTokens);
      const required = Math.min(2, Math.max(1, labelTokens.size));
      if (overlap >= required) score = 24 + overlap * 4;
    }
    if (score > best.score) best = { score, label: normalizedLabel };
  }
  return best;
}

function queryPlanStateSearchText(state: StructuredMemoryState): string {
  return [
    state.condition.subject,
    humanizeSubject(state.condition.subject),
    state.condition.attribute,
    state.condition.context ?? "",
    state.value,
    state.canonicalValue,
    ...(state.previousValues ?? []).flatMap((item) => [
      item.value,
      item.canonicalValue,
      item.evidence,
    ]),
    ...state.history.flatMap((item) => [
      item.value,
      item.canonicalValue,
      item.evidence,
    ]),
  ].join(" ");
}

export type StructuredMemoryContextRenderOptions = {
  includeEvidence?: boolean;
};

export function renderStructuredMemoryContext(
  results: StructuredMemoryRetrievalResult[],
  options: StructuredMemoryContextRenderOptions = {},
): string {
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
      return `${index + 1}. ${renderCompactStructuredMemoryState(result.state, options)}`;
    }),
  ].join("\n");
}

export function renderStructuredQueryPlanContext(
  plan: StructuredMemoryQueryPlan,
  results: StructuredMemoryRetrievalResult[],
  options: StructuredMemoryContextRenderOptions = {},
): string {
  if (results.length === 0) return "";
  const base = renderStructuredMemoryContext(results, options);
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
  useEntityProfiles?: boolean;
}): StructuredMemoryExecutionResult | undefined {
  const activeStates = projectStructuredMemoryStatesForQuery(
    input.states.filter((state) => state.status !== "pending"),
    input.plan.query,
  );
  const useEntityProfiles = input.useEntityProfiles !== false;
  if (input.plan.operation === "direct_lookup") {
    return executeDirectLookupPlan(activeStates, input.plan, input.choices, useEntityProfiles);
  }
  if (input.plan.operation === "reverse_lookup") {
    return executeReverseLookupPlan(activeStates, input.plan, input.choices, useEntityProfiles);
  }
  if (input.plan.operation === "compare") {
    return executeComparePlan(activeStates, input.plan, input.choices, useEntityProfiles);
  }
  if (input.plan.operation === "aggregate") {
    return executeAggregatePlan(activeStates, input.plan, input.choices, useEntityProfiles);
  }
  if (input.plan.operation === "transform") {
    return executeTransformPlan(activeStates, input.plan, input.choices);
  }
  if (input.plan.operation === "recommendation") {
    return executeRecommendationPlan(activeStates, input.plan, input.choices);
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

function executeRecommendationPlan(
  states: StructuredMemoryState[],
  plan: StructuredMemoryQueryPlan,
  choices?: Record<string, string>,
): StructuredMemoryExecutionResult | undefined {
  const domains = plan.recommendation?.domains ?? [];
  if (!choices) {
    const candidates = recommendedItemCandidates(states, domains)
      .sort((a, b) => b.score - a.score || a.item.localeCompare(b.item))
      .slice(0, 8);
    if (candidates.length === 0) return undefined;
    return {
      operation: "recommendation",
      answer: candidates.map((candidate) => candidate.item).join(", "),
      confidence: 0.72,
      usedStateKeys: uniqueStrings(candidates.flatMap((candidate) => candidate.stateKeys)),
      steps: [
        `matched ${candidates.length} recommended item candidates from structured states`,
        ...candidates.map((candidate) => `${candidate.item}: score=${candidate.score.toFixed(1)}; ${candidate.reason}`),
      ],
    };
  }

  const scoredChoices = Object.entries(choices)
    .map(([key, value]) => scoreRecommendationChoice(key, value, states, domains))
    .filter((choice) => choice.items.length > 0)
    .sort((a, b) => b.score - a.score
      || b.coveredItems - a.coveredItems
      || a.unsupportedItems - b.unsupportedItems
      || a.key.localeCompare(b.key));
  const best = scoredChoices[0];
  if (!best || best.coveredItems === 0 || best.score <= 0) return undefined;
  const second = scoredChoices[1];
  const margin = second ? best.score - second.score : best.score;
  const confidence = Math.max(0.7, Math.min(0.96, 0.72 + best.coverageRatio * 0.18 + Math.min(0.06, margin / 200)));
  return {
    operation: "recommendation",
    answer: best.value,
    confidence,
    matchedChoice: { key: best.key, value: best.value },
    usedStateKeys: uniqueStrings(best.matches.flatMap((match) => match.stateKeys)),
    steps: [
      `scored ${scoredChoices.length} recommendation choices`,
      `selected option ${best.key} with ${best.coveredItems}/${best.items.length} supported items`,
      ...scoredChoices.slice(0, 4).map((choice) => {
        return `${choice.key}: score=${choice.score.toFixed(1)}; supported=${choice.coveredItems}/${choice.items.length}; items=${choice.items.join(" | ")}`;
      }),
      ...best.matches.map((match) => `${match.item}: ${match.reason}`),
    ],
    ...(best.unsupportedItems > 0 ? { warnings: [`selected choice has ${best.unsupportedItems} unsupported items`] } : {}),
  };
}

type RecommendationItemCandidate = {
  item: string;
  score: number;
  reason: string;
  stateKeys: string[];
};

type RecommendationChoiceScore = {
  key: string;
  value: string;
  items: string[];
  matches: RecommendationItemCandidate[];
  coveredItems: number;
  unsupportedItems: number;
  coverageRatio: number;
  score: number;
};

function scoreRecommendationChoice(
  key: string,
  value: string,
  states: StructuredMemoryState[],
  domains: Array<"movie" | "book" | "food">,
): RecommendationChoiceScore {
  const items = splitRecommendationChoiceItems(value)
    .filter((item) => !isNoRecommendationChoice(item));
  const matches = items.map((item) => bestRecommendationItemMatch(item, states, domains));
  const supported = matches.filter((match) => match.score >= 70);
  const weak = matches.filter((match) => match.score > 0 && match.score < 70);
  const unsupportedItems = items.length - supported.length;
  const coverageRatio = items.length === 0 ? 0 : supported.length / items.length;
  const supportScore = supported.reduce((sum, match) => sum + match.score, 0);
  const weakScore = weak.reduce((sum, match) => sum + match.score * 0.2, 0);
  const score = supportScore + weakScore + supported.length * 35 - unsupportedItems * 70;
  return {
    key,
    value,
    items,
    matches: matches.filter((match) => match.score > 0),
    coveredItems: supported.length,
    unsupportedItems,
    coverageRatio,
    score,
  };
}

function splitRecommendationChoiceItems(value: string): string[] {
  const normalized = normalizeWhitespace(value);
  if (!normalized) return [];
  if (normalized.includes("|")) {
    return normalized.split("|").map((item) => cleanRecommendationItem(item)).filter(Boolean);
  }
  return [cleanRecommendationItem(normalized)].filter(Boolean);
}

function cleanRecommendationItem(value: string): string {
  return normalizeWhitespace(value)
    .replace(/^[\s:;,-]+/u, "")
    .replace(/[\s:;,-]+$/u, "")
    .trim();
}

function isNoRecommendationChoice(value: string): boolean {
  const normalized = normalizeText(value);
  return includesTerm(normalized, "haven t recommended")
    || includesTerm(normalized, "have not recommended")
    || includesTerm(normalized, "nothing")
    || includesTerm(normalized, "anything");
}

function bestRecommendationItemMatch(
  item: string,
  states: StructuredMemoryState[],
  domains: Array<"movie" | "book" | "food">,
): RecommendationItemCandidate {
  const matches = states
    .map((state) => scoreRecommendationItemAgainstState(item, state, domains))
    .filter((candidate) => candidate.score > 0)
    .sort((a, b) => b.score - a.score || a.item.localeCompare(b.item));
  return matches[0] ?? {
    item,
    score: 0,
    reason: "unsupported",
    stateKeys: [],
  };
}

function recommendedItemCandidates(
  states: StructuredMemoryState[],
  domains: Array<"movie" | "book" | "food">,
): RecommendationItemCandidate[] {
  const byItem = new Map<string, RecommendationItemCandidate>();
  for (const state of states) {
    const score = scoreRecommendationState(state, { operation: "recommendation", shouldExecute: true, confidence: 0.8, query: { tokens: new Set<string>() }, reasons: [], recommendation: { domains } });
    if (score.score <= 0) continue;
    const item = cleanRecommendationItem(state.value);
    if (!item || item.length < 2 || item.length > 160) continue;
    const candidate = {
      item,
      score: score.score,
      reason: score.reasons.join(", "),
      stateKeys: [state.stateKey],
    };
    const previous = byItem.get(normalizeText(item));
    if (!previous || candidate.score > previous.score) byItem.set(normalizeText(item), candidate);
  }
  return [...byItem.values()];
}

function scoreRecommendationState(
  state: StructuredMemoryState,
  plan: StructuredMemoryQueryPlan,
): StructuredMemoryRetrievalResult {
  const domains = plan.recommendation?.domains ?? [];
  const text = recommendationSearchTextForState(state);
  const cueScore = recommendationCueScore(text);
  const domainScore = recommendationDomainScore(state, domains);
  const itemLikeScore = recommendationItemLikeScore(state);
  const score = cueScore + domainScore + itemLikeScore + Math.min(2, state.confidence * 2);
  if (score < 28) return { state, score: 0, reasons: [] };
  return {
    state,
    score: Number(score.toFixed(4)),
    reasons: uniqueStrings([
      "recommendation_candidate",
      ...(cueScore > 0 ? [`recommendation_cue:${cueScore}`] : []),
      ...(domainScore > 0 ? [`domain_match:${domainScore}`] : []),
      ...(itemLikeScore > 0 ? [`item_like:${itemLikeScore}`] : []),
    ]),
  };
}

function scoreRecommendationItemAgainstState(
  item: string,
  state: StructuredMemoryState,
  domains: Array<"movie" | "book" | "food">,
): RecommendationItemCandidate {
  const text = recommendationSearchTextForState(state);
  const itemScore = recommendationItemTextMatchScore(text, item);
  if (itemScore <= 0) {
    return { item, score: 0, reason: "no item match", stateKeys: [] };
  }
  const cueScore = recommendationCueScore(text);
  const provenanceScore = recommendationProvenanceScore(state, item);
  const stateSuggestsRecommendation = stateSuggestsRecommendationMemory(state);
  if (provenanceScore < 0 && cueScore < 30 && !stateSuggestsRecommendation) {
    return { item, score: 0, reason: "matched user-mentioned item, not assistant recommendation", stateKeys: [] };
  }
  if (provenanceScore === 0 && cueScore === 0 && !stateSuggestsRecommendation) {
    return { item, score: 0, reason: "item lacks recommendation evidence", stateKeys: [] };
  }
  const domainScore = recommendationDomainScore(state, domains);
  const stateCandidateScore = recommendationItemLikeScore(state);
  const score = itemScore + cueScore + provenanceScore + domainScore + stateCandidateScore + Math.min(2, state.confidence * 2);
  return {
    item,
    score,
    reason: [
      `item_match=${itemScore}`,
      `cue=${cueScore}`,
      `provenance=${provenanceScore}`,
      `domain=${domainScore}`,
      `state=${state.condition.subject}.${state.condition.attribute}`,
    ].join("; "),
    stateKeys: [state.stateKey],
  };
}

function recommendationSearchTextForState(state: StructuredMemoryState): string {
  return [
    state.condition.subject,
    state.condition.attribute,
    state.condition.context ?? "",
    state.value,
    state.canonicalValue,
    currentEvidenceForState(state),
    ...state.history.flatMap((item) => [
      item.value,
      item.canonicalValue,
      item.evidence,
    ]),
  ].join(" ");
}

function recommendationProvenanceScore(state: StructuredMemoryState, item: string): number {
  const matchingHistory = state.history.filter((history) => {
    return recommendationItemTextMatchScore([
      history.value,
      history.canonicalValue,
      history.evidence,
    ].join(" "), item) > 0;
  });
  if (matchingHistory.some((history) => normalizeText(history.sourceRole ?? "") === "assistant")) return 42;
  if (matchingHistory.length > 0 && matchingHistory.every((history) => normalizeText(history.sourceRole ?? "") === "user")) return -80;
  if (normalizeText(state.condition.subject) === "assistant") return 34;
  return 0;
}

function stateSuggestsRecommendationMemory(state: StructuredMemoryState): boolean {
  const key = normalizeText([
    state.condition.subject,
    state.condition.attribute,
    state.condition.context ?? "",
  ].join(" "));
  return includesTerm(key, "recommend")
    || includesTerm(key, "suggestion")
    || includesTerm(key, "suggested")
    || includesTerm(key, "assistant");
}

function recommendationCueScore(text: string): number {
  const normalized = normalizeText(text);
  if (includesTerm(normalized, "recommend") || includesTerm(normalized, "suggest")) return 38;
  if (includesTerm(normalized, "must see") || includesTerm(normalized, "must read") || includesTerm(normalized, "must try")) return 34;
  if (includesTerm(normalized, "i m all about") || includesTerm(normalized, "i am all about")) return 30;
  if (includesTerm(normalized, "i definitely think") || includesTerm(normalized, "i think")) return 18;
  if (includesTerm(normalized, "you might like") || includesTerm(normalized, "you would like") || includesTerm(normalized, "you should")) return 30;
  if (includesTerm(normalized, "great movie to watch") || includesTerm(normalized, "great book") || includesTerm(normalized, "great dish")) return 24;
  return 0;
}

function recommendationDomainScore(
  state: StructuredMemoryState,
  domains: Array<"movie" | "book" | "food">,
): number {
  if (domains.length === 0) return 8;
  const text = normalizeText(recommendationSearchTextForState(state));
  let best = 0;
  for (const domain of domains) {
    const terms = recommendationDomainTerms(domain);
    if (terms.some((term) => includesTerm(text, term))) best = Math.max(best, 18);
    if (terms.some((term) => includesTerm(state.condition.attribute, term))) best = Math.max(best, 22);
  }
  return best;
}

function recommendationDomainTerms(domain: "movie" | "book" | "food"): string[] {
  if (domain === "movie") return ["movie", "movies", "film", "films", "cinema"];
  if (domain === "book") return ["book", "books", "read", "reading", "novel", "novels"];
  return ["dish", "dishes", "food", "foods", "dessert", "meal", "cake", "pie", "bread", "pancakes"];
}

function recommendationItemLikeScore(state: StructuredMemoryState): number {
  const attribute = normalizeText(state.condition.attribute);
  if (/\b(?:favorite|hobby|movie|book|food|dish|dessert|recommend|recommendation|preference|recent_reading|reading|occupation)\b/u.test(attribute)) {
    return 14;
  }
  const value = normalizeWhitespace(state.value);
  if (/^[\p{L}\p{N}'’&:.,!? -]{2,120}(?:\(\d{4}\))?$/u.test(value) && tokenSet(value).size <= 12) {
    return 8;
  }
  return 0;
}

function recommendationItemTextMatchScore(text: string, item: string): number {
  const normalizedText = normalizeText(text);
  const normalizedItem = normalizeText(item);
  if (!normalizedText || !normalizedItem) return 0;
  if (normalizedText.includes(normalizedItem)) return 80;
  const itemNoYear = normalizeText(item.replace(/\(\d{4}\)/gu, "").replace(/\bfrom\s+['’]?\d{2}\b/giu, ""));
  if (itemNoYear && itemNoYear.length >= 3 && normalizedText.includes(itemNoYear)) return 72;
  const itemTokens = meaningfulRecommendationTokens(itemNoYear || normalizedItem);
  if (itemTokens.length === 0) return 0;
  const textTokens = tokenSet(normalizedText);
  const overlap = itemTokens.filter((token) => textTokens.has(token)).length;
  const required = itemTokens.length <= 2 ? itemTokens.length : Math.max(2, Math.ceil(itemTokens.length * 0.75));
  if (overlap >= required) return 48 + overlap * 5;
  return 0;
}

function meaningfulRecommendationTokens(value: string): string[] {
  const stop = new Set(["a", "an", "the", "and", "of", "in", "on", "for", "to", "where", "s", "my", "country"]);
  return [...tokenSet(value)]
    .filter((token) => token.length > 1 && !/^\d{2,4}$/u.test(token) && !stop.has(token));
}

function executeDirectLookupPlan(
  states: StructuredMemoryState[],
  plan: StructuredMemoryQueryPlan,
  choices?: Record<string, string>,
  useEntityProfiles = true,
): StructuredMemoryExecutionResult | undefined {
  if (!useEntityProfiles) return executeDirectLookupPlanFromStates(states, plan, choices);
  const subject = plan.query.subject;
  const attribute = plan.targetAttribute ?? plan.query.attribute;
  if (!subject || !attribute) return executeChoiceSupportedLookupPlan(states, plan, choices);
  if (isUnsafeDirectLookupSubject(subject)) return executeChoiceSupportedLookupPlan(states, plan, choices);

  const profiles = buildStructuredEntityProfiles(states);
  const candidates = profiles
    .filter((profile) => profileMatchesSubject(profile, subject))
    .sort((a, b) => profileSubjectMatchScore(b, subject) - profileSubjectMatchScore(a, subject));
  if (candidates.length === 0 || profileSubjectMatchScore(candidates[0]!, subject) < 80) {
    return executeChoiceSupportedLookupPlan(states, plan, choices);
  }
  const rows = candidates.flatMap((profile) => {
    return profileFieldsForAttribute(profile, attribute).map((field) => ({ profile, field }));
  }).sort((a, b) => b.field.confidence - a.field.confidence || b.field.lastSeenAt.localeCompare(a.field.lastSeenAt));
  if (rows.length === 0) return executeChoiceSupportedLookupPlan(states, plan, choices);

  const answer = selectBestAnswerForChoices(rows.map((row) => row.field.value), choices) ?? rows[0]!.field.value;
  const matchedChoice = matchAnswerChoice(answer, choices);
  return {
    operation: "direct_lookup",
    answer,
    confidence: 0.9,
    ...(matchedChoice ? { matchedChoice } : {}),
    usedStateKeys: uniqueStrings(rows.map((row) => row.field.stateKey)),
    steps: [
      `built ${profiles.length} entity profiles from structured states`,
      `matched subject=${subject} to ${candidates.length} profiles`,
      `selected attribute=${attribute}`,
      ...rows.slice(0, 10).map((row) => `${row.profile.displayName}.${row.field.attribute} = ${row.field.value}`),
    ],
  };
}

function executeDirectLookupPlanFromStates(
  states: StructuredMemoryState[],
  plan: StructuredMemoryQueryPlan,
  choices?: Record<string, string>,
): StructuredMemoryExecutionResult | undefined {
  const subject = plan.query.subject;
  const attribute = plan.targetAttribute ?? plan.query.attribute;
  if (!subject || !attribute) return executeChoiceSupportedLookupPlan(states, plan, choices);
  const rows = states
    .filter((state) => areCompatibleSubjects(subject, state.condition.subject)
      && areCompatibleAttributes(attribute, state.condition.attribute))
    .sort((a, b) => b.confidence - a.confidence || b.lastSeenAt.localeCompare(a.lastSeenAt));
  if (rows.length === 0) return executeChoiceSupportedLookupPlan(states, plan, choices);
  const answer = selectBestAnswerForChoices(rows.map((state) => state.value), choices) ?? rows[0]!.value;
  const matchedChoice = matchAnswerChoice(answer, choices);
  return {
    operation: "direct_lookup",
    answer,
    confidence: 0.82,
    ...(matchedChoice ? { matchedChoice } : {}),
    usedStateKeys: uniqueStrings(rows.map((state) => state.stateKey)),
    steps: [
      "entity profiles disabled; scanned structured states directly",
      `matched subject=${subject} and attribute=${attribute}`,
      ...rows.slice(0, 10).map((state) => `${state.condition.subject}.${state.condition.attribute} = ${state.value}`),
    ],
  };
}

function executeChoiceSupportedLookupPlan(
  states: StructuredMemoryState[],
  plan: StructuredMemoryQueryPlan,
  choices?: Record<string, string>,
): StructuredMemoryExecutionResult | undefined {
  if (!choices || Object.keys(choices).length === 0) return undefined;
  const best = bestChoiceSupportedByStates(states, choices, plan);
  if (!best || best.score < 58 || best.supportedParts === 0) return undefined;
  return {
    operation: plan.operation,
    answer: best.choice.value,
    confidence: best.coverage >= 0.75 ? 0.91 : 0.78,
    matchedChoice: best.choice,
    usedStateKeys: best.stateKeys,
    steps: [
      "used choice-aware structured lookup because direct subject matching was weak",
      `selected option ${best.choice.key} with ${best.supportedParts}/${best.totalParts} supported semantic parts`,
      ...best.reasons.slice(0, 12),
    ],
    ...(best.coverage < 0.75 ? { warnings: ["choice is only partially supported by structured memory"] } : {}),
  };
}

function bestChoiceSupportedByStates(
  states: StructuredMemoryState[],
  choices: Record<string, string>,
  plan: StructuredMemoryQueryPlan,
): {
  choice: { key: string; value: string };
  score: number;
  supportedParts: number;
  totalParts: number;
  coverage: number;
  stateKeys: string[];
  reasons: string[];
} | undefined {
  const ranked = Object.entries(choices)
    .map(([key, value]) => scoreChoiceByStates(key, value, states, plan))
    .filter((row) => row.supportedParts > 0)
    .sort((a, b) => b.score - a.score || b.coverage - a.coverage || a.choice.key.localeCompare(b.choice.key));
  return ranked[0];
}

function scoreChoiceByStates(
  key: string,
  value: string,
  states: StructuredMemoryState[],
  plan: StructuredMemoryQueryPlan,
): {
  choice: { key: string; value: string };
  score: number;
  supportedParts: number;
  totalParts: number;
  coverage: number;
  stateKeys: string[];
  reasons: string[];
} {
  const parts = splitChoiceValueIntoSemanticParts(value);
  const stateKeys: string[] = [];
  const reasons: string[] = [];
  let totalScore = 0;
  let bestPartScore = 0;
  let supportedParts = 0;
  for (const part of parts) {
    const best = states
      .map((state) => {
        const stateText = normalizeText(queryPlanStateSearchText(state));
        let score = choiceSupportScore(part, stateText);
        if (score > 0 && plan.targetAttribute && areCompatibleAttributes(plan.targetAttribute, state.condition.attribute)) score += 8;
        if (score > 0) score += Math.min(2, state.confidence * 2);
        return { state, score };
      })
      .sort((a, b) => b.score - a.score || b.state.confidence - a.state.confidence)[0];
    if (!best || best.score <= 0) continue;
    supportedParts += 1;
    totalScore += best.score;
    bestPartScore = Math.max(bestPartScore, best.score);
    stateKeys.push(best.state.stateKey);
    reasons.push(`${normalizeWhitespace(part).slice(0, 100)} <= ${best.state.condition.subject}.${best.state.condition.attribute} (${best.score.toFixed(1)})`);
  }
  const totalParts = Math.max(1, parts.length);
  const coverage = supportedParts / totalParts;
  return {
    choice: { key, value },
    score: Number((bestPartScore + Math.min(50, supportedParts * 10) + coverage * 35 + Math.min(25, totalScore / Math.max(1, supportedParts || 1) / 4)).toFixed(4)),
    supportedParts,
    totalParts,
    coverage,
    stateKeys: uniqueStrings(stateKeys),
    reasons,
  };
}

function isUnsafeDirectLookupSubject(subject: string): boolean {
  const normalized = normalizeText(subject);
  const tokens = normalized.split(/\s+/u).filter(Boolean);
  if (tokens.length <= 4) return false;
  return /^(?:which|what|who|where|when|how)\b/u.test(normalized)
    || includesTerm(normalized, "which event")
    || includesTerm(normalized, "what movies")
    || includesTerm(normalized, "what books")
    || includesTerm(normalized, "what foods");
}

function executeReverseLookupPlan(
  states: StructuredMemoryState[],
  plan: StructuredMemoryQueryPlan,
  choices?: Record<string, string>,
  useEntityProfiles = true,
): StructuredMemoryExecutionResult | undefined {
  if (!useEntityProfiles) return executeReverseLookupPlanFromStates(states, plan, choices);
  const condition = plan.query.condition;
  const targetAttribute = plan.targetAttribute ?? plan.query.attribute;
  if (!condition) return undefined;

  const profiles = buildStructuredEntityProfiles(states);
  const conditionMatches = profiles
    .filter((profile) => profile.subject !== "user")
    .map((profile) => ({
      profile,
      conditionFields: matchingProfileFieldsForCondition(profile, condition, profiles),
    }))
    .filter((row) => row.conditionFields.length > 0);
  if (conditionMatches.length === 0) return undefined;

  const targetRows = targetAttribute
    ? conditionMatches.flatMap((row) => {
      return profileFieldsForAttribute(row.profile, targetAttribute).map((field) => ({
        profile: row.profile,
        field,
        conditionFields: row.conditionFields,
      }));
    })
    : conditionMatches.map((row) => ({
      profile: row.profile,
      field: undefined,
      conditionFields: row.conditionFields,
    }));
  if (targetRows.length === 0) return undefined;

  const answerValues = targetRows.map((row) => row.field?.value ?? row.profile.displayName);
  const answer = selectBestAnswerForChoices(answerValues, choices) ?? answerValues[0] ?? "";
  if (!answer) return undefined;
  const matchedChoice = matchAnswerChoice(answer, choices);
  return {
    operation: "reverse_lookup",
    answer,
    confidence: 0.92,
    ...(matchedChoice ? { matchedChoice } : {}),
    usedStateKeys: uniqueStrings(targetRows.flatMap((row) => [
      ...(row.field ? [row.field.stateKey] : []),
      ...row.conditionFields.map((field) => field.stateKey),
    ])),
    steps: [
      `built ${profiles.length} entity profiles from structured states`,
      `matched condition ${condition.attribute}=${condition.value} to ${conditionMatches.length} profiles`,
      targetAttribute ? `selected target attribute=${targetAttribute}` : "selected matched entity names",
      ...targetRows.slice(0, 12).map((row) => {
        const conditionText = row.conditionFields.map((field) => `${field.attribute}=${field.value}`).join(", ");
        const targetText = row.field ? `${row.field.attribute}=${row.field.value}` : `entity=${row.profile.displayName}`;
        return `${row.profile.displayName}: ${conditionText}; ${targetText}`;
      }),
    ],
  };
}

function executeReverseLookupPlanFromStates(
  states: StructuredMemoryState[],
  plan: StructuredMemoryQueryPlan,
  choices?: Record<string, string>,
): StructuredMemoryExecutionResult | undefined {
  const targetAttribute = plan.targetAttribute ?? plan.query.attribute;
  if (!plan.query.condition || !targetAttribute) return undefined;
  const results = retrieveReverseConditionStates(states, {
    ...plan.query,
    attribute: targetAttribute,
  }, 40);
  const targets = results.filter((result) => result.reasons.includes("reverse_target"));
  if (targets.length === 0) return undefined;
  const answer = selectBestAnswerForChoices(targets.map((result) => result.state.value), choices)
    ?? targets[0]!.state.value;
  const matchedChoice = matchAnswerChoice(answer, choices);
  return {
    operation: "reverse_lookup",
    answer,
    confidence: 0.82,
    ...(matchedChoice ? { matchedChoice } : {}),
    usedStateKeys: uniqueStrings(results.map((result) => result.state.stateKey)),
    steps: [
      "entity profiles disabled; followed condition-to-subject links across states",
      `selected target attribute=${targetAttribute}`,
      ...targets.slice(0, 12).map((result) => `${result.state.condition.subject}.${result.state.condition.attribute} = ${result.state.value}`),
    ],
  };
}

function executeComparePlan(
  states: StructuredMemoryState[],
  plan: StructuredMemoryQueryPlan,
  choices?: Record<string, string>,
  useEntityProfiles = true,
): StructuredMemoryExecutionResult | undefined {
  const attribute = plan.targetAttribute ?? plan.query.attribute;
  if (!attribute) return undefined;

  if (!useEntityProfiles) {
    return executeComparePlanFromEvidence(states, plan, choices, []);
  }

  const profiles = buildStructuredEntityProfiles(states);
  const entityLabels = plan.entities && plan.entities.length > 0
    ? plan.entities
    : choices
      ? Object.values(choices)
      : [];
  const compared = uniqueProfileMatches(entityLabels.flatMap((label) => findProfilesByLabel(profiles, label)))
    .map((profile) => ({
      profile,
      field: bestProfileField(profile, attribute),
    }))
    .filter((row): row is { profile: StructuredEntityProfile; field: StructuredEntityProfileField } => Boolean(row.field));
  if (compared.length < 2) {
    return executeComparePlanFromEvidence(states, plan, choices, profiles);
  }

  const direction = inferComparisonDirection(plan);
  const ranked = compared
    .map((row) => ({
      ...row,
      comparable: comparableValueForField(row.field, plan),
    }))
    .filter((row) => row.comparable !== undefined)
    .sort((a, b) => direction === "min"
      ? Number(a.comparable) - Number(b.comparable)
      : Number(b.comparable) - Number(a.comparable));
  if (ranked.length < 2) {
    return executeComparePlanFromEvidence(states, plan, choices, profiles);
  }

  const winner = ranked[0]!;
  const hasTie = ranked.length > 1 && Number(ranked[0]!.comparable) === Number(ranked[1]!.comparable);
  const answerCandidates = hasTie
    ? ["Both the same", "same", "equal"]
    : uniqueStrings([winner.profile.displayName, ...winner.profile.aliases, winner.field.value]);
  const answer = selectBestAnswerForChoices(answerCandidates, choices) ?? winner.profile.displayName;
  const matchedChoice = matchAnswerChoice(answer, choices);
  return {
    operation: "compare",
    answer,
    confidence: 0.9,
    ...(matchedChoice ? { matchedChoice } : {}),
    usedStateKeys: uniqueStrings(compared.map((row) => row.field.stateKey)),
    steps: [
      `built ${profiles.length} entity profiles from structured states`,
      `matched ${compared.length} comparable entities for attribute=${attribute}`,
      `comparison direction=${direction}`,
      ...(hasTie ? [`detected tie on comparable value ${ranked[0]!.comparable}`] : []),
      ...ranked.slice(0, 10).map((row) => `${row.profile.displayName}.${row.field.attribute} = ${row.field.value}`),
    ],
  };
}

type EvidenceCompareRow = {
  label: string;
  state: StructuredMemoryState;
  value: string;
  comparable: number;
  evidence: string;
  score: number;
};

function executeComparePlanFromEvidence(
  states: StructuredMemoryState[],
  plan: StructuredMemoryQueryPlan,
  choices: Record<string, string> | undefined,
  profiles: StructuredEntityProfile[],
): StructuredMemoryExecutionResult | undefined {
  const attribute = plan.targetAttribute ?? plan.query.attribute;
  if (!attribute) return undefined;
  const labels = uniqueStrings((plan.entities && plan.entities.length > 0)
    ? plan.entities
    : choices
      ? Object.values(choices)
      : []);
  if (labels.length < 2) return undefined;

  const rows = labels
    .map((label) => bestEvidenceCompareRowForLabel(states, label, attribute, plan))
    .filter((row): row is EvidenceCompareRow => Boolean(row));
  if (rows.length < 2) return undefined;

  const direction = inferComparisonDirection(plan);
  const ranked = rows.sort((a, b) => direction === "min"
    ? a.comparable - b.comparable
    : b.comparable - a.comparable);
  const winner = ranked[0]!;
  const hasTie = ranked.length > 1 && ranked[0]!.comparable === ranked[1]!.comparable;
  const answerCandidates = hasTie
    ? ["Both the same", "same", "equal"]
    : uniqueStrings([winner.label, winner.value]);
  const answer = selectBestAnswerForChoices(answerCandidates, choices) ?? winner.label;
  const matchedChoice = matchAnswerChoice(answer, choices);
  return {
    operation: "compare",
    answer,
    confidence: 0.82,
    ...(matchedChoice ? { matchedChoice } : {}),
    usedStateKeys: uniqueStrings(rows.map((row) => row.state.stateKey)),
    steps: [
      `built ${profiles.length} entity profiles from structured states`,
      `profile comparison was incomplete; used evidence-linked fallback`,
      `matched ${rows.length} evidence-linked entities for attribute=${attribute}`,
      `comparison direction=${direction}`,
      ...(hasTie ? [`detected tie on comparable value ${ranked[0]!.comparable}`] : []),
      ...ranked.slice(0, 10).map((row) => `${row.label}.${attribute} = ${row.value} (${row.comparable})`),
    ],
  };
}

function bestEvidenceCompareRowForLabel(
  states: StructuredMemoryState[],
  label: string,
  attribute: string,
  plan: StructuredMemoryQueryPlan,
): EvidenceCompareRow | undefined {
  const rows: EvidenceCompareRow[] = [];
  for (const state of states) {
    if (!areCompatibleAttributes(attribute, state.condition.attribute)) continue;
    const snippets = evidenceSnippetsForState(state);
    const matchedSnippet = snippets.find((snippet) => textMatchesEntityLabel(snippet, label));
    if (!matchedSnippet) continue;
    const comparable = comparableValueForStateEvidence(state, matchedSnippet, plan);
    if (comparable === undefined) continue;
    const labelComparable = comparableValueForText(label, attribute, plan);
    if (labelComparable !== undefined && Math.abs(comparable - labelComparable) > 0.0001) continue;
    rows.push({
      label,
      state,
      value: state.value,
      comparable,
      evidence: matchedSnippet,
      score: evidenceCompareMatchScore(state, matchedSnippet, label),
    });
  }
  return rows.sort((a, b) => b.score - a.score || b.state.confidence - a.state.confidence)[0];
}

function evidenceSnippetsForState(state: StructuredMemoryState): string[] {
  return uniqueStrings([
    state.condition.subject,
    humanizeSubject(state.condition.subject),
    state.value,
    state.canonicalValue,
    ...state.history.flatMap((item) => [
      item.value,
      item.canonicalValue,
      item.evidence,
    ]),
  ].filter(Boolean));
}

function textMatchesEntityLabel(text: string, label: string): boolean {
  const normalizedText = normalizeText(text);
  const normalizedLabel = normalizeText(label);
  if (!normalizedText || !normalizedLabel) return false;
  if (normalizedText.includes(normalizedLabel) || normalizedLabel.includes(normalizedText)) return true;
  const labelTokens = tokenSet(label);
  const textTokens = tokenSet(text);
  const minimum = Math.min(2, Math.max(1, labelTokens.size));
  return overlapCount(labelTokens, textTokens) >= minimum;
}

function evidenceCompareMatchScore(state: StructuredMemoryState, evidence: string, label: string): number {
  const normalizedEvidence = normalizeText(evidence);
  const normalizedLabel = normalizeText(label);
  let score = 0;
  if (normalizedEvidence === normalizedLabel) score += 100;
  else if (normalizedEvidence.includes(normalizedLabel) || normalizedLabel.includes(normalizedEvidence)) score += 70;
  score += overlapCount(tokenSet(label), tokenSet(evidence)) * 8;
  if (state.condition.subject !== "user" && state.condition.subject !== "event") score += 4;
  return score;
}

function comparableValueForStateEvidence(
  state: StructuredMemoryState,
  evidence: string,
  plan: StructuredMemoryQueryPlan,
): number | undefined {
  const field: StructuredEntityProfileField = {
    attribute: state.condition.attribute,
    value: state.value,
    canonicalValue: state.canonicalValue,
    evidence,
    sourceTurnId: state.history[0]?.sourceTurnId ?? "",
    stateKey: state.stateKey,
    confidence: state.confidence,
    lastSeenAt: state.lastSeenAt,
    countable: true,
    countableReason: "evidence_compare_fallback",
  };
  return comparableValueForField(field, plan)
    ?? comparableValueForText(evidence, state.condition.attribute, plan);
}

function profileMatchesSubject(profile: StructuredEntityProfile, subject: string): boolean {
  if (profileSubjectMatchScore(profile, subject) >= 1) return true;
  return false;
}

function profileSubjectMatchScore(profile: StructuredEntityProfile, subject: string): number {
  if (profile.subject === subject || areCompatibleSubjects(subject, profile.subject)) return 100;
  const normalizedSubject = normalizeText(subject);
  const candidates = [profile.displayName, profile.subject, ...profile.aliases].map(normalizeText).filter(Boolean);
  if (candidates.some((candidate) => candidate === normalizedSubject)) return 90;
  if (candidates.some((candidate) => candidate.includes(normalizedSubject) || normalizedSubject.includes(candidate))) return 55;
  const subjectTokens = tokenSet(humanizeSubject(subject));
  const profileTokens = tokenSet([profile.displayName, profile.subject, ...profile.aliases].join(" "));
  const overlap = overlapCount(subjectTokens, profileTokens);
  if (overlap >= Math.min(2, Math.max(1, subjectTokens.size))) return 20 + overlap;
  return 0;
}

function findProfilesByLabel(profiles: StructuredEntityProfile[], label: string): StructuredEntityProfile[] {
  const normalizedLabel = normalizeText(label);
  const labelTokens = tokenSet(label);
  if (!normalizedLabel) return [];
  return profiles
    .filter((profile) => {
      const candidates = [profile.displayName, profile.subject, ...profile.aliases].map(normalizeText);
      if (candidates.some((candidate) => candidate === normalizedLabel || candidate.includes(normalizedLabel) || normalizedLabel.includes(candidate))) {
        return true;
      }
      const profileTokens = tokenSet(candidates.join(" "));
      return overlapCount(labelTokens, profileTokens) >= Math.min(2, Math.max(1, labelTokens.size));
    })
    .sort((a, b) => profileLabelMatchScore(b, label) - profileLabelMatchScore(a, label));
}

function profileLabelMatchScore(profile: StructuredEntityProfile, label: string): number {
  const normalizedLabel = normalizeText(label);
  const values = [profile.displayName, profile.subject, ...profile.aliases].map(normalizeText);
  if (values.some((value) => value === normalizedLabel)) return 100;
  if (values.some((value) => value.includes(normalizedLabel) || normalizedLabel.includes(value))) return 80;
  return overlapCount(tokenSet(label), tokenSet(values.join(" ")));
}

function uniqueProfileMatches(profiles: StructuredEntityProfile[]): StructuredEntityProfile[] {
  const byId = new Map<string, StructuredEntityProfile>();
  for (const profile of profiles) {
    byId.set(profile.entityId, profile);
  }
  return [...byId.values()];
}

function matchingProfileFieldsForCondition(
  profile: StructuredEntityProfile,
  condition: StructuredMemoryConditionPredicate,
  allProfiles: StructuredEntityProfile[],
): StructuredEntityProfileField[] {
  if (condition.attribute === "name") {
    return profileMatchesSubject(profile, normalizeSlug(condition.value))
      ? [{
        attribute: "name",
        value: profile.displayName,
        canonicalValue: normalizeText(profile.displayName),
        evidence: profile.aliases.join(" | "),
        sourceTurnId: "",
        stateKey: profile.stateKeys[0] ?? profile.entityId,
        confidence: profile.confidence,
        lastSeenAt: profile.updatedAt,
        countable: true,
        countableReason: "synthetic_name_match",
      }]
      : [];
  }
  const filter: StructuredMemoryAggregateFilter = {
    attribute: condition.attribute,
    operator: "=",
    value: condition.value,
  };
  return profileFieldsForAttribute(profile, condition.attribute)
    .filter((field) => aggregateFieldMatches(field, filter)
      || conditionFieldTextMatches(field, condition)
      || (filter.operator === "same_month_as_user" && aggregateProfileMatches(profile, filter, allProfiles)));
}

function conditionFieldTextMatches(
  field: StructuredEntityProfileField,
  condition: StructuredMemoryConditionPredicate,
): boolean {
  const fieldValues = [
    field.value,
    field.canonicalValue,
    canonicalizeValue(field.value, condition.attribute),
    field.evidence,
  ].map(normalizeText).filter(Boolean);
  const expectedValues = [
    condition.value,
    condition.canonicalValue,
  ].map(normalizeText).filter(Boolean);
  for (const expected of expectedValues) {
    if (fieldValues.some((value) => value === expected || value.includes(expected) || expected.includes(value))) return true;
  }
  const fieldTokens = tokenSet(fieldValues.join(" "));
  return overlapCount(condition.tokens, fieldTokens) >= Math.min(2, Math.max(1, condition.tokens.size));
}

function bestProfileField(profile: StructuredEntityProfile, attribute: string): StructuredEntityProfileField | undefined {
  return profileFieldsForAttribute(profile, attribute)
    .sort((a, b) => b.confidence - a.confidence || b.lastSeenAt.localeCompare(a.lastSeenAt))[0];
}

function comparableValueForField(field: StructuredEntityProfileField, plan: StructuredMemoryQueryPlan): number | undefined {
  if (field.attribute === "education") return educationRank(field.value) ?? educationRank(field.canonicalValue);
  if (field.attribute === "birthday") {
    if (plan.query.tokens.has("month") && !plan.query.tokens.has("year")) {
      return monthDayPartsFromValue(field.value)?.day ?? monthDayPartsFromValue(field.canonicalValue)?.day;
    }
    return monthDayNumberFromValue(field.value) ?? monthDayNumberFromValue(field.canonicalValue);
  }
  return comparableValueForText(field.value, field.attribute, plan)
    ?? comparableValueForText(field.canonicalValue, field.attribute, plan)
    ?? comparableValueForText(field.evidence, field.attribute, plan);
}

function comparableValueForText(
  value: string,
  attribute: string,
  plan: StructuredMemoryQueryPlan,
): number | undefined {
  const targetAttribute = plan.targetAttribute ?? plan.query.attribute ?? attribute;
  if (attribute === "duration" || targetAttribute === "duration") {
    return durationNumberFromValue(value) ?? numberFromValue(value);
  }
  return numberFromValue(value);
}

function monthDayNumberFromValue(value: string): number | undefined {
  const parts = monthDayPartsFromValue(value);
  if (!parts) {
    const month = monthFromValue(value);
    return month ? month * 100 : undefined;
  }
  return parts.month * 100 + parts.day;
}

function monthDayPartsFromValue(value: string): { month: number; day: number } | undefined {
  const canonical = canonicalizeMonthDay(value);
  const match = canonical.match(/^(\d{2})-(\d{2})$/u);
  if (!match?.[1] || !match[2]) return undefined;
  return {
    month: Number(match[1]),
    day: Number(match[2]),
  };
}

function educationRank(value: string): number | undefined {
  const canonical = canonicalizeValue(value, "education") || normalizeText(value);
  if (canonical === "high_school") return 1;
  if (canonical === "associate_degree") return 2;
  if (canonical === "bachelor") return 3;
  if (canonical === "master") return 4;
  if (canonical === "phd") return 5;
  return undefined;
}

function inferComparisonDirection(plan: StructuredMemoryQueryPlan): "min" | "max" {
  const tokens = plan.query.tokens;
  if (tokens.has("lower") || tokens.has("less") || tokens.has("shorter") || tokens.has("younger") || tokens.has("earlier") || tokens.has("first")) return "min";
  return "max";
}

function selectBestAnswerForChoices(values: string[], choices?: Record<string, string>): string | undefined {
  const uniqueValues = uniqueStrings(values);
  if (!choices) return uniqueValues[0];
  for (const value of uniqueValues) {
    const matched = matchAnswerChoice(value, choices);
    if (matched) return matched.value;
  }
  return uniqueValues[0];
}

function executeAggregatePlan(
  states: StructuredMemoryState[],
  plan: StructuredMemoryQueryPlan,
  choices?: Record<string, string>,
  useEntityProfiles = true,
): StructuredMemoryExecutionResult | undefined {
  const multiResult = executeMultiAggregatePlan(states, plan, choices, useEntityProfiles);
  if (multiResult) return multiResult;
  return executeSingleAggregatePlan(states, plan, choices, useEntityProfiles);
}

function executeSingleAggregatePlan(
  states: StructuredMemoryState[],
  plan: StructuredMemoryQueryPlan,
  choices?: Record<string, string>,
  useEntityProfiles = true,
): StructuredMemoryExecutionResult | undefined {
  const aggregate = plan.aggregate;
  const attribute = aggregate?.attribute ?? plan.targetAttribute;
  if (!aggregate || aggregate.function !== "count") return undefined;

  const profileResult = useEntityProfiles
    ? executeAggregatePlanWithProfiles(buildStructuredEntityProfiles(states), plan, choices)
    : undefined;
  if (profileResult) return profileResult;

  if (!attribute) return undefined;

  const candidates = states.filter((state) => areCompatibleAttributes(attribute, state.condition.attribute));
  if (candidates.length === 0) return undefined;

  const matched = candidates.filter((state) => aggregateStateMatches(state, aggregate));
  const unit = aggregateAnswerUnit(plan);
  const answer = formatAggregateCountAnswer(matched.length, unit);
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

function executeMultiAggregatePlan(
  states: StructuredMemoryState[],
  plan: StructuredMemoryQueryPlan,
  choices?: Record<string, string>,
  useEntityProfiles = true,
): StructuredMemoryExecutionResult | undefined {
  const rawText = plan.query.rawText;
  if (!rawText) return undefined;
  const parts = splitAggregateQuestionParts(rawText);
  if (parts.length < 2) return undefined;

  const subResults: StructuredMemoryExecutionResult[] = [];
  for (const part of parts) {
    const subPlan = inferStructuredMemoryQueryPlan({ question: part, choices });
    if (subPlan.operation !== "aggregate" || !subPlan.aggregate) return undefined;
    const result = executeSingleAggregatePlan(states, subPlan, choices, useEntityProfiles);
    if (!result?.answer) return undefined;
    subResults.push(result);
  }
  if (subResults.length < 2) return undefined;

  const answer = subResults.map((result) => result.answer).join("; ");
  const matchedChoice = matchAnswerChoice(answer, choices);
  return {
    operation: "aggregate",
    answer,
    confidence: subResults.every((result) => result.confidence >= 0.9) ? 0.94 : 0.82,
    ...(matchedChoice ? { matchedChoice } : {}),
    usedStateKeys: uniqueStrings(subResults.flatMap((result) => result.usedStateKeys)),
    steps: [
      `split aggregate question into ${parts.length} independent subqueries`,
      ...subResults.flatMap((result, index) => [
        `subquery ${index + 1}: ${parts[index]}`,
        `subanswer ${index + 1}: ${result.answer}`,
        ...result.steps.slice(0, 5).map((step) => `  ${step}`),
      ]),
    ],
    ...(subResults.some((result) => result.warnings?.length)
      ? { warnings: uniqueStrings(subResults.flatMap((result) => result.warnings ?? [])) }
      : {}),
  };
}

function splitAggregateQuestionParts(text: string): string[] {
  const normalized = normalizeWhitespace(text).replace(/\?+\s*$/u, "");
  const parts = normalized
    .split(/\?\s*(?:Additionally|Also|Plus|Moreover|Furthermore),?\s*/iu)
    .map((part) => normalizeWhitespace(part).replace(/^(?:Additionally|Also|Plus|Moreover|Furthermore),?\s+/iu, ""))
    .filter(Boolean);
  if (parts.length < 2) return [];
  return parts.filter((part) => {
    const partText = normalizeText(part);
    return includesTerm(partText, "how many") || includesTerm(partText, "number of") || includesTerm(partText, "count of");
  });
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

  const sqliteResult = executeAggregatePlanWithSqliteProfiles(profiles, plan, filters, choices);
  if (sqliteResult) return sqliteResult;

  const candidates = countableAggregateProfiles(profiles);
  const matched = candidates.filter((profile) => filters.every((filter) => aggregateProfileMatches(profile, filter, profiles)));
  const unit = aggregateAnswerUnit(plan);
  const answer = formatAggregateCountAnswer(matched.length, unit);
  const usedStateKeys = uniqueStrings(matched.flatMap((profile) => profile.stateKeys));
  const audit = buildAggregateExecutionAudit(profiles, candidates, matched, filters);
  return {
    operation: "aggregate",
    answer,
    confidence: 0.95,
    matchedChoice: matchAnswerChoice(answer, choices),
    usedStateKeys,
    steps: [
      `built ${profiles.length} entity profiles from structured states`,
      `selected ${candidates.length} countable ${unit} profiles`,
      `applied filters: ${filters.map(renderAggregateFilter).join("; ")}`,
      `matched ${matched.length} profiles`,
      ...matched.slice(0, 20).map((profile) => renderEntityProfileMatch(profile, filters)),
    ],
    aggregateAudit: audit,
    ...(matched.length === 0 ? { warnings: ["no entity profiles matched aggregate filters"] } : {}),
  };
}

function executeAggregatePlanWithSqliteProfiles(
  profiles: StructuredEntityProfile[],
  plan: StructuredMemoryQueryPlan,
  filters: StructuredMemoryAggregateFilter[],
  choices?: Record<string, string>,
): StructuredMemoryExecutionResult | undefined {
  if (filters.length === 0) return undefined;
  const candidates = countableAggregateProfiles(profiles);
  const sqliteProfiles = profiles.filter((profile) => profile.subject === "user" || candidates.some((candidate) => candidate.entityId === profile.entityId));
  let db: DatabaseSync | undefined;
  try {
    db = new DatabaseSync(":memory:");
    initializeAggregateSqlite(db);
    insertEntityProfilesIntoSqlite(db, sqliteProfiles);
    const query = compileAggregateSqliteQuery(filters);
    if (!query) return undefined;
    const rows = db.prepare(query.sql).all(...query.params) as Array<{ entity_id: string }>;
    const matchedIds = new Set(rows.map((row) => row.entity_id));
    const matched = candidates.filter((profile) => matchedIds.has(profile.entityId));
    const unit = aggregateAnswerUnit(plan);
    const answer = formatAggregateCountAnswer(matched.length, unit);
    const audit = buildAggregateExecutionAudit(profiles, candidates, matched, filters);
    return {
      operation: "aggregate",
      answer,
      confidence: 0.96,
      matchedChoice: matchAnswerChoice(answer, choices),
      usedStateKeys: uniqueStrings(matched.flatMap((profile) => profile.stateKeys)),
      steps: [
        `built ${profiles.length} entity profiles from structured states`,
        `selected ${candidates.length} countable ${unit} profiles`,
        "loaded countable entity profiles into in-memory SQLite",
        `executed SQL aggregate filters: ${filters.map(renderAggregateFilter).join("; ")}`,
        `matched ${matched.length} profiles`,
        ...matched.slice(0, 20).map((profile) => renderEntityProfileMatch(profile, filters)),
      ],
      aggregateAudit: audit,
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
        if (!field.countable) continue;
        insertFact.run(
          profile.entityId,
          attribute,
          field.value,
          field.canonicalValue,
          normalizeText(`${field.value} ${field.canonicalValue}`),
          normalizeLocationText(`${field.value} ${field.canonicalValue}`),
          firstLocationToken(normalizeLocationText(field.value)),
          canonicalizeValue(field.value, "education") || field.canonicalValue,
          numericValueForSql(attribute, field.value, field.canonicalValue) ?? null,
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

  if (isNumericAggregateAttribute(filter.attribute)) {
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
    const numbers = numericListFromFilterValue(filter.value, filter.attribute);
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
  const number = aggregateComparableNumber(filter.attribute, filter.value, filter.value);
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
  const values = filter.value === "bachelor_or_higher"
    ? ["bachelor", "master", "phd"]
    : filter.value === "advanced_degree"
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
    const terms = regionLocationTerms(filter.value).map(normalizeLocationText);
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

  const fields = profileFieldsForAttribute(profile, filter.attribute, { countableOnly: true });
  if (fields.length === 0) return false;
  return fields.some((field) => aggregateFieldMatches(field, filter));
}

function aggregateFieldMatches(field: StructuredEntityProfileField, filter: StructuredMemoryAggregateFilter): boolean {
  if (isNumericAggregateAttribute(filter.attribute) || isNumericAggregateAttribute(field.attribute)) {
    if (filter.operator === "in") {
      const value = aggregateComparableNumber(field.attribute, field.value, field.canonicalValue);
      if (value === undefined) return false;
      return numericListFromFilterValue(filter.value, filter.attribute).includes(value);
    }
    return compareNumbers(
      aggregateComparableNumber(field.attribute, field.value, field.canonicalValue),
      filter.operator,
      aggregateComparableNumber(filter.attribute, filter.value, filter.value),
    );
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
    const filterEducation = filter.value === "bachelor_or_higher"
      ? "bachelor_or_higher"
      : filter.value === "advanced_degree"
      ? "advanced_degree"
      : canonicalizeValue(filter.value, "education") || filter.value;
    if (filterEducation === "bachelor_or_higher") return educationRank(fieldEducation) !== undefined && educationRank(fieldEducation)! >= 3;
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

function aggregateComparableNumber(attribute: string, value: string, canonicalValue: string): number | undefined {
  if (attribute === "duration") {
    return durationNumberFromValue(value) ?? durationNumberFromValue(canonicalValue) ?? numberFromValue(value) ?? numberFromValue(canonicalValue);
  }
  return numberFromValue(value) ?? numberFromValue(canonicalValue);
}

function numericListFromFilterValue(value: string, attribute = ""): number[] {
  const numbers = [...value.matchAll(/\d+(?:\.\d+)?/gu)]
    .map((match) => Number(match[0]))
    .filter((number) => Number.isFinite(number));
  const comparable = aggregateComparableNumber(attribute, value, value);
  if (comparable !== undefined) numbers.push(comparable);
  return uniqueNumbers(numbers);
}

function profileFieldsForAttribute(
  profile: StructuredEntityProfile,
  attribute: string,
  options: { countableOnly?: boolean } = {},
): StructuredEntityProfileField[] {
  const fields: StructuredEntityProfileField[] = [];
  for (const [profileAttribute, values] of Object.entries(profile.fields)) {
    if (areCompatibleAttributes(attribute, profileAttribute)) {
      fields.push(...(options.countableOnly ? values.filter((field) => field.countable) : values));
    }
  }
  return fields;
}

function firstProfileMonth(profile: StructuredEntityProfile | undefined, attribute: string): number | undefined {
  if (!profile) return undefined;
  for (const field of profileFieldsForAttribute(profile, attribute, { countableOnly: true })) {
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
  return regionLocationTerms(region).some((term) => includesTerm(text, term));
}

function regionLocationTerms(region: string): string[] {
  if (region === "east_coast") return EAST_COAST_LOCATION_TERMS;
  if (region === "west_coast") return WEST_COAST_LOCATION_TERMS;
  if (region === "southeast_us") return SOUTHEAST_US_LOCATION_TERMS;
  if (region === "southern_us") return SOUTHERN_US_LOCATION_TERMS;
  return [region];
}

function legacyAggregateFilters(aggregate: NonNullable<StructuredMemoryQueryPlan["aggregate"]>): StructuredMemoryAggregateFilter[] {
  if (!aggregate.attribute || !aggregate.operator || !aggregate.value) return [];
  return [{
    attribute: aggregate.attribute,
    operator: aggregate.operator,
    value: aggregate.value,
  }];
}

function aggregateAnswerUnit(plan: StructuredMemoryQueryPlan): "person" | "event" {
  const aggregate = plan.aggregate;
  const attributes = [
    aggregate?.attribute,
    plan.targetAttribute,
    ...(aggregate?.filters ?? []).map((filter) => filter.attribute),
  ].filter(Boolean) as string[];
  if (attributes.some((attribute) => EVENT_PROFILE_ATTRIBUTES.has(attribute))) return "event";
  if ((aggregate?.filters ?? []).some((filter) => filter.attribute === "__relation_group" && filter.value === "event")) return "event";
  const tokens = plan.query.tokens;
  if (tokens.has("event") || tokens.has("events") || tokens.has("festival") || tokens.has("festivals")
    || tokens.has("conference") || tokens.has("conferences") || tokens.has("expo") || tokens.has("expos")) {
    return "event";
  }
  return "person";
}

function formatAggregateCountAnswer(count: number, unit: "person" | "event"): string {
  if (unit === "event") return `${count} ${count === 1 ? "event" : "events"}`;
  return `${count} ${count === 1 ? "person" : "people"}`;
}

function numericValueForSql(attribute: string, value: string, canonicalValue: string): number | undefined {
  if (attribute === "duration") {
    return durationNumberFromValue(value) ?? durationNumberFromValue(canonicalValue) ?? numberFromValue(value) ?? numberFromValue(canonicalValue);
  }
  return numberFromValue(value) ?? numberFromValue(canonicalValue);
}

function isNumericAggregateAttribute(attribute: string): boolean {
  return attribute === "age" || attribute === "height" || attribute === "attendance" || attribute === "duration";
}

function uniqueAggregateFilters(filters: StructuredMemoryAggregateFilter[]): StructuredMemoryAggregateFilter[] {
  const byKey = new Map<string, StructuredMemoryAggregateFilter>();
  for (const filter of filters) {
    byKey.set(`${filter.attribute}:${filter.operator}:${filter.value}`, filter);
  }
  return [...byKey.values()];
}

function countableAggregateProfiles(profiles: StructuredEntityProfile[]): StructuredEntityProfile[] {
  return profiles.filter((profile) => {
    if (profile.subject === "user") return false;
    if (!profileHasConcreteIdentity(profile)) return false;
    return Object.values(profile.fields).some((fields) => fields.some((field) => field.countable));
  });
}

function profileHasConcreteIdentity(profile: StructuredEntityProfile): boolean {
  if (profile.fields.name?.some((field) => field.countable && !isUnknownValue(field.value))) return true;
  const subject = normalizeSlug(profile.subject);
  if (GENERIC_RELATION_SUBJECTS.has(subject)) return false;
  const subjectParts = subject.split("_").filter(Boolean);
  if (subjectParts.length >= 2) return true;
  return profile.aliases.some((alias) => {
    const tokens = normalizeText(alias).split(/\s+/u).filter(Boolean);
    return tokens.length >= 2 && !GENERIC_RELATION_SUBJECTS.has(normalizeSlug(alias));
  });
}

function buildAggregateExecutionAudit(
  profiles: StructuredEntityProfile[],
  candidates: StructuredEntityProfile[],
  matched: StructuredEntityProfile[],
  filters: StructuredMemoryAggregateFilter[],
): StructuredAggregateExecutionAudit {
  const candidateIds = new Set(candidates.map((profile) => profile.entityId));
  const matchedIds = new Set(matched.map((profile) => profile.entityId));
  const excluded = profiles.filter((profile) => profile.subject !== "user" && !candidateIds.has(profile.entityId));
  return {
    filters: filters.map(renderAggregateFilter),
    totalProfiles: profiles.filter((profile) => profile.subject !== "user").length,
    countableProfiles: candidates.length,
    matchedProfiles: matched.length,
    excludedProfiles: excluded.length,
    matched: matched.slice(0, 50).map((profile) => aggregateAuditRow(profile, filters, "matched")),
    excludedSample: [
      ...excluded.slice(0, 10).map((profile) => aggregateAuditRow(profile, filters, profileExclusionReason(profile))),
      ...candidates.filter((profile) => !matchedIds.has(profile.entityId)).slice(0, 10).map((profile) => (
        aggregateAuditRow(profile, filters, "countable_but_filter_not_matched")
      )),
    ].slice(0, 20),
  };
}

function aggregateAuditRow(
  profile: StructuredEntityProfile,
  filters: StructuredMemoryAggregateFilter[],
  reason: string,
): StructuredAggregateProfileAuditRow {
  const fields = uniqueFieldsForAudit(filters
    .filter((filter) => !filter.attribute.startsWith("__"))
    .flatMap((filter) => profileFieldsForAttribute(profile, filter.attribute))
    .concat(profile.fields.name ?? []));
  return {
    entityId: profile.entityId,
    displayName: profile.displayName,
    subject: profile.subject,
    relationTags: profile.relationTags,
    reason,
    matchedFields: fields.slice(0, 12).map((field) => ({
      attribute: field.attribute,
      value: field.value,
      canonicalValue: field.canonicalValue,
      stateKey: field.stateKey,
      sourceTurnId: field.sourceTurnId,
      confidence: field.confidence,
      evidence: compactEvidence(field.evidence),
    })),
  };
}

function uniqueFieldsForAudit(fields: StructuredEntityProfileField[]): StructuredEntityProfileField[] {
  const byKey = new Map<string, StructuredEntityProfileField>();
  for (const field of fields) {
    byKey.set(`${field.stateKey}:${field.value}:${field.sourceTurnId}`, field);
  }
  return [...byKey.values()];
}

function profileExclusionReason(profile: StructuredEntityProfile): string {
  const reasons = uniqueStrings(Object.values(profile.fields)
    .flat()
    .filter((field) => !field.countable)
    .map((field) => field.countableReason));
  return reasons.length > 0 ? `not_countable:${reasons.join(",")}` : "not_countable:no_countable_fields";
}

function renderAggregateFilter(filter: StructuredMemoryAggregateFilter): string {
  return `${filter.attribute} ${filter.operator} ${filter.value}`;
}

function renderEntityProfileMatch(profile: StructuredEntityProfile, filters: StructuredMemoryAggregateFilter[]): string {
  const values = filters
    .filter((filter) => !filter.attribute.startsWith("__"))
    .flatMap((filter) => profileFieldsForAttribute(profile, filter.attribute, { countableOnly: true }).map((field) => `${field.attribute}=${field.value}@${field.sourceTurnId}`));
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
    .map((state) => transformStateValue(state, transform))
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
  transform: NonNullable<StructuredMemoryQueryPlan["transform"]>,
): string {
  const operation = transform.operation;
  const value = state.value;
  if (operation === "email_suffix" || operation === "email_domain") {
    const match = value.match(/@[\p{L}\p{N}.-]+\.[\p{L}]{2,}/u);
    return match?.[0]?.toLowerCase() ?? "";
  }
  if (operation === "digit_sum") {
    return digitSumFromValue(value, transform.digitCount) ?? "";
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

function digitSumFromValue(value: string, digitCount?: number): string | undefined {
  const digits = normalizeWhitespace(value).replace(/\D/gu, "");
  if (!digits) return undefined;
  const selected = digitCount && digitCount > 0 ? digits.slice(-digitCount) : digits;
  if (!selected) return undefined;
  const sum = [...selected].reduce((total, digit) => total + Number(digit), 0);
  return Number.isFinite(sum) ? String(sum) : undefined;
}

function numberWordOrDigits(value: string): number | undefined {
  const normalized = normalizeText(value);
  if (/^\d+$/u.test(normalized)) return Number(normalized);
  return SMALL_NUMBER_WORDS[normalized] ?? TENS_NUMBER_WORDS[normalized];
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
  const answerCount = countAnswerNumber(answer);
  if (answerCount !== undefined) {
    for (const [key, value] of Object.entries(choices)) {
      const choiceCount = countAnswerNumber(value);
      if (choiceCount !== undefined && choiceCount === answerCount) {
        return { key, value };
      }
    }
    return undefined;
  }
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

function countAnswerNumber(value: string): number | undefined {
  const match = value.toLowerCase().match(/\b(\d+(?:\.\d+)?)\s*(?:people|persons?|person|events?|items?|entries|cases)\b/u);
  if (!match?.[1]) return undefined;
  const number = Number(match[1]);
  return Number.isFinite(number) ? number : undefined;
}

function aggregateStateMatches(
  state: StructuredMemoryState,
  aggregate: NonNullable<StructuredMemoryQueryPlan["aggregate"]>,
): boolean {
  if (!aggregate.operator || !aggregate.value) return true;
  const aggregateAttribute = aggregate.attribute ?? "";
  if (isNumericAggregateAttribute(aggregateAttribute) || isNumericAggregateAttribute(state.condition.attribute)) {
    return compareNumbers(
      aggregateComparableNumber(state.condition.attribute, state.value, state.canonicalValue),
      aggregate.operator,
      aggregateComparableNumber(aggregateAttribute, aggregate.value, aggregate.value),
    );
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
  const text = normalizeText(value);
  const match = text.match(/\b(\d+(?:\.\d+)?)\b/u);
  if (match?.[1]) {
    const number = Number(match[1]);
    if (Number.isFinite(number)) return number;
  }
  return numberFromWords(text);
}

function durationNumberFromValue(value: string): number | undefined {
  const text = normalizeText(value);
  if (!text) return undefined;
  const tokens = text.split(/\s+/u);
  for (let index = 0; index < tokens.length; index += 1) {
    const token = tokens[index] ?? "";
    const multiplier = durationUnitMultiplier(token);
    if (!multiplier) continue;
    const windowStart = Math.max(0, index - 5);
    const prefix = tokens.slice(windowStart, index).join(" ");
    const amount = numberFromValue(prefix);
    if (amount !== undefined) return amount * multiplier;
  }
  if (includesTerm(text, "whole week") || includesTerm(text, "a week")) return 7;
  return undefined;
}

function durationUnitMultiplier(token: string): number | undefined {
  if (token === "hour" || token === "hours") return 1 / 24;
  if (token === "day" || token === "days") return 1;
  if (token === "week" || token === "weeks") return 7;
  if (token === "month" || token === "months") return 30;
  if (token === "year" || token === "years") return 365;
  return undefined;
}

function numberFromWords(text: string): number | undefined {
  const tokens = normalizeText(text).split(/\s+/u).filter(Boolean);
  for (let start = 0; start < tokens.length; start += 1) {
    const parsed = parseNumberWordsFrom(tokens, start);
    if (parsed) return parsed.value;
  }
  return undefined;
}

function parseNumberWordsFrom(tokens: string[], start: number): { value: number; end: number } | undefined {
  let total = 0;
  let current = 0;
  let consumed = false;
  for (let index = start; index < tokens.length; index += 1) {
    const token = tokens[index] ?? "";
    if (token === "and") continue;
    if (token === "a" || token === "an") {
      current += 1;
      consumed = true;
      continue;
    }
    const small = SMALL_NUMBER_WORDS[token];
    if (small !== undefined) {
      current += small;
      consumed = true;
      continue;
    }
    const tens = TENS_NUMBER_WORDS[token];
    if (tens !== undefined) {
      current += tens;
      consumed = true;
      continue;
    }
    if (token === "hundred") {
      current = Math.max(1, current) * 100;
      consumed = true;
      continue;
    }
    if (token === "thousand") {
      total += Math.max(1, current) * 1000;
      current = 0;
      consumed = true;
      continue;
    }
    break;
  }
  if (!consumed) return undefined;
  return { value: total + current, end: start };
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
  if (plan.operation === "recommendation") {
    const domains = plan.recommendation?.domains.length ? plan.recommendation.domains.join(", ") : "items";
    return `Planner instruction: this is a recommendation-memory query. Identify items previously recommended to the user for domain=${domains}, then choose the option whose item set is best supported.`;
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

function evidenceAwareStateKey(fact: StructuredMemoryFact): string {
  const base = [fact.condition.subject, fact.condition.attribute, fact.condition.scope].join("::");
  const context = meaningfulStateContext(fact.condition.context ?? "");
  if (fact.condition.attribute === "time" && context.startsWith("event_")) {
    return `${base}::${context}`;
  }
  if (EVIDENCE_AWARE_SINGLE_VALUED_ATTRIBUTES.has(fact.condition.attribute)) {
    return base;
  }

  const target = semanticStateTargetSignature(fact);
  if (fact.kind !== "fact") {
    return [base, context, target].filter(Boolean).join("::");
  }
  if (EVIDENCE_AWARE_EPISODIC_ATTRIBUTES.has(fact.condition.attribute)) {
    return [base, sourceSessionKey(fact.sourceTurnId), target || fact.factId.slice(0, 12)].join("::");
  }
  return [base, context, target || fact.factId.slice(0, 12)].filter(Boolean).join("::");
}

function meaningfulStateContext(value: string): string {
  const context = normalizeSlug(value);
  if (!context) return "";
  if (/^(?:timestamp_)?\d{1,2}_\d{2}_(?:am|pm)_on_/u.test(context)) return "";
  if (/\b(?:january|february|march|april|may|june|july|august|september|october|november|december)_\d{4}\b/u.test(context)) return "";
  if (/^(?:today|yesterday|tomorrow|recently|currently|now|since_last_(?:talk|talked|conversation)|after_some_time)$/u.test(context)) return "";
  return context;
}

function sourceSessionKey(sourceTurnId: string): string {
  const match = normalizeWhitespace(sourceTurnId).match(/^([^:]+):/u);
  return normalizeSlug(match?.[1] ?? sourceTurnId) || "unknown_session";
}

function semanticStateTargetSignature(fact: StructuredMemoryFact): string {
  const tokens = normalizeText(fact.canonicalValue || fact.value)
    .split(/\s+/u)
    .filter(Boolean)
    .map(normalizeStateTargetToken)
    .filter((token) => !STATE_TARGET_STOPWORDS.has(token))
    .filter((token) => token.length > 1 || /^\d+$/u.test(token));
  const unique = [...new Set(tokens)].sort();
  return normalizeSlug(unique.slice(0, 10).join("_"));
}

function lexicallyEquivalentStateValues(left: StructuredMemoryFact, right: StructuredMemoryFact): boolean {
  const leftTokens = stateValueTokens(left);
  const rightTokens = stateValueTokens(right);
  if (leftTokens.size === 0 || rightTokens.size === 0) return false;
  let overlap = 0;
  for (const token of leftTokens) {
    if (rightTokens.has(token)) overlap += 1;
  }
  const union = new Set([...leftTokens, ...rightTokens]).size;
  const jaccard = overlap / Math.max(1, union);
  const containment = overlap / Math.max(1, Math.min(leftTokens.size, rightTokens.size));
  return jaccard >= 0.72 || (containment >= 0.9 && overlap >= 2);
}

function stateValueTokens(fact: StructuredMemoryFact): Set<string> {
  return new Set(
    normalizeText(fact.canonicalValue || fact.value)
      .split(/\s+/u)
      .filter(Boolean)
      .map(normalizeStateTargetToken)
      .filter((token) => !STATE_TARGET_STOPWORDS.has(token)),
  );
}

function normalizeStateTargetToken(value: string): string {
  if (value.length > 4 && value.endsWith("ies")) return `${value.slice(0, -3)}y`;
  if (value.length > 4 && value.endsWith("s") && !value.endsWith("ss")) return value.slice(0, -1);
  return value;
}

function deriveTemporalFacts(
  facts: StructuredMemoryFact[],
  sourceTimestamps: Record<string, string>,
): StructuredMemoryFact[] {
  const derived = new Map<string, StructuredMemoryFact>();
  for (const fact of facts) {
    const reference = parseReferenceDate(sourceTimestamps[fact.sourceTurnId] ?? fact.condition.context ?? "");
    if (!reference) continue;
    const resolved = resolveRelativeTime(`${fact.value} ${fact.evidence}`, reference);
    if (!resolved) continue;
    const key = `${fact.sourceTurnId}\n${fact.condition.subject}\n${resolved.canonical}`;
    if (derived.has(key)) continue;
    const context = `event_${normalizeSlug(fact.sourceTurnId)}`;
    const condition: StructuredMemoryCondition = {
      subject: fact.condition.subject,
      attribute: "time",
      scope: fact.condition.scope,
      context,
    };
    const factId = hashId(`derived_temporal\n${fact.factId}\n${resolved.canonical}`);
    derived.set(key, {
      factId,
      kind: "fact",
      condition,
      value: resolved.display,
      canonicalValue: resolved.canonical,
      evidence: fact.evidence,
      sourceTurnId: fact.sourceTurnId,
      sourceRole: fact.sourceRole,
      confidence: Number(Math.min(0.95, fact.confidence * 0.95).toFixed(4)),
      createdAt: fact.createdAt,
      stateKey: createStructuredStateKey(condition),
    });
  }
  return [...derived.values()];
}

function parseReferenceDate(value: string): Date | undefined {
  const normalized = normalizeText(value);
  const match = normalized.match(
    /\b(\d{1,2})\s+(january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sep|sept|october|oct|november|nov|december|dec)\s+(\d{4})\b/u,
  );
  if (!match) return undefined;
  const day = Number(match[1]);
  const month = MONTH_NAME_TO_NUMBER[match[2] ?? ""];
  const year = Number(match[3]);
  if (!month || !isValidMonthDay(month, day)) return undefined;
  return new Date(Date.UTC(year, month - 1, day));
}

function resolveRelativeTime(
  value: string,
  reference: Date,
): { display: string; canonical: string } | undefined {
  const text = normalizeText(value);
  if (!text) return undefined;
  if (includesTerm(text, "day before yesterday")) return resolvedDate(addUtcDays(reference, -2));
  if (includesTerm(text, "yesterday")) return resolvedDate(addUtcDays(reference, -1));
  if (includesTerm(text, "tomorrow")) return resolvedDate(addUtcDays(reference, 1));
  if (includesTerm(text, "today")) return resolvedDate(reference);

  const weekday = text.match(/\blast\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b/u);
  if (weekday?.[1]) return resolvedDate(previousWeekday(reference, WEEKDAY_INDEX[weekday[1]]!));

  const ago = text.match(/\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(days?|weeks?|months?|years?)\s+ago\b/u);
  if (ago?.[1] && ago[2]) {
    const amount = numberFromTemporalToken(ago[1]);
    if (amount > 0 && ago[2].startsWith("day")) return resolvedDate(addUtcDays(reference, -amount));
    if (amount > 0 && ago[2].startsWith("week")) return resolvedDate(addUtcDays(reference, -7 * amount));
    if (amount > 0 && ago[2].startsWith("month")) return resolvedMonth(addUtcMonths(reference, -amount));
    if (amount > 0 && ago[2].startsWith("year")) return resolvedYear(reference.getUTCFullYear() - amount);
  }
  if (includesTerm(text, "last month")) return resolvedMonth(addUtcMonths(reference, -1));
  if (includesTerm(text, "last year")) return resolvedYear(reference.getUTCFullYear() - 1);
  return undefined;
}

function addUtcDays(value: Date, days: number): Date {
  const result = new Date(value.getTime());
  result.setUTCDate(result.getUTCDate() + days);
  return result;
}

function addUtcMonths(value: Date, months: number): Date {
  const result = new Date(value.getTime());
  result.setUTCDate(1);
  result.setUTCMonth(result.getUTCMonth() + months);
  return result;
}

function previousWeekday(reference: Date, target: number): Date {
  const distance = (reference.getUTCDay() - target + 7) % 7 || 7;
  return addUtcDays(reference, -distance);
}

function resolvedDate(value: Date): { display: string; canonical: string } {
  const day = value.getUTCDate();
  const month = MONTH_NUMBER_TO_NAME[value.getUTCMonth() + 1]!;
  const year = value.getUTCFullYear();
  return {
    display: `${day} ${month} ${year}`,
    canonical: `${year}-${String(value.getUTCMonth() + 1).padStart(2, "0")}-${String(day).padStart(2, "0")}`,
  };
}

function resolvedMonth(value: Date): { display: string; canonical: string } {
  const month = value.getUTCMonth() + 1;
  const year = value.getUTCFullYear();
  return {
    display: `${MONTH_NUMBER_TO_NAME[month]} ${year}`,
    canonical: `${year}-${String(month).padStart(2, "0")}`,
  };
}

function resolvedYear(year: number): { display: string; canonical: string } {
  return { display: String(year), canonical: String(year) };
}

function numberFromTemporalToken(value: string): number {
  if (/^\d+$/u.test(value)) return Number(value);
  return TEMPORAL_NUMBER_WORDS[value] ?? 0;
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

const SEMANTIC_QUERY_STOPWORDS = new Set([
  "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for", "from",
  "had", "has", "have", "he", "her", "his", "how", "i", "in", "is", "it", "its", "me",
  "my", "of", "on", "or", "our", "she", "that", "the", "their", "them", "they", "this",
  "to", "was", "we", "were", "what", "when", "where", "which", "who", "why", "with", "you",
  "your",
]);

function scoreSemanticStateForPlan(
  state: StructuredMemoryState,
  plan: StructuredMemoryQueryPlan,
): StructuredMemoryRetrievalResult {
  const reasons: string[] = [];
  let score = 0;
  const queryText = [
    plan.query.rawText ?? "",
    plan.targetAttribute ?? "",
    ...(plan.entities ?? []),
    plan.query.condition?.attribute ?? "",
    plan.query.condition?.value ?? "",
  ].join(" ");
  const queryTokens = informativeSemanticTokens(queryText);
  const currentEvidence = state.history
    .filter((item) => item.effective !== false && item.canonicalValue === state.canonicalValue)
    .map((item) => item.evidence);
  const stateText = [
    state.condition.subject,
    humanizeSubject(state.condition.subject),
    state.condition.attribute,
    state.condition.context ?? "",
    state.value,
    state.canonicalValue,
    ...currentEvidence,
  ].join(" ");
  const stateTokens = informativeSemanticTokens(stateText);
  const overlap = overlapCount(queryTokens, stateTokens);
  if (overlap > 0) {
    const coverage = overlap / Math.max(1, queryTokens.size);
    score += overlap * 2 + coverage * 12;
    reasons.push(`semantic_overlap:${overlap}`);
    reasons.push(`semantic_coverage:${coverage.toFixed(3)}`);
  }

  if (plan.targetAttribute && areCompatibleAttributes(plan.targetAttribute, state.condition.attribute)) {
    score += 18;
    reasons.push(`semantic_target_attribute:${plan.targetAttribute}`);
  }
  const labels = queryPlanEntityLabels(plan);
  const labelMatch = bestQueryPlanLabelMatch(state, labels);
  if (labelMatch.score > 0) {
    score += labelMatch.score >= 48 ? 20 : 10;
    reasons.push(`semantic_entity:${labelMatch.label}`);
  }
  const condition = plan.query.condition;
  if (condition && areCompatibleAttributes(condition.attribute, state.condition.attribute)) {
    const valueScore = conditionValueScore(state, condition);
    if (valueScore > 0) {
      score += 20 + Math.min(15, valueScore);
      reasons.push(`semantic_condition:${condition.attribute}=${condition.canonicalValue}`);
    }
  }
  if (score <= 0) return { state, score: 0, reasons: [] };
  score += Math.min(2, state.confidence * 2);
  if (state.status === "conflicted") {
    score -= 2;
    reasons.push("conflicted");
  }
  return {
    state,
    score: Number(Math.max(0, score).toFixed(4)),
    reasons: uniqueStrings(["semantic_current_state", ...reasons]),
  };
}

function informativeSemanticTokens(text: string): Set<string> {
  return new Set([...tokenSet(text)].filter((token) => token.length > 1 && !SEMANTIC_QUERY_STOPWORDS.has(token)));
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
  const leadingAttribute = inferLeadingQuestionTargetAttribute(text);
  if (leadingAttribute) return leadingAttribute;
  const normalized = normalizeText(text);
  if (includesTerm(normalized, "what would their occupation") || includesTerm(normalized, "what would his occupation") || includesTerm(normalized, "what would her occupation")) {
    return "occupation";
  }

  const targetText = targetQuestionSegment(text);
  const eventAttribute = inferEventLookupAttribute(targetText);
  if (eventAttribute) return eventAttribute;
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

function inferLeadingQuestionTargetAttribute(text: string): string {
  const raw = normalizeWhitespace(text).replace(/[?]+$/u, "");
  const leadingQuestion = raw.match(/^for\s+.+?,\s*(.+)$/iu)?.[1] ?? raw;
  const normalized = normalizeText(leadingQuestion);
  if (/^where\b/u.test(normalized)) return "location";
  if (includesTerm(normalized, "what time") || includesTerm(normalized, "what is the time") || includesTerm(normalized, "when")) return "time";
  if (includesTerm(normalized, "what is the scale") || includesTerm(normalized, "how many people") || includesTerm(normalized, "attendance")) return "attendance";
  if (includesTerm(normalized, "what is the duration") || includesTerm(normalized, "how long")) return "duration";
  if (includesTerm(normalized, "what is the height")) return "height";
  if (includesTerm(normalized, "what is the age")) return "age";
  if (includesTerm(normalized, "contact number") || includesTerm(normalized, "phone number") || includesTerm(normalized, "phone")) return "contact_number";
  if (includesTerm(normalized, "email address") || includesTerm(normalized, "email")) return "email";
  return "";
}

function inferDirectEventLookupPlan(text: string): { subject: string; attribute: string } | undefined {
  const raw = normalizeWhitespace(text).replace(/[?]+$/u, "");
  const attribute = inferEventLookupAttribute(raw);
  if (!attribute) return undefined;
  const subject = extractDirectEventSubject(raw);
  if (!subject) return undefined;
  return {
    subject: canonicalizeSubject(subject),
    attribute,
  };
}

function inferEventLookupAttribute(text: string): string {
  const normalized = normalizeText(text);
  if (includesTerm(normalized, "taking place")
    || includesTerm(normalized, "take place")
    || includesTerm(normalized, "be held")
    || includesTerm(normalized, "located")
    || includesTerm(normalized, "location")
    || /^where\b/u.test(normalized)) {
    return "location";
  }
  if (includesTerm(normalized, "scale")
    || includesTerm(normalized, "how large")
    || includesTerm(normalized, "attendees")
    || includesTerm(normalized, "attendance")
    || includesTerm(normalized, "how many people")) {
    return "attendance";
  }
  if (includesTerm(normalized, "how long")
    || includesTerm(normalized, "duration")
    || includesTerm(normalized, "lasts")
    || includesTerm(normalized, "lasting")
    || includesTerm(normalized, "last for")) {
    return "duration";
  }
  if (includesTerm(normalized, "what time")
    || includesTerm(normalized, "start time")
    || includesTerm(normalized, "starts")
    || includesTerm(normalized, "start")) {
    return "time";
  }
  return "";
}

function extractDirectEventSubject(text: string): string {
  const raw = normalizeWhitespace(text).replace(/[?]+$/u, "");
  const patterns = [
    /\bwhere\s+(?:is|will)\s+(?:the\s+)?(.+?)\s+(?:taking\s+place|take\s+place|be\s+held|located)$/iu,
    /\bwhat\s+is\s+the\s+scale\s+of\s+(.+)$/iu,
    /\bhow\s+large\s+is\s+(.+?)(?:['’]s)?\s+scale$/iu,
    /\bhow\s+long\s+(?:does|will)\s+(?:the\s+)?(.+?)\s+(?:last|be)$/iu,
    /\bhow\s+long\s+is\s+the\s+duration\s+of\s+(.+)$/iu,
    /\bwhat\s+time\s+does\s+(.+?)\s+start$/iu,
    /\bwhat\s+time\s+is\s+(.+)$/iu,
  ];
  for (const pattern of patterns) {
    const match = raw.match(pattern);
    if (match?.[1]) return cleanEntityLabel(match[1]);
  }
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
  } else if (includesTerm(normalized, "larger scale") || includesTerm(normalized, "larger size")
    || includesTerm(normalized, "bigger scale") || includesTerm(normalized, "bigger event")
    || includesTerm(normalized, "more people") || includesTerm(normalized, "more attendees")
    || includesTerm(normalized, "larger crowd") || includesTerm(normalized, "larger attendance")) {
    attribute = "attendance";
  } else if (includesTerm(normalized, "lasts longer") || includesTerm(normalized, "last longer")
    || includesTerm(normalized, "longer duration") || includesTerm(normalized, "shorter duration")
    || includesTerm(normalized, "duration") || includesTerm(normalized, "which event lasts")) {
    attribute = "duration";
  } else if (includesTerm(normalized, "taller") || includesTerm(normalized, "shorter") || includesTerm(normalized, "height")) {
    attribute = "height";
  } else if (includesTerm(normalized, "older") || includesTerm(normalized, "younger") || includesTerm(normalized, "age")) {
    attribute = "age";
  } else if (includesTerm(normalized, "later in the year") || includesTerm(normalized, "earlier in the year")
    || includesTerm(normalized, "later in the month") || includesTerm(normalized, "earlier in the month")
    || includesTerm(normalized, "first in the calendar year") || includesTerm(normalized, "comes first in the calendar year")
    || includesTerm(normalized, "later birthday") || includesTerm(normalized, "earlier birthday")
    || includesTerm(normalized, "birthday is later") || includesTerm(normalized, "birthday is earlier")) {
    attribute = "birthday";
  } else if (includesTerm(normalized, "higher") || includesTerm(normalized, "lower") || includesTerm(normalized, "more") || includesTerm(normalized, "less")) {
    attribute = inferTargetAttribute(text);
  }
  if (!attribute) return undefined;

  const entities = inferComparisonEntities(text);
  const hasComparisonCue = includesTerm(normalized, "who has a higher")
    || includesTerm(normalized, "who has higher")
    || includesTerm(normalized, "which has a higher")
    || includesTerm(normalized, "larger scale")
    || includesTerm(normalized, "larger size")
    || includesTerm(normalized, "bigger scale")
    || includesTerm(normalized, "larger attendance")
    || includesTerm(normalized, "larger crowd")
    || includesTerm(normalized, "more attendees")
    || includesTerm(normalized, "more people")
    || includesTerm(normalized, "lasts longer")
    || includesTerm(normalized, "last longer")
    || includesTerm(normalized, "who is taller")
    || includesTerm(normalized, "who is shorter")
    || includesTerm(normalized, "who is older")
    || includesTerm(normalized, "who is younger")
    || includesTerm(normalized, "later in the year")
    || includesTerm(normalized, "earlier in the year")
    || includesTerm(normalized, "later in the month")
    || includesTerm(normalized, "earlier in the month")
    || includesTerm(normalized, "first in the calendar year")
    || includesTerm(normalized, "comes first in the calendar year")
    || /\b(?:higher|lower|more|less|larger|bigger|smaller|taller|shorter|older|younger|later|earlier|longer)\b/u.test(normalized);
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
    || includesTerm(normalized, "population of")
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
  const attendanceFilter = inferExactNumericAggregateFilter(text, "attendance");
  if (attendanceFilter) filters.push(attendanceFilter);
  const durationFilter = inferExactNumericAggregateFilter(text, "duration");
  if (durationFilter) filters.push(durationFilter);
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
  if (mentionsEventAggregate(normalized)) return { attribute: "__relation_group", operator: "=", value: "event" };
  const mentionsFamily = includesTerm(normalized, "family");
  const mentionsWork = includesTerm(normalized, "workplace")
    || includesTerm(normalized, "at work")
    || includesTerm(normalized, "coworker")
    || includesTerm(normalized, "coworkers")
    || includesTerm(normalized, "co worker")
    || includesTerm(normalized, "co workers")
    || includesTerm(normalized, "colleague")
    || includesTerm(normalized, "colleagues")
    || includesTerm(normalized, "subordinate")
    || includesTerm(normalized, "subordinates")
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
  if (includesTerm(normalized, "east coast")) return { attribute: "hometown", operator: "region", value: "east_coast" };
  if (includesTerm(normalized, "west coast") || includesTerm(normalized, "cities on the west coast")) {
    return { attribute: "hometown", operator: "region", value: "west_coast" };
  }
  if (includesTerm(normalized, "southeastern united states") || includesTerm(normalized, "southeast")) {
    return { attribute: "hometown", operator: "region", value: "southeast_us" };
  }
  if (includesTerm(normalized, "southern united states") || includesTerm(normalized, "the south")) {
    return { attribute: "hometown", operator: "region", value: "southern_us" };
  }

  const eventLocation = raw.match(/\b(?:events?|festivals?|conferences?|expos?|meetings?)\s+(?:that\s+)?(?:take\s+place|are\s+held|are\s+happening|happening|happen|located|based)\s+(?:in|at|out\s+of)\s+([^?]+)$/iu)
    ?? raw.match(/\b(?:take\s+place|taking\s+place|are\s+held|are\s+happening|happening|happen|located|based)\s+(?:in|at|out\s+of)\s+([^?]+)$/iu)
    ?? raw.match(/\b(?:location|venue)\s+(?:is|in|at)\s+([^?]+)$/iu);
  if (eventLocation?.[1] && mentionsEventAggregate(normalized)) {
    return { attribute: "location", operator: "contains", value: cleanConditionValue(eventLocation[1]) };
  }

  const workLocation = raw.match(/\b(?:work|works|based)\s+(?:in|out of)\s+([^?]+)$/iu)
    ?? raw.match(/\bwork[_\s-]?location\s+is\s+([^?]+)$/iu);
  if (workLocation?.[1]) return { attribute: "work_location", operator: "contains", value: cleanConditionValue(workLocation[1]) };

  const fromLocation = raw.match(/\bfrom\s+a\s+city\s+in\s+([^?]+)$/iu)
    ?? raw.match(/\bfrom\s+(?:the\s+state\s+of\s+)?([^?]+)$/iu)
    ?? raw.match(/\bhometown\s+in\s+([^?]+)$/iu);
  if (fromLocation?.[1]) return { attribute: "hometown", operator: "contains", value: cleanConditionValue(fromLocation[1]) };

  const liveLocation = raw.match(/\b(?:people|individuals|persons|family members|coworkers|colleagues)\s+(?:who\s+)?(?:live|lives|reside|resides)\s+in\s+([^?]+)$/iu)
    ?? raw.match(/\blive\s+in\s+([^?]+)$/iu)
    ?? raw.match(/\bpopulation\s+of\s+([^?]+)$/iu);
  if (liveLocation?.[1]) return { attribute: "hometown", operator: "contains", value: cleanConditionValue(liveLocation[1]) };
  return undefined;
}

function inferEducationAggregateFilter(text: string): NonNullable<NonNullable<StructuredMemoryQueryPlan["aggregate"]>["filters"]>[number] | undefined {
  const normalized = normalizeText(text);
  if (includesTerm(normalized, "bachelor") && (includesTerm(normalized, "or higher") || includesTerm(normalized, "or above"))) {
    return { attribute: "education", operator: "=", value: "bachelor_or_higher" };
  }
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
  attribute: "age" | "height" | "attendance" | "duration",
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
  if (attribute === "attendance") {
    if (!mentionsEventAggregate(normalized)) return undefined;
    const match = extractEventQuantityExpression(normalized, "(?:people|persons?|participants|attendees|guests|visitors)");
    if (match?.[1] && !/\b(?:above|below|over|under|more than|less than|fewer than|at least|at most|or)\b/u.test(normalized)) {
      return { attribute: "attendance", operator: "=", value: match[1] };
    }
  }
  if (attribute === "duration") {
    if (!mentionsEventAggregate(normalized)) return undefined;
    const match = extractEventQuantityExpression(normalized, "(?:hours?|days?|weeks?|months?)");
    if (match?.[1] && !/\b(?:above|below|over|under|more than|less than|fewer than|longer than|shorter than|at least|at most|or)\b/u.test(normalized)) {
      return { attribute: "duration", operator: "=", value: match[1] };
    }
  }
  return undefined;
}

function inferNumericThreshold(text: string): { attribute: string; operator: "<" | "<=" | ">" | ">=" | "="; value: string } | undefined {
  const normalized = normalizeText(text);
  const eventAttendance = inferEventNumericThreshold(normalized, "attendance");
  if (eventAttendance) return eventAttendance;
  const eventDuration = inferEventNumericThreshold(normalized, "duration");
  if (eventDuration) return eventDuration;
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

  const exceedHeight = normalized.match(/\b(?:exceed|exceeds|exceeding)\s+(?:a\s+)?(?:height\s+of\s+)?(\d+(?:\.\d+)?)\s*(?:cm|centimeters?)\b/u);
  if (exceedHeight?.[1]) {
    return {
      attribute: "height",
      operator: ">",
      value: `${exceedHeight[1]} cm`,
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

function inferEventNumericThreshold(
  normalized: string,
  attribute: "attendance" | "duration",
): { attribute: string; operator: "<" | "<=" | ">" | ">=" | "="; value: string } | undefined {
  if (!mentionsEventAggregate(normalized)) return undefined;
  const unitPattern = attribute === "attendance"
    ? "(?:people|persons?|participants|attendees|guests|visitors)"
    : "(?:hours?|days?|weeks?|months?)";
  const valuePattern = eventQuantityValuePattern(unitPattern);
  const below = normalized.match(new RegExp(`\\b(?:below|under|less than|fewer than|shorter than)\\s+${valuePattern}\\b`, "u"))
    ?? normalized.match(new RegExp(`\\b${valuePattern}\\s+or\\s+(?:below|under|less|fewer|shorter)\\b`, "u"));
  if (below?.[1]) return { attribute, operator: hasInclusiveLowerBoundCue(normalized) ? "<=" : "<", value: below[1] };

  const above = normalized.match(new RegExp(`\\b(?:above|over|more than|greater than|longer than)\\s+${valuePattern}\\b`, "u"))
    ?? normalized.match(new RegExp(`\\b${valuePattern}\\s+or\\s+(?:above|over|more|greater|longer)\\b`, "u"));
  if (above?.[1]) return { attribute, operator: hasInclusiveUpperBoundCue(normalized) ? ">=" : ">", value: above[1] };

  const atLeast = normalized.match(new RegExp(`\\b(?:at least|no fewer than|not less than)\\s+${valuePattern}\\b`, "u"));
  if (atLeast?.[1]) return { attribute, operator: ">=", value: atLeast[1] };

  const atMost = normalized.match(new RegExp(`\\b(?:at most|no more than|up to)\\s+${valuePattern}\\b`, "u"));
  if (atMost?.[1]) return { attribute, operator: "<=", value: atMost[1] };

  const orMore = normalized.match(new RegExp(`\\b${valuePattern}\\s+or\\s+more\\b`, "u"));
  if (orMore?.[1]) return { attribute, operator: ">=", value: orMore[1] };

  const orLonger = normalized.match(new RegExp(`\\b${valuePattern}\\s+or\\s+longer\\b`, "u"));
  if (orLonger?.[1]) return { attribute, operator: ">=", value: orLonger[1] };

  return undefined;
}

function extractEventQuantityExpression(normalized: string, unitPattern: string): RegExpMatchArray | undefined {
  const valuePattern = eventQuantityValuePattern(unitPattern);
  return normalized.match(new RegExp(`\\b(?:around|about|approximately|roughly|nearly)\\s+${valuePattern}\\b`, "u"))
    ?? normalized.match(new RegExp(`\\b${valuePattern}\\b`, "u"))
    ?? undefined;
}

function eventQuantityValuePattern(unitPattern: string): string {
  return `((?:\\d+(?:,\\d{3})*|\\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand)(?:\\s+(?:hundred|thousand))?\\s+${unitPattern})`;
}

function mentionsEventAggregate(normalizedText: string): boolean {
  return includesTerm(normalizedText, "event")
    || includesTerm(normalizedText, "events")
    || includesTerm(normalizedText, "festival")
    || includesTerm(normalizedText, "festivals")
    || includesTerm(normalizedText, "conference")
    || includesTerm(normalizedText, "conferences")
    || includesTerm(normalizedText, "expo")
    || includesTerm(normalizedText, "expos")
    || includesTerm(normalizedText, "campout")
    || includesTerm(normalizedText, "mania")
    || includesTerm(normalizedText, "attendees")
    || includesTerm(normalizedText, "participants")
    || includesTerm(normalizedText, "taking place")
    || includesTerm(normalizedText, "take place")
    || includesTerm(normalizedText, "lasts for")
    || includesTerm(normalizedText, "duration");
}

function hasInclusiveLowerBoundCue(text: string): boolean {
  return includesTerm(text, "or below")
    || includesTerm(text, "or under")
    || includesTerm(text, "or younger");
}

function hasInclusiveUpperBoundCue(text: string): boolean {
  return includesTerm(text, "or above")
    || includesTerm(text, "or over")
    || includesTerm(text, "or older")
    || includesTerm(text, "or more");
}

function inferTransformPlan(text: string): StructuredMemoryQueryPlan["transform"] | undefined {
  const normalized = normalizeText(text);
  const digitSum = inferDigitSumTransform(text);
  if (digitSum) return digitSum;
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

function inferDigitSumTransform(text: string): StructuredMemoryQueryPlan["transform"] | undefined {
  const normalized = normalizeText(text);
  if (!includesTerm(normalized, "sum of the last") && !includesTerm(normalized, "sum of last")) return undefined;
  if (!includesTerm(normalized, "digit") && !includesTerm(normalized, "digits")) return undefined;
  const match = normalized.match(/\bsum\s+of\s+(?:the\s+)?last\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+digits?\b/u);
  const count = match?.[1] ? numberWordOrDigits(match[1]) : undefined;
  return {
    operation: "digit_sum",
    sourceAttribute: inferTransformSourceAttribute(text),
    ...(count ? { digitCount: count } : {}),
  };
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

function inferRecommendationPlan(text: string): StructuredMemoryQueryPlan["recommendation"] | undefined {
  const normalized = normalizeText(text);
  const asksRecommended = includesTerm(normalized, "recommended to me")
    || includesTerm(normalized, "recommend to me")
    || includesTerm(normalized, "you recommended")
    || includesTerm(normalized, "have you recommended");
  if (!asksRecommended) return undefined;
  const domains: NonNullable<StructuredMemoryQueryPlan["recommendation"]>["domains"] = [];
  if (includesTerm(normalized, "movie") || includesTerm(normalized, "movies") || includesTerm(normalized, "film") || includesTerm(normalized, "films")) {
    domains.push("movie");
  }
  if (includesTerm(normalized, "book") || includesTerm(normalized, "books") || includesTerm(normalized, "read")) {
    domains.push("book");
  }
  if (includesTerm(normalized, "dish") || includesTerm(normalized, "dishes") || includesTerm(normalized, "food") || includesTerm(normalized, "foods")) {
    domains.push("food");
  }
  return {
    domains: uniqueStrings(domains) as NonNullable<StructuredMemoryQueryPlan["recommendation"]>["domains"],
  };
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

  const eventTime = raw.match(/\b(?:event|activity)\s+(?:scheduled\s+for|at|starting\s+at|starts\s+at)\s+([^?]+)/iu)
    ?? raw.match(/\bscheduled\s+for\s+([^?]+)/iu);
  if (eventTime?.[1]) return conditionPredicate("time", eventTime[1]);

  const eventDuration = raw.match(/\b(?:has|with)\s+(?:a\s+)?duration\s+of\s+([^?,]+)/iu)
    ?? raw.match(/\b(?:that|which)\s+has\s+(?:a\s+)?duration\s+of\s+([^?,]+)/iu)
    ?? raw.match(/\b(?:that|which)\s+lasts?\s+([^?,]+)/iu)
    ?? raw.match(/\b(?:event|activity)\s+lasts?\s+([^?,]+)/iu);
  if (eventDuration?.[1]) return conditionPredicate("duration", eventDuration[1]);

  const eventAttendance = raw.match(/\b(?:has|with)\s+(?:a\s+)?(?:scale|attendance|size)\s+of\s+([^?,]+)/iu)
    ?? raw.match(/\b(?:scale|attendance)\s+of\s+([^?,]+)/iu)
    ?? raw.match(/\bfor\s+((?:\d+(?:,\d{3})*|one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand)(?:\s+(?:hundred|thousand))?\s+(?:people|persons?|participants|attendees|guests|visitors))\b/iu);
  if (eventAttendance?.[1]) return conditionPredicate("attendance", eventAttendance[1]);

  const eventLocation = raw.match(/\b(?:event|activity)\s+(?:located|held|taking\s+place)\s+(?:in|at)\s+([^?]+)/iu)
    ?? raw.match(/\b(?:at|in)\s+that\s+location\s+(?:in|at)\s+([^?]+)/iu)
    ?? raw.match(/\blocated\s+(?:in|at)\s+([^?]+)/iu);
  if (eventLocation?.[1]) return conditionPredicate("location", eventLocation[1]);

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

function inferStructuredMemoryTemporalQuery(
  text: string,
): StructuredMemoryQuery["temporal"] | undefined {
  const normalized = normalizeText(text);
  const timestamp = parseQueryTimestamp(text);
  if (timestamp && (
    includesTerm(normalized, "at that time")
    || includesTerm(normalized, "as of")
    || includesTerm(normalized, "in 20")
    || includesTerm(normalized, "on 20")
  )) {
    return { relation: "at", timestamp };
  }
  if (
    includesTerm(normalized, "before")
    || includesTerm(normalized, "prior to")
    || includesTerm(normalized, "previously")
    || includesTerm(normalized, "used to")
    || includesTerm(normalized, "former")
    || includesTerm(normalized, "earlier")
  ) {
    return { relation: includesTerm(normalized, "before") || includesTerm(normalized, "prior to") ? "before" : "previous" };
  }
  return undefined;
}

function parseQueryTimestamp(text: string): string | undefined {
  const match = text.match(/\b(20\d{2})(?:[-/]([01]?\d))?(?:[-/]([0-3]?\d))?\b/u);
  if (!match?.[1]) return undefined;
  const month = String(Number(match[2] ?? "1")).padStart(2, "0");
  const day = String(Number(match[3] ?? "1")).padStart(2, "0");
  const timestamp = `${match[1]}-${month}-${day}T00:00:00.000Z`;
  return Number.isFinite(Date.parse(timestamp)) ? timestamp : undefined;
}

function inferScopedExceptionContext(evidence: string): string | undefined {
  const normalized = normalizeText(evidence);
  if (includesTerm(normalized, "today")) return "today";
  if (includesTerm(normalized, "tonight")) return "tonight";
  if (includesTerm(normalized, "this time")) return "this_time";
  if (includesTerm(normalized, "for now")) return "for_now";
  if (includesTerm(normalized, "right now")) return "right_now";
  if (includesTerm(normalized, "this session")) return "this_session";
  if (includesTerm(normalized, "on mobile")) return "mobile_session";
  if (includesTerm(normalized, "for this task")) return "current_task";
  return undefined;
}

function projectStructuredMemoryStatesForQuery(
  states: StructuredMemoryState[],
  query: StructuredMemoryQuery,
): StructuredMemoryState[] {
  return states.map((state) => {
    const historical = historicalValueForQuery(state, query);
    if (historical) {
      return projectStructuredMemoryStateValue(state, historical.value, historical.canonicalValue, historical.evidence, historical.sourceTurnId, "historical_version");
    }
    const exception = applicableExceptionForQuery(state, query);
    if (exception) {
      return projectStructuredMemoryStateValue(state, exception.value, exception.canonicalValue, exception.evidence, exception.sourceTurnId, "local_exception");
    }
    return state;
  });
}

function historicalValueForQuery(
  state: StructuredMemoryState,
  query: StructuredMemoryQuery,
): NonNullable<StructuredMemoryState["previousValues"]>[number] | undefined {
  const temporal = query.temporal;
  const previous = state.previousValues ?? [];
  if (!temporal || previous.length === 0) return undefined;
  if (temporal.relation === "at" && temporal.timestamp) {
    const at = Date.parse(temporal.timestamp);
    return [...previous].reverse().find((item) => {
      const from = item.validFrom ? Date.parse(item.validFrom) : Number.NEGATIVE_INFINITY;
      const to = item.validTo ? Date.parse(item.validTo) : Date.parse(item.replacedAt);
      return from <= at && at < to;
    });
  }
  const raw = normalizeText(query.rawText ?? "");
  const currentMentioned = state.canonicalValue.length > 1 && raw.includes(normalizeText(state.canonicalValue));
  if (temporal.relation === "before" || temporal.relation === "previous" || currentMentioned) {
    return previous.at(-1);
  }
  return undefined;
}

function applicableExceptionForQuery(
  state: StructuredMemoryState,
  query: StructuredMemoryQuery,
): NonNullable<StructuredMemoryState["exceptions"]>[number] | undefined {
  const raw = normalizeText(query.rawText ?? "");
  if (!raw) return undefined;
  return [...(state.exceptions ?? [])].reverse().find((exception) => {
    const context = normalizeText(exception.context ?? "");
    if (!context) return false;
    if (context === "this_session") return includesTerm(raw, "this session");
    if (context === "current_task") return includesTerm(raw, "this task");
    if (context === "mobile_session") return includesTerm(raw, "mobile") || includesTerm(raw, "phone");
    return context.split(" ").filter(Boolean).every((token) => query.tokens.has(token));
  });
}

function projectStructuredMemoryStateValue(
  state: StructuredMemoryState,
  value: string,
  canonicalValue: string,
  evidence: string,
  sourceTurnId: string,
  reason: string,
): StructuredMemoryState {
  return {
    ...state,
    value,
    canonicalValue,
    activeSourceFactIds: [sourceTurnId],
    history: [
      ...state.history,
      {
        value,
        canonicalValue,
        evidence,
        sourceTurnId,
        confidence: state.confidence,
        createdAt: state.lastSeenAt,
        effective: true,
        operation: reason === "local_exception" ? "exception" : "update",
      },
    ],
  };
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

function renderCompactStructuredMemoryState(
  state: StructuredMemoryState,
  options: StructuredMemoryContextRenderOptions = {},
): string {
  const key = `${state.condition.subject}.${state.condition.attribute}`;
  const evidence = compactEvidence(currentEvidenceForState(state));
  const previous = (state.previousValues ?? [])
    .filter((item) => item.canonicalValue !== state.canonicalValue)
    .map((item) => item.value)
    .slice(-2);
  const previousText = previous.length > 0 ? `; previous=${previous.join(" | ")}` : "";
  const evidenceText = options.includeEvidence !== false && evidence ? `; evidence="${evidence}"` : "";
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
  return currentHistoryForState(state)?.evidence ?? "";
}

function currentHistoryForState(state: StructuredMemoryState): StructuredMemoryState["history"][number] | undefined {
  return [...state.history].reverse().find((item) => item.canonicalValue === state.canonicalValue && item.effective !== false)
    ?? state.history.at(-1);
}

function countabilityForStateField(state: StructuredMemoryState): { countable: boolean; reason: string } {
  if (state.status !== "active") return { countable: false, reason: `state_status:${state.status}` };
  if (state.kind !== "fact") return { countable: false, reason: `kind:${state.kind}` };
  if (!COUNTABLE_PROFILE_ATTRIBUTES.has(state.condition.attribute)) {
    return { countable: false, reason: `non_countable_attribute:${state.condition.attribute}` };
  }
  if (state.confidence < 0.5) return { countable: false, reason: "low_confidence" };
  if (!state.value || isUnknownValue(state.value) || isUnknownValue(state.canonicalValue)) {
    return { countable: false, reason: "unknown_value" };
  }
  const currentHistory = currentHistoryForState(state);
  if (!currentHistory?.evidence) {
    return { countable: false, reason: "missing_evidence" };
  }
  if (!countableValueIsParseable(state.condition.attribute, state.value, state.canonicalValue)) {
    return { countable: false, reason: "unparseable_value" };
  }
  return { countable: true, reason: "explicit_countable_fact" };
}

function countableValueIsParseable(attribute: string, value: string, canonicalValue: string): boolean {
  if (attribute === "age" || attribute === "height" || attribute === "attendance") {
    return numberFromValue(value) !== undefined || numberFromValue(canonicalValue) !== undefined;
  }
  if (attribute === "duration") return durationNumberFromValue(value) !== undefined || durationNumberFromValue(canonicalValue) !== undefined;
  if (attribute === "birthday") return monthFromValue(value) !== undefined || monthFromValue(canonicalValue) !== undefined;
  if (attribute === "education") return educationRank(value) !== undefined || educationRank(canonicalValue) !== undefined;
  if (attribute === "hometown" || attribute === "work_location" || attribute === "location") {
    return normalizeLocationText(`${value} ${canonicalValue}`).length > 0;
  }
  return normalizeText(`${value} ${canonicalValue}`).length > 0;
}

function isUnknownValue(value: string): boolean {
  const normalized = normalizeText(value);
  return !normalized
    || normalized === "unknown"
    || normalized === "none"
    || normalized === "n/a"
    || normalized === "not specified"
    || normalized === "not mentioned";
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
  equivalentValues?: (left: StructuredMemoryFact, right: StructuredMemoryFact) => boolean,
): { operation: StructuredMemoryTransitionOperation; reason: string } {
  if (current.canonicalValue === incoming.canonicalValue || equivalentValues?.(current, incoming)) {
    return {
      operation: "reinforce",
      reason: current.canonicalValue === incoming.canonicalValue
        ? "same canonical value"
        : "lexically equivalent evidence-grounded value",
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

function takeLast<T>(values: T[], limit: number): T[] {
  if (!Number.isFinite(limit)) return [...values];
  return values.slice(-Math.max(0, Math.floor(limit)));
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
  if (subject.startsWith("event_") || subject === "event") tags.push("event");
  if (subject === "user") tags.push("user");
  if (tags.length === 0) tags.push("known_person");
  return tags;
}

function entityProfileKeyForState(state: StructuredMemoryState): string {
  if (state.condition.subject === "user") return "user";
  if (stateLooksLikeEvent(state)) return canonicalEventProfileKeyForState(state);
  const explicitName = state.condition.attribute === "name" ? normalizeSlug(state.value) : "";
  const evidenceName = normalizeSlug(extractPersonNameFromState(state));
  const nameSlug = explicitName || evidenceName;
  if (nameSlug && nameSlug !== state.condition.subject) return nameSlug;
  return state.condition.subject;
}

function stateLooksLikeEvent(state: StructuredMemoryState): boolean {
  if (state.condition.context === "event") return true;
  if (state.condition.subject.startsWith("event_")) return true;
  if (EVENT_PROFILE_ATTRIBUTES.has(state.condition.attribute)) {
    const text = normalizeText(`${state.condition.subject} ${state.value} ${state.canonicalValue} ${currentEvidenceForState(state)}`);
    return EVENT_RELATION_TERMS.some((term) => includesTerm(text, term))
      || includesTerm(text, "event")
      || includesTerm(text, "activity");
  }
  const evidenceText = [
    state.condition.subject,
    state.value,
    state.canonicalValue,
    currentEvidenceForState(state),
    ...state.history.map((item) => item.evidence),
  ].join(" ");
  return relationTagsFromEvidence(evidenceText).includes("event");
}

function canonicalEventProfileKeyForState(state: StructuredMemoryState): string {
  const subject = normalizeSlug(state.condition.subject).replace(/^event_/u, "");
  const nameValue = state.condition.attribute === "name" ? normalizeSlug(state.value).replace(/^event_/u, "") : "";
  const evidenceName = normalizeSlug(extractEventNameFromEvidence(currentEvidenceForState(state))).replace(/^event_/u, "");
  const slug = nameValue || evidenceName || subject;
  return slug ? `event_${slug}` : "event";
}

function extractEventNameFromEvidence(evidence: string): string {
  const raw = normalizeWhitespace(evidence);
  const patterns = [
    /^(.+?)\s+lasts?\s+for\s+/iu,
    /^the\s+(.+?)\s+lasts?\s+for\s+/iu,
    /^(.+?)\s+(?:is|are)\s+(?:expected\s+to\s+)?(?:host|hosting)\s+/iu,
    /^(.+?)\s+(?:takes?|taking)\s+place\s+/iu,
    /^(.+?)\s+(?:starts?|is scheduled)\s+/iu,
  ];
  for (const pattern of patterns) {
    const match = raw.match(pattern);
    if (match?.[1]) return cleanEntityLabel(match[1]);
  }
  return "";
}

function relationTagsForState(state: StructuredMemoryState): string[] {
  const tags = new Set<string>(relationTagsForSubject(state.condition.subject));
  if (state.condition.context === "event") tags.add("event");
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
  if (EVENT_RELATION_TERMS.some((term) => includesTerm(text, term))) tags.push("event");
  return tags;
}

function normalizeRelationTags(values: string[]): string[] {
  const tags = new Set(values.filter(Boolean));
  if ((tags.has("family") || tags.has("work") || tags.has("user") || tags.has("event")) && tags.has("known_person")) {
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

const EVENT_RELATION_TERMS = [
  "festival",
  "fest",
  "conference",
  "expo",
  "campout",
  "mania",
  "attendees",
  "participants",
  "going to attend",
  "take place",
  "taking place",
  "lasts for",
  "expected to host",
  "scale of the event",
];

const ATTRIBUTE_COMPATIBILITY: Record<string, string[]> = {
  answer_style: ["response_style", "explanation_style", "communication_style"],
  work_location: ["location"],
  hometown: ["location"],
  location: ["event_location", "place", "venue", "destination", "city"],
  employer: ["company", "company_name", "workplace"],
  contact_number: ["phone", "telephone"],
  occupation: ["position", "job", "job_title"],
  attendance: ["attendees", "expected_attendees", "event_attendance", "scale", "crowd", "participants", "people", "audience_size"],
  duration: ["event_duration", "length", "lasting_time", "time_span"],
  time: ["event_time", "event_start_time", "start_time", "date_time"],
  event: ["event_name", "conference", "festival", "meeting"],
};

const SMALL_NUMBER_WORDS: Record<string, number> = {
  zero: 0,
  one: 1,
  two: 2,
  three: 3,
  four: 4,
  five: 5,
  six: 6,
  seven: 7,
  eight: 8,
  nine: 9,
  ten: 10,
  eleven: 11,
  twelve: 12,
  thirteen: 13,
  fourteen: 14,
  fifteen: 15,
  sixteen: 16,
  seventeen: 17,
  eighteen: 18,
  nineteen: 19,
};

const TENS_NUMBER_WORDS: Record<string, number> = {
  twenty: 20,
  thirty: 30,
  forty: 40,
  fifty: 50,
  sixty: 60,
  seventy: 70,
  eighty: 80,
  ninety: 90,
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
  "attendance",
  "duration",
  "time",
]);

const EVIDENCE_AWARE_SINGLE_VALUED_ATTRIBUTES = new Set([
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
]);

const EVIDENCE_AWARE_EPISODIC_ATTRIBUTES = new Set([
  "action",
  "activity",
  "emotion",
  "emotional_state",
  "event",
  "event_name",
  "feeling",
  "reaction",
  "recent_activity",
  "supportive",
]);

const WEEKDAY_INDEX: Record<string, number> = {
  sunday: 0,
  monday: 1,
  tuesday: 2,
  wednesday: 3,
  thursday: 4,
  friday: 5,
  saturday: 6,
};

const TEMPORAL_NUMBER_WORDS: Record<string, number> = {
  one: 1,
  two: 2,
  three: 3,
  four: 4,
  five: 5,
  six: 6,
  seven: 7,
  eight: 8,
  nine: 9,
  ten: 10,
};

const MONTH_NUMBER_TO_NAME: Record<number, string> = {
  1: "January",
  2: "February",
  3: "March",
  4: "April",
  5: "May",
  6: "June",
  7: "July",
  8: "August",
  9: "September",
  10: "October",
  11: "November",
  12: "December",
};

const COUNTABLE_PROFILE_ATTRIBUTES = new Set([
  "name",
  "age",
  "education",
  "occupation",
  "employer",
  "work_location",
  "hometown",
  "location",
  "birthday",
  "height",
  "attendance",
  "duration",
  "time",
]);

const EVENT_PROFILE_ATTRIBUTES = new Set([
  "attendance",
  "duration",
  "time",
  "event",
  "event_name",
]);

const GENERIC_RELATION_SUBJECTS = new Set([
  "aunt",
  "boss",
  "brother",
  "colleague",
  "cousin",
  "coworker",
  "dad",
  "daughter",
  "father",
  "friend",
  "grandfather",
  "grandmother",
  "manager",
  "mom",
  "mother",
  "nephew",
  "niece",
  "sibling",
  "sister",
  "son",
  "subordinate",
  "teammate",
  "uncle",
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

const WEST_COAST_LOCATION_TERMS = [
  "california",
  "ca",
  "los angeles",
  "san diego",
  "san francisco",
  "san jose",
  "portland",
  "oregon",
  "or",
  "seattle",
  "washington",
  "wa",
];

const SOUTHEAST_US_LOCATION_TERMS = [
  "atlanta",
  "georgia",
  "ga",
  "charlotte",
  "north carolina",
  "nc",
  "south carolina",
  "sc",
  "florida",
  "fl",
  "orlando",
  "tennessee",
  "tn",
  "nashville",
  "alabama",
  "al",
  "mississippi",
  "ms",
];

const SOUTHERN_US_LOCATION_TERMS = [
  ...SOUTHEAST_US_LOCATION_TERMS,
  "texas",
  "tx",
  "austin",
  "houston",
  "dallas",
  "san antonio",
  "louisiana",
  "la",
  "oklahoma",
  "ok",
  "arkansas",
  "ar",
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

const STATE_TARGET_STOPWORDS = new Set([
  ...STOPWORDS,
  "am",
  "be",
  "been",
  "being",
  "currently",
  "dont",
  "enjoy",
  "enjoys",
  "has",
  "i",
  "like",
  "likes",
  "love",
  "loves",
  "no",
  "not",
  "now",
  "really",
  "user",
  "wants",
]);
