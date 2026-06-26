import { createHash, randomUUID } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import {
  evaluateMemoryStateTransition,
  type MemoryLifecycleStatus,
  type MemoryStateTransition,
  type MemoryTransitionOperation,
} from "./MemoryStateMachine.js";
import { shouldWritePreferenceState } from "./MemoryStatePolicy.js";

export type RoutedInformationType =
  | "stable_preference"
  | "identity"
  | "relationship"
  | "interest"
  | "habit"
  | "need"
  | "opinion"
  | "curiosity"
  | "task_topic";

export type RoutedMemoryTarget = "profile" | "task_memory";

export type PreferenceConditionSlots = {
  topic?: string;
  interactionType?: string;
  language?: string;
  audience?: string;
};

export type PreferenceDimension =
  | "response_style"
  | "language_preference"
  | "format_preference"
  | "wording_preference"
  | "interaction_preference"
  | "identity"
  | "relationship"
  | "interest"
  | "habit"
  | "need"
  | "opinion"
  | "curiosity"
  | "task_topic";

export type PreferenceEvidenceRecord = {
  evidenceId: string;
  sessionId: string;
  sourceRole: "user" | "assistant";
  signalType: "explicit" | "implicit";
  informationType: RoutedInformationType;
  memoryTarget: RoutedMemoryTarget;
  condition: string;
  conditionSlots?: PreferenceConditionSlots;
  preference: {
    dimension: PreferenceDimension;
    value: string;
  };
  confidence: number;
  persistenceGuess: "stable" | "conditional" | "ephemeral";
  updateType: "new" | "reinforce" | "replace" | "negate";
  targetPreviousValue?: string;
  evidenceText: string;
  createdAt: string;
};

export type PreferenceStateHistoryEntry = {
  value: string;
  evidenceCount: number;
  explicitCount: number;
  implicitCount: number;
  confidence: number;
  score: number;
  lastSeenAt: string;
  lifecycleStatus?: MemoryLifecycleStatus;
  lastTransition?: MemoryTransitionOperation;
  transitionScore?: number;
  transitionReason?: string;
};

export type PreferenceState = {
  preferenceId: string;
  sessionId: string;
  memoryTarget: RoutedMemoryTarget;
  informationType: RoutedInformationType;
  dimension: PreferenceDimension;
  value: string;
  condition: string;
  conditionKey: string;
  conditionSlots: PreferenceConditionSlots;
  score: number;
  strength: number;
  confidence: number;
  evidenceCount: number;
  explicitCount: number;
  implicitCount: number;
  conflictCount: number;
  crossSessionCount: number;
  lastSeenAt: string;
  status: "stable" | "conditional" | "ephemeral" | "deprecated";
  lifecycleStatus?: MemoryLifecycleStatus;
  lastTransition?: MemoryTransitionOperation;
  transitionScore?: number;
  transitionReason?: string;
  sourceEvidenceIds: string[];
  history: PreferenceStateHistoryEntry[];
};

export type PreferenceCandidate = PreferenceState;

export type PreferenceCondition = PreferenceEvidenceRecord["condition"];

export type RoutedMemoryEntry = {
  id: string;
  content: string;
  informationType: RoutedInformationType;
  memoryTarget: RoutedMemoryTarget;
  evidence: string;
  sourceRole: "user" | "assistant";
  updatedAt: string;
  sessionId: string;
};

type StoreShape = {
  entries: RoutedMemoryEntry[];
};

type EvidenceStoreShape = {
  entries: PreferenceEvidenceRecord[];
};

type PreferenceStoreShape = {
  entries: PreferenceState[];
};

type PreferenceSignature = {
  key: string;
  family: string;
};

type VariantSummary = {
  value: string;
  signature: PreferenceSignature;
  evidences: PreferenceEvidenceRecord[];
  latest: PreferenceEvidenceRecord;
  confidence: number;
  explicitCount: number;
  implicitCount: number;
  evidenceCount: number;
  lastSeenAt: string;
  score: number;
  conflictSignal: "strong" | "medium" | "none";
  targetedBy: PreferenceEvidenceRecord[];
  favoredBy: PreferenceEvidenceRecord[];
};

const MAX_EMITTED_VARIANTS_PER_BUCKET = 6;

export class SelectiveMemoryStore {
  private readonly rootDir: string;

  constructor(
    private readonly options: {
      pilotHome: string;
      projectRoot: string;
    },
  ) {
    const projectHash = createHash("sha1").update(options.projectRoot).digest("hex").slice(0, 16);
    this.rootDir = path.join(options.pilotHome, "selective-memory", projectHash);
  }

  async append(sessionId: string, entries: RoutedMemoryEntry[]): Promise<void> {
    if (entries.length === 0) return;
    const sessionDir = this.sessionDir(sessionId);
    await mkdir(sessionDir, { recursive: true });
    for (const target of ["profile", "task_memory"] as const) {
      const bucket = entries.filter((entry) => entry.memoryTarget === target);
      if (bucket.length === 0) continue;
      const existing = await this.read(sessionId, target);
      const merged = mergeEntries(existing, bucket);
      await this.write(sessionId, target, merged);
    }
  }

  async read(sessionId: string, target: RoutedMemoryTarget): Promise<RoutedMemoryEntry[]> {
    try {
      const raw = await readFile(this.filePath(sessionId, target), "utf8");
      const parsed = JSON.parse(raw) as StoreShape;
      return Array.isArray(parsed.entries) ? parsed.entries : [];
    } catch {
      return [];
    }
  }

  async readAll(sessionId: string): Promise<{ profile: RoutedMemoryEntry[]; task_memory: RoutedMemoryEntry[] }> {
    const [profile, taskMemory] = await Promise.all([
      this.read(sessionId, "profile"),
      this.read(sessionId, "task_memory"),
    ]);
    return { profile, task_memory: taskMemory };
  }

  async appendEvidence(sessionId: string, evidences: PreferenceEvidenceRecord[]): Promise<void> {
    if (evidences.length === 0) return;
    await mkdir(this.sessionDir(sessionId), { recursive: true });
    const existing = await this.readEvidence(sessionId);
    const merged = [...existing, ...evidences]
      .sort((a, b) => Date.parse(b.createdAt) - Date.parse(a.createdAt))
      .slice(0, 500);
    await writeFile(this.evidencePath(sessionId), `${JSON.stringify({ entries: merged }, null, 2)}\n`, "utf8");
  }

  async readEvidence(sessionId: string): Promise<PreferenceEvidenceRecord[]> {
    try {
      const raw = await readFile(this.evidencePath(sessionId), "utf8");
      const parsed = JSON.parse(raw) as EvidenceStoreShape;
      return Array.isArray(parsed.entries) ? parsed.entries : [];
    } catch {
      return [];
    }
  }

  async aggregateEvidence(sessionId: string): Promise<PreferenceState[]> {
    await mkdir(this.sessionDir(sessionId), { recursive: true });
    const evidences = await this.readEvidence(sessionId);
    const aggregated = buildPreferenceStates(sessionId, evidences);
    await writeFile(this.preferencesPath(sessionId), `${JSON.stringify({ entries: aggregated }, null, 2)}\n`, "utf8");
    return aggregated;
  }

  async rebuildEntriesFromPreferenceStates(input: {
    sessionId: string;
    states: PreferenceState[];
    evidences?: PreferenceEvidenceRecord[];
  }): Promise<{ profile: RoutedMemoryEntry[]; task_memory: RoutedMemoryEntry[] }> {
    await mkdir(this.sessionDir(input.sessionId), { recursive: true });
    const evidences = input.evidences ?? await this.readEvidence(input.sessionId);
    const evidenceById = new Map(evidences.map((evidence) => [evidence.evidenceId, evidence]));
    const buckets: { profile: RoutedMemoryEntry[]; task_memory: RoutedMemoryEntry[] } = {
      profile: [],
      task_memory: [],
    };

    for (const state of input.states) {
      if (!shouldWritePreferenceState(state)) continue;
      const latestEvidence = latestEvidenceForState(state, evidenceById);
      const entry: RoutedMemoryEntry = {
        id: preferenceStateEntryId(input.sessionId, state),
        content: state.value.trim(),
        informationType: state.informationType,
        memoryTarget: state.memoryTarget,
        evidence: latestEvidence?.evidenceText.trim() || state.value.trim(),
        sourceRole: latestEvidence?.sourceRole ?? "user",
        sessionId: input.sessionId,
        updatedAt: state.lastSeenAt,
      };
      buckets[entry.memoryTarget].push(entry);
    }

    buckets.profile.sort(compareEntriesByUpdatedAt);
    buckets.task_memory.sort(compareEntriesByUpdatedAt);
    await this.write(input.sessionId, "profile", buckets.profile.slice(0, 200));
    await this.write(input.sessionId, "task_memory", buckets.task_memory.slice(0, 200));
    return buckets;
  }

  async readPreferences(sessionId: string): Promise<PreferenceState[]> {
    try {
      const raw = await readFile(this.preferencesPath(sessionId), "utf8");
      const parsed = JSON.parse(raw) as PreferenceStoreShape;
      return Array.isArray(parsed.entries) ? parsed.entries : [];
    } catch {
      return [];
    }
  }

  createEntry(input: {
    content: string;
    evidence: string;
    informationType: RoutedInformationType;
    memoryTarget: RoutedMemoryTarget;
    sourceRole: "user" | "assistant";
    sessionId: string;
    updatedAt: string;
  }): RoutedMemoryEntry {
    return {
      id: randomUUID(),
      content: input.content.trim(),
      informationType: input.informationType,
      memoryTarget: input.memoryTarget,
      evidence: input.evidence.trim(),
      sourceRole: input.sourceRole,
      sessionId: input.sessionId,
      updatedAt: input.updatedAt,
    };
  }

  createEvidence(input: Omit<PreferenceEvidenceRecord, "evidenceId">): PreferenceEvidenceRecord {
    const condition = normalizePreferenceCondition(input.condition);
    return {
      evidenceId: randomUUID(),
      ...input,
      condition,
      conditionSlots: normalizeConditionSlots(
        input.conditionSlots ?? inferPreferenceConditionSlots(`${condition} ${input.evidenceText}`),
      ),
      confidence: Math.max(0, Math.min(1, input.confidence)),
    };
  }

  private async write(sessionId: string, target: RoutedMemoryTarget, entries: RoutedMemoryEntry[]): Promise<void> {
    const payload: StoreShape = { entries };
    await writeFile(this.filePath(sessionId, target), `${JSON.stringify(payload, null, 2)}\n`, "utf8");
  }

  private filePath(sessionId: string, target: RoutedMemoryTarget): string {
    return path.join(this.sessionDir(sessionId), `${target}.json`);
  }

  private evidencePath(sessionId: string): string {
    return path.join(this.sessionDir(sessionId), "evidence.json");
  }

  private preferencesPath(sessionId: string): string {
    return path.join(this.sessionDir(sessionId), "preferences.json");
  }

  private sessionDir(sessionId: string): string {
    const sessionHash = createHash("sha1").update(sessionId).digest("hex").slice(0, 16);
    return path.join(this.rootDir, sessionHash);
  }
}

function mergeEntries(
  existing: RoutedMemoryEntry[],
  incoming: RoutedMemoryEntry[],
): RoutedMemoryEntry[] {
  const byKey = new Map<string, RoutedMemoryEntry>();
  for (const entry of existing) {
    byKey.set(entryKey(entry), entry);
  }
  for (const entry of incoming) {
    const key = entryKey(entry);
    const previous = byKey.get(key);
    if (!previous) {
      byKey.set(key, entry);
      continue;
    }
    byKey.set(key, {
      ...previous,
      ...entry,
      id: previous.id,
      updatedAt: entry.updatedAt,
      sessionId: entry.sessionId,
      evidence: entry.evidence || previous.evidence,
    });
  }

  return [...byKey.values()]
    .sort((a, b) => Date.parse(b.updatedAt) - Date.parse(a.updatedAt))
    .slice(0, 200);
}

function latestEvidenceForState(
  state: PreferenceState,
  evidenceById: Map<string, PreferenceEvidenceRecord>,
): PreferenceEvidenceRecord | undefined {
  return state.sourceEvidenceIds
    .map((id) => evidenceById.get(id))
    .filter((item): item is PreferenceEvidenceRecord => Boolean(item))
    .sort((a, b) => Date.parse(b.createdAt) - Date.parse(a.createdAt))[0];
}

function preferenceStateEntryId(sessionId: string, state: PreferenceState): string {
  return createHash("sha1")
    .update([
      sessionId,
      state.memoryTarget,
      state.dimension,
      state.conditionKey,
      normalize(state.value),
    ].join("::"))
    .digest("hex")
    .slice(0, 16);
}

function compareEntriesByUpdatedAt(a: RoutedMemoryEntry, b: RoutedMemoryEntry): number {
  return Date.parse(b.updatedAt) - Date.parse(a.updatedAt);
}

function entryKey(entry: Pick<RoutedMemoryEntry, "memoryTarget" | "content">): string {
  return `${entry.memoryTarget}::${normalize(entry.content)}`;
}

function normalize(value: string): string {
  return value.trim().toLowerCase().replace(/\s+/gu, " ");
}

export function buildPreferenceStates(
  sessionId: string,
  evidences: PreferenceEvidenceRecord[],
): PreferenceState[] {
  const groups = new Map<string, PreferenceEvidenceRecord[]>();
  for (const evidence of evidences) {
    const conditionKey = conditionKeyForEvidence(evidence);
    const key = [
      evidence.memoryTarget,
      evidence.preference.dimension,
      conditionKey,
    ].join("::");
    const bucket = groups.get(key);
    if (bucket) bucket.push(evidence);
    else groups.set(key, [evidence]);
  }

  const states: PreferenceState[] = [];
  for (const bucket of groups.values()) {
    const variants = summarizeVariants(bucket);
    if (variants.length === 0) continue;
    const conditionSlots = conditionSlotsForEvidence(variants[0].latest);
    const conditionKey = conditionKeyFromSlots(conditionSlots) || normalizeCondition(variants[0].latest.condition);
    const transitionByVariant = new Map<VariantSummary, MemoryStateTransition>();
    const conflictCountByVariant = new Map<VariantSummary, number>();

    for (const variant of variants) {
      const conflictCount = countVariantConflicts(variant, variants);
      conflictCountByVariant.set(variant, conflictCount);
      transitionByVariant.set(variant, evaluateTransitionForVariant(variant, conflictCount, conditionKey));
    }

    const history = variants.map((variant) => {
      const variantTransition = transitionByVariant.get(variant) ?? evaluateTransitionForVariant(variant, 0, conditionKey);
      return {
        value: variant.value,
        evidenceCount: variant.evidenceCount,
        explicitCount: variant.explicitCount,
        implicitCount: variant.implicitCount,
        confidence: variant.confidence,
        score: variant.score,
        lastSeenAt: variant.lastSeenAt,
        lifecycleStatus: variantTransition.lifecycleStatus,
        lastTransition: variantTransition.operation,
        transitionScore: variantTransition.transitionScore,
        transitionReason: variantTransition.reason,
      };
    });

    const emittedVariants = selectEmittedVariants(variants, transitionByVariant);
    for (const variant of emittedVariants) {
      const latest = variant.latest;
      const transition = transitionByVariant.get(variant) ?? evaluateTransitionForVariant(variant, 0, conditionKey);
      const conflictCount = conflictCountByVariant.get(variant) ?? 0;
      const status = transition.compatibilityStatus;
      const score = deriveStrength({
        confidence: variant.confidence,
        evidenceCount: variant.evidenceCount,
        explicitCount: variant.explicitCount,
        implicitCount: variant.implicitCount,
        lastSeenAt: variant.lastSeenAt,
        status,
        condition: conditionKey,
        conflictCount,
      });

      states.push({
        preferenceId: preferenceStateId({
          sessionId,
          memoryTarget: latest.memoryTarget,
          dimension: latest.preference.dimension,
          conditionKey,
          signatureKey: variant.signature.key,
          value: latest.preference.value,
        }),
        sessionId,
        memoryTarget: latest.memoryTarget,
        informationType: latest.informationType,
        dimension: latest.preference.dimension,
        value: latest.preference.value,
        condition: normalizePreferenceCondition(latest.condition),
        conditionKey,
        conditionSlots,
        score,
        strength: score,
        confidence: variant.confidence,
        evidenceCount: variant.evidenceCount,
        explicitCount: variant.explicitCount,
        implicitCount: variant.implicitCount,
        conflictCount,
        crossSessionCount: 1,
        lastSeenAt: variant.lastSeenAt,
        status,
        lifecycleStatus: transition.lifecycleStatus,
        lastTransition: transition.operation,
        transitionScore: transition.transitionScore,
        transitionReason: transition.reason,
        sourceEvidenceIds: variant.evidences.map((item) => item.evidenceId),
        history,
      });
    }
  }

  return states
    .sort((a, b) => {
      if (b.score !== a.score) return b.score - a.score;
      if (b.evidenceCount !== a.evidenceCount) return b.evidenceCount - a.evidenceCount;
      return Date.parse(b.lastSeenAt) - Date.parse(a.lastSeenAt);
    })
    .slice(0, 300);
}

function preferenceStateId(input: {
  sessionId: string;
  memoryTarget: RoutedMemoryTarget;
  dimension: PreferenceDimension;
  conditionKey: string;
  signatureKey: string;
  value: string;
}): string {
  return createHash("sha1")
    .update([
      input.sessionId,
      input.memoryTarget,
      input.dimension,
      input.conditionKey,
      input.signatureKey,
      normalize(input.value),
    ].join("::"))
    .digest("hex")
    .slice(0, 16);
}

function selectEmittedVariants(
  variants: VariantSummary[],
  transitionByVariant: Map<VariantSummary, MemoryStateTransition>,
): VariantSummary[] {
  return variants
    .filter((variant) => {
      const lifecycle = transitionByVariant.get(variant)?.lifecycleStatus;
      return lifecycle === "active_stable" ||
        lifecycle === "active_conditional" ||
        lifecycle === "session_exception" ||
        lifecycle === "pending";
    })
    .sort((a, b) => {
      const aTransition = transitionByVariant.get(a);
      const bTransition = transitionByVariant.get(b);
      const lifecycleDelta = lifecycleRank(bTransition?.lifecycleStatus) - lifecycleRank(aTransition?.lifecycleStatus);
      if (lifecycleDelta !== 0) return lifecycleDelta;
      if (b.score !== a.score) return b.score - a.score;
      if (b.evidenceCount !== a.evidenceCount) return b.evidenceCount - a.evidenceCount;
      return Date.parse(b.lastSeenAt) - Date.parse(a.lastSeenAt);
    })
    .slice(0, MAX_EMITTED_VARIANTS_PER_BUCKET);
}

function lifecycleRank(lifecycle: MemoryStateTransition["lifecycleStatus"] | undefined): number {
  switch (lifecycle) {
    case "active_stable":
      return 5;
    case "active_conditional":
      return 4;
    case "session_exception":
      return 3;
    case "pending":
      return 2;
    case "weakened":
      return 1;
    case "deprecated":
    case "rejected":
    default:
      return 0;
  }
}

function countVariantConflicts(variant: VariantSummary, variants: VariantSummary[]): number {
  let conflicts = 0;
  for (const other of variants) {
    if (other === variant) continue;
    if (variantsConflict(variant, other)) conflicts += 1;
  }
  return conflicts;
}

function variantsConflict(a: VariantSummary, b: VariantSummary): boolean {
  if (a.targetedBy.some((evidence) => b.evidences.includes(evidence))) return true;
  if (b.targetedBy.some((evidence) => a.evidences.includes(evidence))) return true;
  return signaturesConflict(a.signature, b.signature);
}

function evaluateTransitionForVariant(
  variant: VariantSummary,
  conflictCount: number,
  condition: string,
): MemoryStateTransition {
  return evaluateMemoryStateTransition({
    value: variant.value,
    evidences: variant.evidences,
    confidence: variant.confidence,
    evidenceCount: variant.evidenceCount,
    explicitCount: variant.explicitCount,
    implicitCount: variant.implicitCount,
    conflictCount,
    lastSeenAt: variant.lastSeenAt,
    condition,
    conflictSignal: variant.conflictSignal,
    targetedBy: variant.targetedBy,
    favoredBy: variant.favoredBy,
  });
}

function summarizeVariants(evidences: PreferenceEvidenceRecord[]): VariantSummary[] {
  const groups = new Map<string, PreferenceEvidenceRecord[]>();
  for (const evidence of evidences) {
    const key = preferenceSignature(evidence.preference.dimension, evidence.preference.value).key;
    const bucket = groups.get(key);
    if (bucket) bucket.push(evidence);
    else groups.set(key, [evidence]);
  }

  const variants: VariantSummary[] = [...groups.values()].map((bucket) => {
    const latest = bucket.reduce((best, item) =>
      Date.parse(item.createdAt) > Date.parse(best.createdAt) ? item : best
    );
    const explicitCount = bucket.filter((item) => item.signalType === "explicit").length;
    const implicitCount = bucket.length - explicitCount;
    const confidence = average(bucket.map((item) => item.confidence));
    const lastSeenAt = bucket
      .map((item) => item.createdAt)
      .sort((a, b) => Date.parse(b) - Date.parse(a))[0];
    const evidenceCount = bucket.length;
    const preliminaryStatus = deriveStatus(bucket, explicitCount, implicitCount, 0);
    const score = deriveStrength({
      confidence,
      evidenceCount,
      explicitCount,
      implicitCount,
      lastSeenAt,
      status: preliminaryStatus,
      condition: latest.condition,
      conflictCount: 0,
    });

    return {
      value: latest.preference.value,
      signature: preferenceSignature(latest.preference.dimension, latest.preference.value),
      evidences: bucket,
      latest,
      confidence,
      explicitCount,
      implicitCount,
      evidenceCount,
      lastSeenAt,
      score,
      conflictSignal: detectConflictSignal(latest.evidenceText),
      targetedBy: [],
      favoredBy: [],
    };
  });

  for (const variant of variants) {
    for (const evidence of variant.evidences) {
      if (evidence.updateType !== "replace" && evidence.updateType !== "negate") continue;
      const target = normalize(evidence.targetPreviousValue ?? "");
      if (!target) continue;
      for (const other of variants) {
        if (other === variant) continue;
        const otherValue = normalize(other.value);
        if (
          otherValue.includes(target) ||
          target.includes(otherValue) ||
          normalize(other.signature.key).includes(target) ||
          target.includes(normalize(other.signature.key))
        ) {
          other.targetedBy.push(evidence);
          variant.favoredBy.push(evidence);
        }
      }
    }
  }

  for (const variant of variants) {
    variant.score = applyConflictAdjustment(variant, variants);
  }

  return variants.sort((a, b) => {
    if (b.score !== a.score) return b.score - a.score;
    if (b.explicitCount !== a.explicitCount) return b.explicitCount - a.explicitCount;
    if (b.evidenceCount !== a.evidenceCount) return b.evidenceCount - a.evidenceCount;
    return Date.parse(b.lastSeenAt) - Date.parse(a.lastSeenAt);
  });
}

function detectConflictSignal(text: string): "strong" | "medium" | "none" {
  const normalized = text.trim().toLowerCase();
  if (!normalized) return "none";

  const strongPatterns = [
    /\bno longer\b/u,
    /\binstead of\b/u,
    /\brather than\b/u,
    /\bnot\b.*\bbut\b/u,
    /\bfocus only\b/u,
    /\bfrom now on\b/u,
    /ya no/u,
    /不是/u,
    /不再/u,
    /不用/u,
    /而不是/u,
    /优先/u,
    /只/u,
  ];
  if (strongPatterns.some((pattern) => pattern.test(normalized))) {
    return "strong";
  }

  const mediumPatterns = [
    /\bprefer\b/u,
    /\bkeep it\b/u,
    /\bfirst\b.*\bthen\b/u,
    /\bon request\b/u,
    /\bnecessary\b/u,
    /先/u,
    /必要时/u,
    /以后/u,
  ];
  if (mediumPatterns.some((pattern) => pattern.test(normalized))) {
    return "medium";
  }
  return "none";
}

function applyConflictAdjustment(
  variant: {
    lastSeenAt: string;
    score: number;
    conflictSignal: "strong" | "medium" | "none";
    signature?: PreferenceSignature;
    targetedBy: PreferenceEvidenceRecord[];
    favoredBy: PreferenceEvidenceRecord[];
  },
  allVariants: Array<{
    lastSeenAt: string;
    score: number;
    conflictSignal: "strong" | "medium" | "none";
    signature?: PreferenceSignature;
    targetedBy: PreferenceEvidenceRecord[];
    favoredBy: PreferenceEvidenceRecord[];
  }>,
): number {
  let adjusted = variant.score;
  const variantTime = Date.parse(variant.lastSeenAt);

  for (const other of allVariants) {
    if (other === variant) continue;
    const otherTime = Date.parse(other.lastSeenAt);
    if (!Number.isFinite(otherTime) || otherTime <= variantTime) continue;
    const structuredConflict =
      variant.signature && other.signature
        ? signaturesConflict(variant.signature, other.signature)
        : false;
    if (structuredConflict && other.conflictSignal === "strong") {
      adjusted *= 0.5;
    } else if (structuredConflict && other.conflictSignal === "medium") {
      adjusted *= 0.75;
    } else if (structuredConflict) {
      adjusted *= 0.82;
    }
  }

  for (const evidence of variant.targetedBy) {
    if (evidence.updateType === "negate") {
      adjusted *= 0.35;
    } else if (evidence.updateType === "replace") {
      adjusted *= 0.45;
    }
  }

  if (variant.conflictSignal === "strong") {
    adjusted += 0.12;
  } else if (variant.conflictSignal === "medium") {
    adjusted += 0.06;
  }

  for (const evidence of variant.favoredBy) {
    if (evidence.updateType === "replace") {
      adjusted += 0.18;
    } else if (evidence.updateType === "negate") {
      adjusted += 0.08;
    }
  }

  return Math.max(0, Math.min(1, Number(adjusted.toFixed(6))));
}

function preferenceSignature(
  dimension: PreferenceDimension,
  value: string,
): PreferenceSignature {
  const text = normalize(value);
  switch (dimension) {
    case "response_style":
      return classifyResponseStyle(text);
    case "language_preference":
      return classifyLanguagePreference(text);
    case "format_preference":
      return classifyFormatPreference(text);
    case "interaction_preference":
      return classifyInteractionPreference(text);
    case "wording_preference":
      return {
        key: `wording:${text.replace(/[^a-z0-9]+/giu, "_").slice(0, 64)}`,
        family: "wording",
      };
    case "identity":
      return {
        key: `identity:${text.replace(/[^a-z0-9]+/giu, "_").slice(0, 64)}`,
        family: "identity",
      };
    case "relationship":
      return {
        key: `relationship:${text.replace(/[^a-z0-9]+/giu, "_").slice(0, 64)}`,
        family: "relationship",
      };
    case "task_topic":
      return {
        key: `task:${text.replace(/[^a-z0-9]+/giu, "_").slice(0, 64)}`,
        family: "task_topic",
      };
    default:
      return {
        key: `${dimension}:${text}`,
        family: dimension,
      };
  }
}

function classifyResponseStyle(text: string): PreferenceSignature {
  const traits: string[] = [];
  if (/(concise|brief|short|key points first|summary first|first.*key points)/u.test(text)) {
    traits.push("concise");
  }
  if (/(detailed|detail|elaboration|expand|in depth|longer)/u.test(text)) {
    traits.push("detailed");
  }
  if (/(formal|professional)/u.test(text)) {
    traits.push("formal");
  }
  if (/(simple english|plain english|non-aggressive|non marketing|natural)/u.test(text)) {
    traits.push("plain");
  }
  if (!traits.length) {
    traits.push(text.replace(/[^a-z0-9]+/giu, "_").slice(0, 48) || "other");
  }
  return { key: `response_style:${traits.sort().join("+")}`, family: "response_style" };
}

function classifyLanguagePreference(text: string): PreferenceSignature {
  const langs: string[] = [];
  if (/(english| en\b|英文)/u.test(text)) langs.push("en");
  if (/(chinese|mandarin| zh\b|中文)/u.test(text)) langs.push("zh");
  if (/(spanish| es\b|西班牙)/u.test(text)) langs.push("es");
  if (/(arabic| ar\b|阿拉伯)/u.test(text)) langs.push("ar");
  if (/(french| fr\b|法语)/u.test(text)) langs.push("fr");
  if (/(russian| ru\b|俄语)/u.test(text)) langs.push("ru");
  const direction =
    /(chinese[-\s]?to[-\s]?english|中译英)/u.test(text) ? "zh_to_en" :
    /(english[-\s]?to[-\s]?chinese|英译中)/u.test(text) ? "en_to_zh" :
    /(english[-\s]?to[-\s]?english|英译英)/u.test(text) ? "en_to_en" :
    /(practice only|focusing.*spanish|only latin american spanish)/u.test(text) ? "practice_es" :
    "general";
  const key = `language:${direction}:${langs.sort().join("+") || "unknown"}`;
  return { key, family: "language_preference" };
}

function classifyFormatPreference(text: string): PreferenceSignature {
  const tags: string[] = [];
  if (/(excel|spreadsheet|csv|tabular|table)/u.test(text)) tags.push("tabular");
  if (/(bullet|numbered|beat sheet|template)/u.test(text)) tags.push("structured");
  if (/(hkdse|headings|report format|lab report)/u.test(text)) tags.push("report");
  if (!tags.length) tags.push(text.replace(/[^a-z0-9]+/giu, "_").slice(0, 48) || "other");
  return { key: `format:${tags.sort().join("+")}`, family: "format_preference" };
}

function classifyInteractionPreference(text: string): PreferenceSignature {
  const tags: string[] = [];
  if (/(confirm|confirmation|before proceeding|double-check)/u.test(text)) tags.push("confirm_first");
  if (/(direct|without analysis|just decide|no analysis)/u.test(text)) tags.push("direct");
  if (/(translate|translation)/u.test(text)) tags.push("translation_flow");
  if (!tags.length) tags.push(text.replace(/[^a-z0-9]+/giu, "_").slice(0, 48) || "other");
  return { key: `interaction:${tags.sort().join("+")}`, family: "interaction_preference" };
}

function signaturesConflict(a: PreferenceSignature, b: PreferenceSignature): boolean {
  if (a.family !== b.family) return false;
  if (a.key === b.key) return false;
  if (a.family === "response_style") {
    return (
      (a.key.includes("concise") && b.key.includes("detailed")) ||
      (a.key.includes("detailed") && b.key.includes("concise"))
    );
  }
  if (a.family === "language_preference") {
    const [aPrefix, aDirection, aLangs] = a.key.split(":");
    const [bPrefix, bDirection, bLangs] = b.key.split(":");
    return aPrefix === bPrefix && aDirection === bDirection && aLangs !== bLangs;
  }
  if (a.family === "interaction_preference") {
    return (
      (a.key.includes("direct") && b.key.includes("confirm_first")) ||
      (a.key.includes("confirm_first") && b.key.includes("direct"))
    );
  }
  if (a.family === "format_preference") {
    return false;
  }
  return false;
}

function normalizeCondition(condition: PreferenceEvidenceRecord["condition"]): string {
  return normalizePreferenceCondition(condition);
}

export function normalizePreferenceCondition(condition: PreferenceCondition): PreferenceCondition {
  return normalizeConditionPhrase(condition);
}

function conditionKeyForEvidence(evidence: PreferenceEvidenceRecord): string {
  const slots = conditionSlotsForEvidence(evidence);
  return conditionKeyFromSlots(slots) || normalizeCondition(evidence.condition);
}

function conditionSlotsForEvidence(evidence: PreferenceEvidenceRecord): PreferenceConditionSlots {
  return normalizeConditionSlots(
    evidence.conditionSlots ?? inferPreferenceConditionSlots(`${evidence.condition} ${evidence.evidenceText}`),
  );
}

export function conditionKeyFromSlots(slots: PreferenceConditionSlots): string {
  return [
    slots.topic ? `topic:${slots.topic}` : "",
    slots.interactionType ? `interaction:${slots.interactionType}` : "",
    slots.language ? `lang:${slots.language}` : "",
    slots.audience ? `audience:${slots.audience}` : "",
  ]
    .filter(Boolean)
    .join("|");
}

export function normalizeConditionSlots(slots: PreferenceConditionSlots): PreferenceConditionSlots {
  return {
    ...(slots.topic ? { topic: normalizeConditionPhrase(slots.topic) } : {}),
    ...(slots.interactionType ? { interactionType: normalizeConditionPhrase(slots.interactionType) } : {}),
    ...(slots.language ? { language: normalizeConditionPhrase(slots.language) } : {}),
    ...(slots.audience ? { audience: normalizeConditionPhrase(slots.audience) } : {}),
  };
}

export function inferPreferenceConditionSlots(text: string): PreferenceConditionSlots {
  const normalized = normalize(text);
  return normalizeConditionSlots({
    ...(inferConditionTopic(normalized) ? { topic: inferConditionTopic(normalized) } : {}),
    ...(inferConditionInteraction(normalized) ? { interactionType: inferConditionInteraction(normalized) } : {}),
    ...(inferConditionLanguage(normalized) ? { language: inferConditionLanguage(normalized) } : {}),
    ...(inferConditionAudience(normalized) ? { audience: inferConditionAudience(normalized) } : {}),
  });
}

function inferConditionTopic(normalized: string): string | undefined {
  if (/academic|paper|manuscript|scholarship|essay|论文|学术|奖学金/u.test(normalized)) return "academic_writing";
  if (/email|letter|message|邮件|信件/u.test(normalized)) return "email_writing";
  if (/translation|translate|翻译|中译英|英译中/u.test(normalized)) return "translation";
  if (/travel|itinerary|景点|旅游|行程/u.test(normalized)) return "travel_planning";
  if (/code|programming|python|javascript|typescript|openpyxl|xmlhttprequest|编程/u.test(normalized)) return "programming";
  if (/health|diet|aip|autoimmune|健康|饮食/u.test(normalized)) return "health";
  if (/story|novel|plot|worldbuilding|小说|故事/u.test(normalized)) return "creative_writing";
  return undefined;
}

function inferConditionInteraction(normalized: string): string | undefined {
  if (/rewrite|polish|edit|proofread|grammar|润色|改写|纠正/u.test(normalized)) return "editing";
  if (/translate|translation|翻译/u.test(normalized)) return "translation";
  if (/explain|describe|说明|解释/u.test(normalized)) return "explanation";
  if (/recommend|suggest|推荐|建议/u.test(normalized)) return "recommendation";
  if (/confirm|confirmation|确认|回复|答复/u.test(normalized)) return "confirmation";
  if (/calculate|calculation|计算/u.test(normalized)) return "calculation";
  return undefined;
}

function inferConditionLanguage(normalized: string): string | undefined {
  if (/english|英文|\ben\b/u.test(normalized)) return "en";
  if (/chinese|mandarin|中文|\bzh\b/u.test(normalized)) return "zh";
  if (/spanish|西班牙|\bes\b/u.test(normalized)) return "es";
  if (/arabic|阿拉伯|\bar\b/u.test(normalized)) return "ar";
  if (/french|法语|\bfr\b/u.test(normalized)) return "fr";
  if (/russian|俄语|\bru\b/u.test(normalized)) return "ru";
  return undefined;
}

function inferConditionAudience(normalized: string): string | undefined {
  if (/professional|business|corporate|client|recruit|职业|商务|客户/u.test(normalized)) return "professional";
  if (/academic|professor|teacher|school|学术|老师|学校/u.test(normalized)) return "academic";
  if (/casual|friend|chat|口语|朋友|聊天/u.test(normalized)) return "casual";
  return undefined;
}

function deriveStatus(
  evidences: PreferenceEvidenceRecord[],
  explicitCount: number,
  implicitCount: number,
  conflictCount: number,
): PreferenceState["status"] {
  const stableVotes = evidences.filter((item) => item.persistenceGuess === "stable").length;
  const ephemeralVotes = evidences.filter((item) => item.persistenceGuess === "ephemeral").length;
  if (conflictCount >= 2 && explicitCount <= 1 && stableVotes === 0) return "ephemeral";
  if (stableVotes >= 2 || (explicitCount >= 2 && ephemeralVotes === 0)) return "stable";
  if (ephemeralVotes >= Math.max(2, explicitCount + implicitCount - 1)) return "ephemeral";
  return "conditional";
}

function deriveStrength(input: {
  confidence: number;
  evidenceCount: number;
  explicitCount: number;
  implicitCount: number;
  lastSeenAt: string;
  status: PreferenceState["status"];
  condition: PreferenceEvidenceRecord["condition"];
  conflictCount: number;
}): number {
  const now = Date.now();
  const ageMs = Math.max(0, now - Date.parse(input.lastSeenAt));
  const ageDays = ageMs / (1000 * 60 * 60 * 24);
  const recencyBonus = ageDays <= 7 ? 0.08 : ageDays <= 30 ? 0.04 : 0;
  const explicitBonus = Math.min(0.3, input.explicitCount * 0.14);
  const implicitBonus = Math.min(0.16, input.implicitCount * 0.06);
  const repeatBonus = Math.min(0.18, Math.max(0, input.evidenceCount - 1) * 0.05);
  const conditionBonus = input.condition ? 0.04 : 0;
  const statusBonus =
    input.status === "stable" ? 0.1 : input.status === "conditional" ? 0.04 : -0.04;
  const conflictPenalty = Math.min(0.3, input.conflictCount * 0.12);
  const score =
    input.confidence * 0.45 +
    explicitBonus +
    implicitBonus +
    repeatBonus +
    conditionBonus +
    recencyBonus +
    statusBonus -
    conflictPenalty;
  return Math.max(0, Math.min(1, Number(score.toFixed(6))));
}

function average(values: number[]): number {
  if (values.length === 0) return 0;
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function normalizeConditionPhrase(value: string | undefined): string {
  const text = normalize(value ?? "");
  if (!text) return "";
  return text
    .replace(/[^a-z0-9]+/giu, "_")
    .replace(/^_+|_+$/gu, "")
    .replace(/_+/gu, "_")
    .slice(0, 48);
}
