import type {
  PreferenceEvidenceRecord,
  PreferenceState,
} from "./SelectiveMemoryStore.js";

export type MemoryLifecycleStatus =
  | "pending"
  | "active_stable"
  | "active_conditional"
  | "session_exception"
  | "weakened"
  | "deprecated"
  | "rejected";

export type MemoryTransitionOperation =
  | "create"
  | "reinforce"
  | "replace"
  | "negate"
  | "weaken"
  | "exception"
  | "ignore"
  | "reject_sensitive";

export type MemoryConflictSignal = "strong" | "medium" | "none";

export type MemoryStateTransitionInput = {
  value: string;
  evidences: PreferenceEvidenceRecord[];
  confidence: number;
  evidenceCount: number;
  explicitCount: number;
  implicitCount: number;
  conflictCount: number;
  lastSeenAt: string;
  condition: string;
  conflictSignal: MemoryConflictSignal;
  targetedBy: PreferenceEvidenceRecord[];
  favoredBy: PreferenceEvidenceRecord[];
};

export type MemoryTransitionFeatures = {
  stableVotes: number;
  conditionalVotes: number;
  ephemeralVotes: number;
  replaceVotes: number;
  negateVotes: number;
  targetedReplaceVotes: number;
  targetedNegateVotes: number;
  favoredReplaceVotes: number;
  favoredNegateVotes: number;
  latestUpdateType: PreferenceEvidenceRecord["updateType"];
  latestPersistenceGuess: PreferenceEvidenceRecord["persistenceGuess"];
  supportScore: number;
  conflictPenalty: number;
};

export type MemoryStateTransition = {
  lifecycleStatus: MemoryLifecycleStatus;
  operation: MemoryTransitionOperation;
  compatibilityStatus: PreferenceState["status"];
  transitionScore: number;
  reason: string;
  features: MemoryTransitionFeatures;
};

export function evaluateMemoryStateTransition(
  input: MemoryStateTransitionInput,
): MemoryStateTransition {
  const features = calculateMemoryTransitionFeatures(input);
  const transitionScore = clamp01(features.supportScore - features.conflictPenalty);

  if (input.evidences.length === 0) {
    return buildTransition("rejected", "ignore", transitionScore, "no_evidence", features);
  }

  if (features.targetedNegateVotes > 0) {
    return buildTransition(
      "deprecated",
      "negate",
      transitionScore,
      "newer_evidence_negates_this_value",
      features,
    );
  }

  if (features.targetedReplaceVotes > 0) {
    const status = transitionScore < 0.4 ? "deprecated" : "weakened";
    return buildTransition(
      status,
      status === "deprecated" ? "replace" : "weaken",
      transitionScore,
      "newer_evidence_replaces_this_value",
      features,
    );
  }

  if (features.latestUpdateType === "negate" || features.favoredNegateVotes > 0) {
    const status = transitionScore >= 0.58 ? "active_conditional" : "pending";
    return buildTransition(
      status,
      "negate",
      transitionScore,
      "current_evidence_records_a_negated_preference",
      features,
    );
  }

  if (features.latestUpdateType === "replace" || features.favoredReplaceVotes > 0) {
    return buildTransition(
      chooseActiveStatus(input, features, transitionScore),
      "replace",
      transitionScore,
      "current_evidence_replaces_a_previous_value",
      features,
    );
  }

  if (isSessionException(input, features)) {
    return buildTransition(
      "session_exception",
      "exception",
      transitionScore,
      "evidence_is_ephemeral_or_current_task_scoped",
      features,
    );
  }

  if (transitionScore < 0.34) {
    return buildTransition(
      "pending",
      "ignore",
      transitionScore,
      "support_below_memory_update_threshold",
      features,
    );
  }

  const operation = input.evidenceCount > 1 ? "reinforce" : "create";
  return buildTransition(
    chooseActiveStatus(input, features, transitionScore),
    operation,
    transitionScore,
    operation === "reinforce" ? "repeated_evidence_supports_same_value" : "new_supported_value",
    features,
  );
}

export function calculateMemoryTransitionFeatures(
  input: MemoryStateTransitionInput,
): MemoryTransitionFeatures {
  const stableVotes = input.evidences.filter((item) => item.persistenceGuess === "stable").length;
  const conditionalVotes = input.evidences.filter((item) => item.persistenceGuess === "conditional").length;
  const ephemeralVotes = input.evidences.filter((item) => item.persistenceGuess === "ephemeral").length;
  const replaceVotes = input.evidences.filter((item) => item.updateType === "replace").length;
  const negateVotes = input.evidences.filter((item) => item.updateType === "negate").length;
  const targetedReplaceVotes = input.targetedBy.filter((item) => item.updateType === "replace").length;
  const targetedNegateVotes = input.targetedBy.filter((item) => item.updateType === "negate").length;
  const favoredReplaceVotes = input.favoredBy.filter((item) => item.updateType === "replace").length;
  const favoredNegateVotes = input.favoredBy.filter((item) => item.updateType === "negate").length;
  const latest = latestEvidence(input.evidences);

  // transition_score = support_score - conflict_penalty.
  // The LLM supplies semantic evidence; this controller decides state changes from bounded signals.
  const supportScore = clamp01(
    input.confidence * 0.45 +
      Math.min(0.28, input.explicitCount * 0.14) +
      Math.min(0.12, input.implicitCount * 0.04) +
      Math.min(0.18, Math.max(0, input.evidenceCount - 1) * 0.06) +
      Math.min(0.12, stableVotes * 0.06) +
      Math.min(0.08, conditionalVotes * 0.04) +
      (input.condition ? 0.04 : 0) +
      conflictSignalBonus(input.conflictSignal),
  );

  const conflictPenalty = clamp01(
    Math.min(0.24, input.conflictCount * 0.08) +
      Math.min(0.28, targetedReplaceVotes * 0.18) +
      Math.min(0.4, targetedNegateVotes * 0.3) +
      Math.min(0.16, ephemeralVotes * 0.08),
  );

  return {
    stableVotes,
    conditionalVotes,
    ephemeralVotes,
    replaceVotes,
    negateVotes,
    targetedReplaceVotes,
    targetedNegateVotes,
    favoredReplaceVotes,
    favoredNegateVotes,
    latestUpdateType: latest?.updateType ?? "new",
    latestPersistenceGuess: latest?.persistenceGuess ?? "conditional",
    supportScore,
    conflictPenalty,
  };
}

function chooseActiveStatus(
  input: MemoryStateTransitionInput,
  features: MemoryTransitionFeatures,
  transitionScore: number,
): Extract<MemoryLifecycleStatus, "active_stable" | "active_conditional" | "pending"> {
  if (
    transitionScore >= 0.72 &&
    (features.stableVotes >= 2 || input.explicitCount >= 2) &&
    features.ephemeralVotes === 0
  ) {
    return "active_stable";
  }
  if (transitionScore >= 0.45) return "active_conditional";
  return "pending";
}

function isSessionException(
  input: MemoryStateTransitionInput,
  features: MemoryTransitionFeatures,
): boolean {
  if (features.latestPersistenceGuess === "ephemeral") return true;
  if (features.ephemeralVotes > 0 && features.stableVotes === 0 && input.evidenceCount <= 2) return true;
  return false;
}

function buildTransition(
  lifecycleStatus: MemoryLifecycleStatus,
  operation: MemoryTransitionOperation,
  transitionScore: number,
  reason: string,
  features: MemoryTransitionFeatures,
): MemoryStateTransition {
  return {
    lifecycleStatus,
    operation,
    compatibilityStatus: compatibilityStatusForLifecycle(lifecycleStatus),
    transitionScore: Number(transitionScore.toFixed(6)),
    reason,
    features,
  };
}

function compatibilityStatusForLifecycle(
  lifecycleStatus: MemoryLifecycleStatus,
): PreferenceState["status"] {
  switch (lifecycleStatus) {
    case "active_stable":
      return "stable";
    case "session_exception":
      return "ephemeral";
    case "deprecated":
    case "rejected":
      return "deprecated";
    case "pending":
    case "weakened":
    case "active_conditional":
      return "conditional";
  }
}

function latestEvidence(
  evidences: PreferenceEvidenceRecord[],
): PreferenceEvidenceRecord | undefined {
  return evidences.reduce<PreferenceEvidenceRecord | undefined>((latest, item) => {
    if (!latest) return item;
    return Date.parse(item.createdAt) > Date.parse(latest.createdAt) ? item : latest;
  }, undefined);
}

function conflictSignalBonus(signal: MemoryConflictSignal): number {
  if (signal === "strong") return 0.08;
  if (signal === "medium") return 0.04;
  return 0;
}

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, Number(value.toFixed(6))));
}
