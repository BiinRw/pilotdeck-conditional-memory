import { createHash } from "node:crypto";
import {
  conditionSignature,
  inferLocalTemporalScope,
  memoryStateKey,
  normalizeMemoryCondition,
  normalizeText,
} from "./conditionSignature.js";
import type {
  ConditionalMemoryHistoryEntry,
  ConditionalMemoryState,
  ConditionalMemoryStatus,
  ConditionalMemoryTransition,
  MemoryEvent,
} from "./types.js";

export function applyMemoryEvent(
  states: ConditionalMemoryState[],
  event: MemoryEvent,
): { states: ConditionalMemoryState[]; transition: ConditionalMemoryTransition } {
  const normalizedEvent = normalizeEvent(event);
  const activeSameKey = states.filter((state) => isSameStateKey(state, normalizedEvent) && isLiveState(state));
  const sameValue = activeSameKey.find((state) => valuesCompatible(state.value, normalizedEvent.value) && state.polarity === normalizedEvent.polarity);

  if (shouldIgnoreEvent(normalizedEvent)) {
    return {
      states,
      transition: {
        operation: "ignore",
        state: null,
        replacedStateIds: [],
        ignoredEvent: normalizedEvent,
        reason: ignoreReason(normalizedEvent),
      },
    };
  }

  if (normalizedEvent.operationHint === "exception" || normalizedEvent.scope === "task_local") {
    const state = createState(normalizedEvent, "session_exception", 0.42, "current_context_exception");
    return {
      states: upsertState(states, state),
      transition: {
        operation: "exception",
        state,
        replacedStateIds: [],
        reason: "event_is_session_or_task_scoped",
      },
    };
  }

  if (normalizedEvent.operationHint === "negate") {
    const weakened = activeSameKey.map((state) => weakenState(state, normalizedEvent, "negated_by_new_event"));
    return {
      states: replaceStates(states, weakened),
      transition: {
        operation: "negate",
        state: null,
        replacedStateIds: weakened.map((state) => state.stateId),
        reason: "new_event_negates_existing_state",
      },
    };
  }

  if (sameValue && normalizedEvent.operationHint !== "replace") {
    const reinforced = reinforceState(sameValue, normalizedEvent);
    return {
      states: replaceStates(states, [reinforced]),
      transition: {
        operation: "reinforce",
        state: reinforced,
        replacedStateIds: [],
        reason: "same_condition_axis_and_value",
      },
    };
  }

  const conflicts = activeSameKey.filter((state) => !valuesCompatible(state.value, normalizedEvent.value) || state.polarity !== normalizedEvent.polarity);
  const shouldUpdate = normalizedEvent.operationHint === "replace" || conflicts.length > 0;
  const newStatus = statusForNewEvent(normalizedEvent);
  const newState = createState(normalizedEvent, newStatus, initialStrength(normalizedEvent), shouldUpdate ? "created_from_update_event" : "created_from_new_event");
  const weakened = shouldUpdate
    ? conflicts.map((state) => weakenState(state, normalizedEvent, "replaced_by_new_event"))
    : [];

  return {
    states: upsertState(replaceStates(states, weakened), newState),
    transition: {
      operation: shouldUpdate ? "update" : "create",
      state: newState,
      replacedStateIds: weakened.map((state) => state.stateId),
      reason: shouldUpdate ? "same_condition_axis_new_value" : "new_condition_axis_state",
    },
  };
}

export function applyMemoryEvents(
  states: ConditionalMemoryState[],
  events: MemoryEvent[],
): { states: ConditionalMemoryState[]; transitions: ConditionalMemoryTransition[] } {
  let current = [...states];
  const transitions: ConditionalMemoryTransition[] = [];
  for (const event of events.sort((a, b) => Date.parse(a.createdAt) - Date.parse(b.createdAt))) {
    const result = applyMemoryEvent(current, event);
    current = result.states;
    transitions.push(result.transition);
  }
  return {
    states: current.sort(compareStates),
    transitions,
  };
}

export function createStateId(event: Pick<MemoryEvent, "sessionId" | "conditionSignature" | "axis" | "value" | "polarity">): string {
  return createHash("sha1")
    .update([
      memoryStateKey(event),
      normalizeText(event.value),
      event.polarity,
    ].join("::"))
    .digest("hex")
    .slice(0, 16);
}

function createState(event: MemoryEvent, status: ConditionalMemoryStatus, strength: number, reason: string): ConditionalMemoryState {
  const history = [historyEntry(event, status, status === "session_exception" ? "exception" : "create", reason)];
  return {
    stateId: createStateId(event),
    sessionId: event.sessionId,
    condition: event.condition,
    conditionSignature: event.conditionSignature,
    axis: event.axis,
    value: event.value,
    polarity: event.polarity,
    scope: event.scope,
    status,
    strength,
    confidence: event.confidence,
    evidenceCount: 1,
    lastSeenAt: event.createdAt,
    sourceEventIds: [event.eventId],
    history,
  };
}

function reinforceState(state: ConditionalMemoryState, event: MemoryEvent): ConditionalMemoryState {
  const evidenceCount = state.sourceEventIds.includes(event.eventId) ? state.evidenceCount : state.evidenceCount + 1;
  const confidence = clamp01((state.confidence * state.evidenceCount + event.confidence) / Math.max(1, state.evidenceCount + 1));
  const strength = clamp01(state.strength + 0.12 + event.confidence * 0.08);
  return {
    ...state,
    status: strength >= 0.72 && state.scope === "long_term" ? "active" : state.status === "pending" ? "active" : state.status,
    confidence,
    strength,
    evidenceCount,
    lastSeenAt: event.createdAt,
    sourceEventIds: [...new Set([...state.sourceEventIds, event.eventId])],
    history: [...state.history, historyEntry(event, "active", "reinforce", "same_value_reinforced")],
  };
}

function weakenState(state: ConditionalMemoryState, event: MemoryEvent, reason: string): ConditionalMemoryState {
  return {
    ...state,
    status: state.strength <= 0.35 ? "deprecated" : "weakened",
    strength: clamp01(state.strength - 0.32),
    lastSeenAt: event.createdAt,
    history: [...state.history, historyEntry(event, "weakened", "update", reason)],
  };
}

function historyEntry(
  event: MemoryEvent,
  status: ConditionalMemoryStatus,
  operation: ConditionalMemoryHistoryEntry["operation"],
  reason: string,
): ConditionalMemoryHistoryEntry {
  return {
    value: event.value,
    polarity: event.polarity,
    operation,
    status,
    confidence: event.confidence,
    eventId: event.eventId,
    evidence: event.evidence,
    createdAt: event.createdAt,
    reason,
  };
}

function normalizeEvent(event: MemoryEvent): MemoryEvent {
  const localScope = event.operationHint === "exception" || event.scope === "task_local"
    ? inferLocalTemporalScope(event.evidence)
    : undefined;
  const condition = normalizeMemoryCondition({
    ...event.condition,
    ...(localScope
      ? { custom: { ...(event.condition.custom ?? {}), temporal_scope: localScope } }
      : {}),
  });
  return {
    ...event,
    condition,
    conditionSignature: conditionSignature(condition),
    axis: normalizeText(event.axis).replace(/\s+/gu, "_") || "general",
    value: event.value.trim().replace(/\s+/gu, " "),
    evidence: event.evidence.trim().replace(/\s+/gu, " "),
    confidence: clamp01(event.confidence),
  };
}

function shouldIgnoreEvent(event: MemoryEvent): boolean {
  return event.operationHint === "ignore" ||
    event.confidence < 0.28 ||
    event.value.trim().length === 0 ||
    event.evidence.trim().length === 0;
}

function ignoreReason(event: MemoryEvent): string {
  if (event.operationHint === "ignore") return "operation_hint_ignore";
  if (event.confidence < 0.28) return "confidence_too_low";
  if (!event.value.trim()) return "empty_value";
  if (!event.evidence.trim()) return "empty_evidence";
  return "ignored";
}

function statusForNewEvent(event: MemoryEvent): ConditionalMemoryStatus {
  if (event.scope === "session") return "active";
  if (event.confidence >= 0.42) return "active";
  return "pending";
}

function initialStrength(event: MemoryEvent): number {
  const scopeBonus = event.scope === "long_term" ? 0.12 : event.scope === "session" ? 0.04 : -0.08;
  return clamp01(0.32 + event.confidence * 0.48 + scopeBonus);
}

function isSameStateKey(state: ConditionalMemoryState, event: MemoryEvent): boolean {
  return state.sessionId === event.sessionId &&
    state.conditionSignature === event.conditionSignature &&
    normalizeText(state.axis) === normalizeText(event.axis);
}

function isLiveState(state: ConditionalMemoryState): boolean {
  return state.status === "active" || state.status === "pending" || state.status === "session_exception";
}

function valuesCompatible(a: string, b: string): boolean {
  const left = normalizeText(a);
  const right = normalizeText(b);
  if (!left || !right) return false;
  if (left === right) return true;
  return left.includes(right) || right.includes(left);
}

function upsertState(states: ConditionalMemoryState[], state: ConditionalMemoryState): ConditionalMemoryState[] {
  return replaceStates(states, [state]);
}

function replaceStates(states: ConditionalMemoryState[], replacements: ConditionalMemoryState[]): ConditionalMemoryState[] {
  const byId = new Map(states.map((state) => [state.stateId, state]));
  for (const replacement of replacements) byId.set(replacement.stateId, replacement);
  return [...byId.values()].sort(compareStates);
}

function compareStates(a: ConditionalMemoryState, b: ConditionalMemoryState): number {
  if (statusRank(b.status) !== statusRank(a.status)) return statusRank(b.status) - statusRank(a.status);
  if (b.strength !== a.strength) return b.strength - a.strength;
  return Date.parse(b.lastSeenAt) - Date.parse(a.lastSeenAt);
}

function statusRank(status: ConditionalMemoryStatus): number {
  switch (status) {
    case "active":
      return 5;
    case "session_exception":
      return 4;
    case "pending":
      return 3;
    case "weakened":
      return 2;
    case "deprecated":
      return 1;
    case "rejected":
      return 0;
  }
}

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(1, value));
}
