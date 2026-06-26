import type { MemoryLifecycleStatus } from "./MemoryStateMachine.js";
import type { PreferenceState } from "./SelectiveMemoryStore.js";

export type MemoryRetrievalPolicyInput = {
  isMemoryQuery: boolean;
};

export function lifecycleStatusForState(state: PreferenceState): MemoryLifecycleStatus {
  if (state.lifecycleStatus) return state.lifecycleStatus;
  switch (state.status) {
    case "stable":
      return "active_stable";
    case "conditional":
      return "active_conditional";
    case "ephemeral":
      return "session_exception";
    case "deprecated":
      return "deprecated";
  }
}

export function shouldWritePreferenceState(state: PreferenceState): boolean {
  switch (lifecycleStatusForState(state)) {
    case "active_stable":
    case "active_conditional":
    case "session_exception":
      return true;
    case "pending":
    case "weakened":
    case "deprecated":
    case "rejected":
      return false;
  }
}

export function shouldRetrievePreferenceState(
  state: PreferenceState,
  input: MemoryRetrievalPolicyInput,
): boolean {
  switch (lifecycleStatusForState(state)) {
    case "active_stable":
    case "active_conditional":
    case "session_exception":
      return true;
    case "pending":
      return input.isMemoryQuery;
    case "weakened":
    case "deprecated":
    case "rejected":
      return false;
  }
}

export function lifecycleRetrievalBoost(
  state: PreferenceState,
  input: MemoryRetrievalPolicyInput,
): number {
  const transitionScore = state.transitionScore ?? state.strength ?? 0.5;
  const confidenceBoost = 0.88 + Math.min(0.24, Math.max(0, transitionScore) * 0.24);
  switch (lifecycleStatusForState(state)) {
    case "active_stable":
      return Number((1.14 * confidenceBoost).toFixed(6));
    case "active_conditional":
      return Number((1.04 * confidenceBoost).toFixed(6));
    case "session_exception":
      return Number(((input.isMemoryQuery ? 1.0 : 0.78) * confidenceBoost).toFixed(6));
    case "pending":
      return input.isMemoryQuery ? 0.62 : 0.18;
    case "weakened":
      return 0.18;
    case "deprecated":
    case "rejected":
      return 0;
  }
}

export function isMemoryLifecycleActive(state: PreferenceState): boolean {
  const lifecycle = lifecycleStatusForState(state);
  return lifecycle === "active_stable" || lifecycle === "active_conditional";
}
