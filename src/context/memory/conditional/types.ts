export type ConditionalMemoryScope = "long_term" | "session" | "task_local";

export type ConditionalMemoryPolarity =
  | "prefer"
  | "disprefer"
  | "fact"
  | "need"
  | "interest"
  | "constraint";

export type ConditionalMemoryOperationHint =
  | "create_or_update"
  | "reinforce"
  | "replace"
  | "negate"
  | "exception"
  | "ignore";

export type ConditionalMemoryStatus =
  | "pending"
  | "active"
  | "session_exception"
  | "weakened"
  | "deprecated"
  | "rejected";

export type ConditionalMemoryTransitionOperation =
  | "create"
  | "reinforce"
  | "update"
  | "negate"
  | "exception"
  | "ignore";

export type MemoryCondition = {
  domain?: string;
  task?: string;
  object?: string;
  audience?: string;
  language?: string;
  channel?: string;
  custom?: Record<string, string>;
};

export type MemoryEvent = {
  eventId: string;
  sessionId: string;
  sourceRole: "user" | "assistant";
  condition: MemoryCondition;
  conditionSignature: string;
  axis: string;
  value: string;
  polarity: ConditionalMemoryPolarity;
  scope: ConditionalMemoryScope;
  operationHint: ConditionalMemoryOperationHint;
  evidence: string;
  confidence: number;
  createdAt: string;
};

export type ConditionalMemoryHistoryEntry = {
  value: string;
  polarity: ConditionalMemoryPolarity;
  operation: ConditionalMemoryTransitionOperation;
  status: ConditionalMemoryStatus;
  confidence: number;
  eventId: string;
  evidence: string;
  createdAt: string;
  reason: string;
};

export type ConditionalMemoryState = {
  stateId: string;
  sessionId: string;
  condition: MemoryCondition;
  conditionSignature: string;
  axis: string;
  value: string;
  polarity: ConditionalMemoryPolarity;
  scope: ConditionalMemoryScope;
  status: ConditionalMemoryStatus;
  strength: number;
  confidence: number;
  evidenceCount: number;
  lastSeenAt: string;
  sourceEventIds: string[];
  history: ConditionalMemoryHistoryEntry[];
};

export type ConditionalMemoryTransition = {
  operation: ConditionalMemoryTransitionOperation;
  state: ConditionalMemoryState | null;
  replacedStateIds: string[];
  ignoredEvent?: MemoryEvent;
  reason: string;
};

export type ConditionalMemoryRetrievalResult = {
  state: ConditionalMemoryState;
  score: number;
  reasons: string[];
};
