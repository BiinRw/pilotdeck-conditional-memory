import { createHash, randomUUID } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { conditionSignature, normalizeMemoryCondition } from "./conditionSignature.js";
import { applyMemoryEvents } from "./ConditionalMemoryStateMachine.js";
import type {
  ConditionalMemoryState,
  MemoryCondition,
  MemoryEvent,
} from "./types.js";

type EventStoreShape = {
  events: MemoryEvent[];
};

type StateStoreShape = {
  states: ConditionalMemoryState[];
};

export class ConditionalMemoryStore {
  private readonly rootDir: string;

  constructor(
    private readonly options: {
      pilotHome: string;
      projectRoot: string;
    },
  ) {
    const projectHash = createHash("sha1").update(options.projectRoot).digest("hex").slice(0, 16);
    this.rootDir = path.join(options.pilotHome, "conditional-memory", projectHash);
  }

  async appendEvents(sessionId: string, events: MemoryEvent[]): Promise<void> {
    if (events.length === 0) return;
    await mkdir(this.sessionDir(sessionId), { recursive: true });
    const existing = await this.readEvents(sessionId);
    const byId = new Map(existing.map((event) => [event.eventId, event]));
    for (const event of events) byId.set(event.eventId, normalizeEvent(event));
    const merged = [...byId.values()]
      .sort((a, b) => Date.parse(a.createdAt) - Date.parse(b.createdAt))
      .slice(-1000);
    await writeFile(this.eventsPath(sessionId), `${JSON.stringify({ events: merged }, null, 2)}\n`, "utf8");
  }

  async readEvents(sessionId: string): Promise<MemoryEvent[]> {
    try {
      const raw = await readFile(this.eventsPath(sessionId), "utf8");
      const parsed = JSON.parse(raw) as EventStoreShape;
      return Array.isArray(parsed.events) ? parsed.events.map(normalizeEvent) : [];
    } catch {
      return [];
    }
  }

  async readStates(sessionId: string): Promise<ConditionalMemoryState[]> {
    try {
      const raw = await readFile(this.statesPath(sessionId), "utf8");
      const parsed = JSON.parse(raw) as StateStoreShape;
      return Array.isArray(parsed.states) ? parsed.states : [];
    } catch {
      return [];
    }
  }

  async rebuildStates(sessionId: string): Promise<ConditionalMemoryState[]> {
    await mkdir(this.sessionDir(sessionId), { recursive: true });
    const events = await this.readEvents(sessionId);
    const result = applyMemoryEvents([], events);
    await this.writeStates(sessionId, result.states);
    return result.states;
  }

  async writeStates(sessionId: string, states: ConditionalMemoryState[]): Promise<void> {
    await mkdir(this.sessionDir(sessionId), { recursive: true });
    const sorted = [...states].sort((a, b) => {
      if (b.strength !== a.strength) return b.strength - a.strength;
      return Date.parse(b.lastSeenAt) - Date.parse(a.lastSeenAt);
    });
    await writeFile(this.statesPath(sessionId), `${JSON.stringify({ states: sorted }, null, 2)}\n`, "utf8");
  }

  createEvent(input: Omit<MemoryEvent, "eventId" | "conditionSignature"> & {
    eventId?: string;
    conditionSignature?: string;
  }): MemoryEvent {
    const condition = normalizeMemoryCondition(input.condition);
    return normalizeEvent({
      ...input,
      eventId: input.eventId ?? randomUUID(),
      condition,
      conditionSignature: input.conditionSignature ?? conditionSignature(condition),
    });
  }

  private eventsPath(sessionId: string): string {
    return path.join(this.sessionDir(sessionId), "events.json");
  }

  private statesPath(sessionId: string): string {
    return path.join(this.sessionDir(sessionId), "states.json");
  }

  private sessionDir(sessionId: string): string {
    const sessionHash = createHash("sha1").update(sessionId).digest("hex").slice(0, 16);
    return path.join(this.rootDir, sessionHash);
  }
}

export function normalizeEvent(event: MemoryEvent): MemoryEvent {
  const condition = normalizeMemoryCondition(event.condition);
  return {
    ...event,
    condition,
    conditionSignature: event.conditionSignature || conditionSignature(condition),
    axis: normalizeAxis(event.axis),
    value: event.value.trim().replace(/\s+/gu, " "),
    evidence: event.evidence.trim().replace(/\s+/gu, " "),
    confidence: clamp01(event.confidence),
  };
}

export function conditionFromMaybeObject(value: unknown): MemoryCondition {
  if (!value || typeof value !== "object" || Array.isArray(value)) return {};
  const raw = value as Record<string, unknown>;
  const custom = raw.custom && typeof raw.custom === "object" && !Array.isArray(raw.custom)
    ? Object.fromEntries(
        Object.entries(raw.custom as Record<string, unknown>)
          .filter((entry): entry is [string, string] => typeof entry[1] === "string"),
      )
    : undefined;
  return normalizeMemoryCondition({
    ...(typeof raw.domain === "string" ? { domain: raw.domain } : {}),
    ...(typeof raw.task === "string" ? { task: raw.task } : {}),
    ...(typeof raw.object === "string" ? { object: raw.object } : {}),
    ...(typeof raw.audience === "string" ? { audience: raw.audience } : {}),
    ...(typeof raw.language === "string" ? { language: raw.language } : {}),
    ...(typeof raw.channel === "string" ? { channel: raw.channel } : {}),
    ...(custom ? { custom } : {}),
  });
}

function normalizeAxis(value: string): string {
  return value
    .toLowerCase()
    .normalize("NFKC")
    .replace(/[^\p{L}\p{N}_]+/gu, "_")
    .replace(/_+/gu, "_")
    .replace(/^_|_$/gu, "") || "general";
}

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(1, value));
}
