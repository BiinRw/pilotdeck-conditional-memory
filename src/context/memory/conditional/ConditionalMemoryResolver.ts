import type { CanonicalMessage } from "../../../model/index.js";
import type { ModelRuntime } from "../../../model/ModelRuntime.js";
import type {
  MemoryCaptureTurnInput,
  MemoryResolver,
  MemoryRetrieveInput,
  MemoryRetrieveResult,
} from "../MemoryResolver.js";
import { MemoryTriggerGate, type MemoryTriggerDecision } from "../MemoryTriggerGate.js";
import { ConditionalMemoryStore } from "./ConditionalMemoryStore.js";
import { MemoryEventExtractor, type MemoryEventExtractorModelRef } from "./MemoryEventExtractor.js";
import {
  renderConditionalMemoryContext,
  retrieveConditionalMemories,
} from "./ConditionalMemoryRetriever.js";

export type ConditionalMemoryResolverOptions = {
  base: MemoryResolver;
  pilotHome: string;
  projectRoot: string;
  now?: () => Date;
  modelRuntime?: ModelRuntime;
  extractorModel?: MemoryEventExtractorModelRef;
  triggerModel?: MemoryEventExtractorModelRef;
};

export class ConditionalMemoryResolver implements MemoryResolver {
  private readonly now: () => Date;
  private readonly store: ConditionalMemoryStore;
  private readonly triggerGate: MemoryTriggerGate;
  private readonly extractor?: MemoryEventExtractor;

  constructor(private readonly options: ConditionalMemoryResolverOptions) {
    this.now = options.now ?? (() => new Date());
    this.store = new ConditionalMemoryStore({
      pilotHome: options.pilotHome,
      projectRoot: options.projectRoot,
    });
    this.triggerGate = new MemoryTriggerGate({
      runtime: options.modelRuntime,
      model: options.triggerModel ?? options.extractorModel,
    });
    if (options.modelRuntime && options.extractorModel) {
      this.extractor = new MemoryEventExtractor({
        runtime: options.modelRuntime,
        model: options.extractorModel,
      });
    }
  }

  async retrieve(input: MemoryRetrieveInput): Promise<MemoryRetrieveResult> {
    const base = await this.options.base.retrieve(input);
    try {
      const states = await this.store.readStates(input.sessionId);
      const retrieved = retrieveConditionalMemories({
        query: input.query,
        states,
        maxItems: 8,
      });
      const conditionalContext = renderConditionalMemoryContext(retrieved);
      if (!conditionalContext) return base;
      return {
        ...base,
        systemContext: [base.systemContext?.trim(), conditionalContext].filter(Boolean).join("\n\n"),
        metadata: {
          ...(base.metadata ?? {}),
          conditionalMemory: {
            stateCount: states.length,
            retrievedCount: retrieved.length,
            retrievedStateIds: retrieved.map((item) => item.state.stateId),
          },
        },
      };
    } catch {
      return base;
    }
  }

  async captureTurn(input: MemoryCaptureTurnInput): Promise<void> {
    await this.options.base.captureTurn(input);
    if (input.errored) return;
    try {
      const segments = collectRecentSegments(input.messages);
      const currentStates = await this.store.readStates(input.sessionId);
      const triggerDecision = await this.triggerGate.decide({
        sessionId: input.sessionId,
        userSegments: segments.userSegments,
        assistantSegments: segments.assistantSegments,
        currentPreferenceStates: [],
      });
      if (!this.extractor || !shouldExtract(triggerDecision) || segments.userSegments.length === 0) {
        return;
      }

      const events = await this.extractor.extract({
        sessionId: input.sessionId,
        recentUserTurns: segments.userSegments,
        recentAssistantTurns: segments.assistantSegments,
        currentStates,
        createdAt: this.now().toISOString(),
      });
      if (events.length === 0) return;
      await this.store.appendEvents(input.sessionId, events.map((event) => this.store.createEvent(event)));
      await this.store.rebuildStates(input.sessionId);
    } catch {
      // Conditional memory is best-effort and must not break the main turn.
    }
  }
}

function shouldExtract(decision: MemoryTriggerDecision): boolean {
  return decision.shouldExtract && decision.action === "extract";
}

function collectRecentSegments(messages: CanonicalMessage[]): { userSegments: string[]; assistantSegments: string[] } {
  const userSegments: string[] = [];
  const assistantSegments: string[] = [];
  for (const message of messages.slice(-8)) {
    const text = message.content
      .map((block) => block.type === "text" ? block.text : "")
      .join("\n")
      .trim();
    if (!text) continue;
    const segments = splitSegments(text);
    if (message.role === "user") userSegments.push(...segments);
    else assistantSegments.push(...segments);
  }
  return {
    userSegments: dedupe(userSegments).slice(-12),
    assistantSegments: dedupe(assistantSegments).slice(-6),
  };
}

function splitSegments(text: string): string[] {
  const normalized = text.replace(/\r\n/gu, "\n");
  const rough = normalized
    .split(/\n{2,}|(?<=[。！？.!?])\s+/u)
    .map((item) => item.trim())
    .filter(Boolean);
  return rough.length > 0 ? rough : [normalized.trim()].filter(Boolean);
}

function dedupe(values: string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const value of values) {
    const key = value.toLowerCase().replace(/\s+/gu, " ").trim();
    if (!key || seen.has(key)) continue;
    seen.add(key);
    out.push(value);
  }
  return out;
}
