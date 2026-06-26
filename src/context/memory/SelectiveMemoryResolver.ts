import type { MemoryCaptureTurnInput, MemoryResolver, MemoryRetrieveInput, MemoryRetrieveResult } from "./MemoryResolver.js";
import type { ModelRuntime } from "../../model/ModelRuntime.js";
import { MemoryTriggerGate, type MemoryTriggerDecision } from "./MemoryTriggerGate.js";
import { lifecycleStatusForState } from "./MemoryStatePolicy.js";
import { PreferenceExtractor, toEvidenceRecords, type PreferenceExtractorModelRef } from "./PreferenceExtractor.js";
import { SelectiveMemoryRouter } from "./SelectiveMemoryRouter.js";
import {
  SelectiveMemoryStore,
  type PreferenceCandidate,
  type PreferenceEvidenceRecord,
  type RoutedMemoryEntry,
  type RoutedMemoryTarget,
} from "./SelectiveMemoryStore.js";

export type SelectiveMemoryResolverOptions = {
  base: MemoryResolver;
  pilotHome: string;
  projectRoot: string;
  now?: () => Date;
  modelRuntime?: ModelRuntime;
  extractorModel?: PreferenceExtractorModelRef;
  triggerModel?: PreferenceExtractorModelRef;
};

export class SelectiveMemoryResolver implements MemoryResolver {
  private readonly now: () => Date;
  private readonly store: SelectiveMemoryStore;
  private readonly router = new SelectiveMemoryRouter();
  private readonly triggerGate: MemoryTriggerGate;
  private readonly extractor?: PreferenceExtractor;

  constructor(private readonly options: SelectiveMemoryResolverOptions) {
    this.now = options.now ?? (() => new Date());
    this.store = new SelectiveMemoryStore({
      pilotHome: options.pilotHome,
      projectRoot: options.projectRoot,
    });
    this.triggerGate = new MemoryTriggerGate({
      runtime: options.modelRuntime,
      model: options.triggerModel ?? options.extractorModel,
    });
    if (options.modelRuntime && options.extractorModel) {
      this.extractor = new PreferenceExtractor({
        runtime: options.modelRuntime,
        model: options.extractorModel,
      });
    }
  }

  async retrieve(input: MemoryRetrieveInput): Promise<MemoryRetrieveResult> {
    const base = await this.options.base.retrieve(input);
    try {
      const evidences = await this.store.readEvidence(input.sessionId);
      const preferences = await this.store.aggregateEvidence(input.sessionId);
      const selective = await this.store.rebuildEntriesFromPreferenceStates({
        sessionId: input.sessionId,
        states: preferences,
        evidences,
      });
      const contextAllocation = this.router.allocateForContext({
        query: input.query,
        preferences,
        profile: selective.profile,
        taskMemory: selective.task_memory,
      });
      const selectiveContext = renderSelectiveContext({
        rankedPreferences: contextAllocation.rankedPreferences,
        profile: contextAllocation.profileEntries,
        taskMemory: contextAllocation.taskMemoryEntries,
      });

      if (!selectiveContext) {
        return base;
      }

      return {
        ...base,
        systemContext: [base.systemContext?.trim(), selectiveContext].filter(Boolean).join("\n\n"),
        metadata: {
          ...(base.metadata ?? {}),
          selectiveMemory: {
            profileCount: selective.profile.length,
            taskMemoryCount: selective.task_memory.length,
            preferenceCount: preferences.length,
            rankedPreferenceCount: contextAllocation.rankedPreferences.length,
            allocatedProfileCount: contextAllocation.profileEntries.length,
            allocatedTaskMemoryCount: contextAllocation.taskMemoryEntries.length,
            rankedTargets: contextAllocation.rankedTargets,
            allocation: contextAllocation.allocation,
          },
        },
      };
    } catch {
      return base;
    }
  }

  async captureTurn(input: MemoryCaptureTurnInput): Promise<void> {
    await this.options.base.captureTurn(input);
    try {
      const nowIso = this.now().toISOString();
      const currentStates = await this.store.readPreferences(input.sessionId);
      const segments = this.router.collectExtractorSegments({
        messages: input.messages,
        sessionId: input.sessionId,
      });
      const triggerDecision = await this.triggerGate.decide({
        sessionId: input.sessionId,
        userSegments: segments.userSegments,
        assistantSegments: segments.assistantSegments,
        currentPreferenceStates: currentStates,
      });

      let evidences: PreferenceEvidenceRecord[] = [];
      if (this.extractor && shouldRunMemoryExtraction(triggerDecision) && segments.userSegments.length > 0) {
        const extracted = await this.extractor.extract({
          sessionId: input.sessionId,
          recentUserTurns: segments.userSegments,
          recentAssistantTurns: segments.assistantSegments,
          currentPreferenceStates: currentStates,
        });
        evidences = toEvidenceRecords({
          sessionId: input.sessionId,
          createdAt: nowIso,
          evidences: extracted.evidences,
          createEvidence: (value) => this.store.createEvidence(value),
        });
      }

      if (evidences.length > 0) {
        // Evidence is the durable audit log. The retrievable memory buckets are rebuilt
        // from state-machine-approved preference states below.
      } else if (!this.extractor && shouldRunMemoryExtraction(triggerDecision)) {
        const routed = this.router.routeTurn({
          messages: input.messages,
          sessionId: input.sessionId,
          nowIso,
          store: this.store,
        });
        evidences = routed.evidences;
      }

      await this.store.appendEvidence(input.sessionId, evidences);
      const allEvidence = await this.store.readEvidence(input.sessionId);
      const states = await this.store.aggregateEvidence(input.sessionId);
      await this.store.rebuildEntriesFromPreferenceStates({
        sessionId: input.sessionId,
        states,
        evidences: allEvidence,
      });
    } catch {
      // Selective routing is observational for now and must not break turns.
    }
  }
}

function shouldRunMemoryExtraction(decision: MemoryTriggerDecision): boolean {
  return decision.shouldExtract && decision.action === "extract";
}

function renderSelectiveContext(input: {
  rankedPreferences: PreferenceCandidate[];
  profile: RoutedMemoryEntry[];
  taskMemory: RoutedMemoryEntry[];
}): string {
  const sections: string[] = [];
  const renderedPreferences = renderPreferenceCandidates(input.rankedPreferences);
  if (renderedPreferences) sections.push(renderedPreferences);
  const renderedProfile = renderBucket("profile", input.profile);
  if (renderedProfile) sections.push(renderedProfile);
  const renderedTaskMemory = renderBucket("task_memory", input.taskMemory);
  if (renderedTaskMemory) sections.push(renderedTaskMemory);
  return sections.join("\n\n").trim();
}

function renderBucket(target: RoutedMemoryTarget, entries: RoutedMemoryEntry[]): string {
  if (entries.length === 0) return "";
  const heading = target === "profile" ? "Stable Profile Memory" : "Task / Topic Memory";
  const bullets = entries.map((entry) => {
    const evidence = formatEvidenceSnippet(entry.evidence, entry.content);
    return `- [${entry.informationType}] ${entry.content}${evidence ? ` (evidence: ${evidence})` : ""}`;
  });
  return `${heading}:\n${bullets.join("\n")}`;
}

function formatEvidenceSnippet(evidence: string, content: string): string {
  const normalized = evidence.trim().replace(/\s+/gu, " ");
  if (!normalized || normalized.toLowerCase() === content.trim().toLowerCase()) return "";
  return normalized.length > 160 ? `${normalized.slice(0, 157)}...` : normalized;
}

function renderPreferenceCandidates(candidates: PreferenceCandidate[]): string {
  if (candidates.length === 0) return "";
  const lines = candidates.map((candidate) => {
    const lifecycle = lifecycleStatusForState(candidate);
    const suffix = [
      `dim=${candidate.dimension}`,
      `strength=${candidate.strength.toFixed(2)}`,
      `status=${lifecycle}`,
      candidate.lastTransition ? `op=${candidate.lastTransition}` : "",
      `count=${candidate.evidenceCount}`,
      candidate.conditionKey ? `cond=[${candidate.conditionKey}]` : candidate.condition ? `cond=[${candidate.condition}]` : "",
    ]
      .filter(Boolean)
      .join("; ");
    return `- ${candidate.value} (${suffix})`;
  });
  return `Ranked Preference Candidates:\n${lines.join("\n")}`;
}
