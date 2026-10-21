import { appendFile, copyFile, mkdir, mkdtemp, readFile, readdir, writeFile } from "node:fs/promises";
import { randomUUID } from "node:crypto";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { MemoryEventExtractor } from "../src/context/memory/conditional/MemoryEventExtractor.js";
import { applyMemoryEvents } from "../src/context/memory/conditional/ConditionalMemoryStateMachine.js";
import { conditionFromMaybeObject } from "../src/context/memory/conditional/ConditionalMemoryStore.js";
import { conditionSignature } from "../src/context/memory/conditional/conditionSignature.js";
import { retrieveConditionalMemories } from "../src/context/memory/conditional/ConditionalMemoryRetriever.js";
import type {
  ConditionalMemoryOperationHint,
  ConditionalMemoryPolarity,
  ConditionalMemoryScope,
  ConditionalMemoryState,
  MemoryCondition,
  MemoryEvent,
} from "../src/context/memory/conditional/types.js";
import { shouldPromoteToConditionalPreferenceState } from "../src/context/memory/hybridMemoryPolicy.js";
import { createModelRuntime, extractStructuredOutput, type CanonicalOutputSchema } from "../src/model/index.js";
import { getPilotConfigFilePath, loadPilotConfig } from "../src/pilot/index.js";

type JsonObject = Record<string, unknown>;

const SELECTION_SCHEMA: CanonicalOutputSchema = {
  name: "alpsbench_lifecycle_task3_selection",
  strict: true,
  schema: {
    type: "object",
    additionalProperties: false,
    required: ["answer", "reason", "selected_memory_id"],
    properties: {
      answer: { type: "string" },
      reason: { type: "string" },
      selected_memory_id: { type: "string" },
    },
  },
};

const TASK2_UPDATE_SCHEMA: CanonicalOutputSchema = {
  name: "alpsbench_lifecycle_task2_state_update",
  strict: true,
  schema: {
    type: "object",
    additionalProperties: false,
    required: ["keep_memory_ids", "replace_memory_items", "add_memory_items", "delete_memory_ids", "preference_updates"],
    properties: {
      keep_memory_ids: { type: "array", items: { type: "string" } },
      delete_memory_ids: { type: "array", items: { type: "string" } },
      replace_memory_items: {
        type: "array",
        items: {
          type: "object",
          additionalProperties: false,
          required: ["target_memory_id", "memory_item"],
          properties: {
            target_memory_id: { type: "string" },
            memory_item: memoryItemSchema(),
          },
        },
      },
      add_memory_items: {
        type: "array",
        items: memoryItemSchema(),
      },
      preference_updates: {
        type: "array",
        items: {
          type: "object",
          additionalProperties: false,
          required: ["operation", "target_memory_id", "condition", "dimension", "value", "evidence_text"],
          properties: {
            operation: { type: "string", enum: ["reinforce", "replace", "add", "delete", "coexist"] },
            target_memory_id: { type: "string" },
            condition: { type: "string" },
            dimension: { type: "string" },
            value: { type: "string" },
            evidence_text: { type: "string" },
          },
        },
      },
    },
  },
};

function memoryItemSchema(): JsonObject {
  return {
    type: "object",
    additionalProperties: false,
    required: [
      "memory_id",
      "type",
      "label",
      "label_suggestion",
      "value",
      "reasoning",
      "evidence",
      "confidence",
      "time_scope",
      "emotion",
      "preference_attitude",
      "updated_at",
    ],
    properties: {
      memory_id: { type: "string" },
      type: { type: "string" },
      label: { type: "string" },
      label_suggestion: { type: ["string", "null"] },
      value: { type: "string" },
      reasoning: { type: "string" },
      evidence: {
        type: ["object", "null"],
        additionalProperties: false,
        required: ["session_id", "utterance_index", "text"],
        properties: {
          session_id: { type: ["string", "null"] },
          utterance_index: { type: ["number", "null"] },
          text: { type: ["string", "null"] },
        },
      },
      confidence: { type: "number" },
      time_scope: { type: "string" },
      emotion: { type: ["string", "null"] },
      preference_attitude: { type: ["string", "null"] },
      updated_at: { type: "string" },
    },
  };
}

type Task2UpdatePlan = {
  keep_memory_ids: string[];
  replace_memory_items: Array<{ target_memory_id: string; memory_item: JsonObject }>;
  add_memory_items: JsonObject[];
  delete_memory_ids: string[];
  preference_updates: JsonObject[];
};

type LifecycleCheckpoint = {
  sessionId: string;
  task2Prediction: JsonObject;
  task3Prediction: JsonObject;
  diagnostic: JsonObject;
};

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const pilotHome = await mkdtemp(path.join(os.tmpdir(), "pilotdeck-alps-lifecycle-"));
  await copyFile(path.resolve(args.config), getPilotConfigFilePath(pilotHome));
  const env = { ...process.env, PILOT_HOME: pilotHome };
  const snapshot = loadPilotConfig({ projectRoot: path.resolve(args.projectRoot), env });
  const runtime = createModelRuntime(snapshot.config.model);
  const modelRef = resolveModel(snapshot.config.memory?.model, snapshot.config.agent.model);
  let activeSession = "";
  const extractorDebug = new Map<string, JsonObject[]>();
  const extractor = new MemoryEventExtractor({
    runtime,
    model: modelRef,
    timeoutMs: 120_000,
    onDebug: (event) => {
      const rows = extractorDebug.get(activeSession) ?? [];
      rows.push(event);
      extractorDebug.set(activeSession, rows);
    },
  });

  const task1BySession = await readTask1Traces(args.task1TraceDir);
  const task2Rows = await readJsonl(args.task2Input);
  const task3Rows = await readJsonl(args.task3Input);
  const task3References = await readJsonl(args.task3Reference);
  const task2BySession = new Map(task2Rows.map((row) => [String(row.session_id ?? ""), row]));
  const task3BySession = new Map(task3Rows.map((row) => [String(row.session_id ?? ""), row]));
  const sessions = [...task1BySession.keys()]
    .filter((sessionId) => task2BySession.has(sessionId) && task3BySession.has(sessionId))
    .sort()
    .slice(0, args.limit);

  await mkdir(args.outputDir, { recursive: true });
  const checkpointDir = path.join(args.outputDir, "checkpoints");
  await mkdir(checkpointDir, { recursive: true });
  const checkpoints = args.resume
    ? await readLifecycleCheckpoints(checkpointDir)
    : new Map<string, LifecycleCheckpoint>();
  const task2Predictions: JsonObject[] = [];
  const task3Predictions: JsonObject[] = [];
  const diagnostics: JsonObject[] = [];

  for (let index = 0; index < sessions.length; index += 1) {
    const sessionId = sessions[index]!;
    const cached = checkpoints.get(sessionId);
    if (cached) {
      process.stdout.write(`[lifecycle-resume] ${index + 1}/${sessions.length} ${sessionId}\n`);
      task2Predictions.push(cached.task2Prediction);
      task3Predictions.push(cached.task3Prediction);
      diagnostics.push(cached.diagnostic);
      continue;
    }
    process.stdout.write(`[lifecycle] ${index + 1}/${sessions.length} ${sessionId}\n`);
    const task1Trace = task1BySession.get(sessionId)!;
    const task2 = task2BySession.get(sessionId)!;
    const task3 = task3BySession.get(sessionId)!;
    const task2OldItems = getTask2OldMemoryItems(task2);
    const initialStates = mergeStates([
      ...statesFromTask1Trace(task1Trace, sessionId),
      ...task2OldItems.map((item, oldIndex) => stateFromTask2OldMemoryItem(item, sessionId, oldIndex)),
    ]);
    const dialogue = dialogueSegments((task2.input as JsonObject | undefined)?.new_dialogue);
    activeSession = sessionId;
    const task2Plan = await updateTask2MemoryPlan(runtime, modelRef, task2, initialStates);
    const task2Events = task2PlanToEvents(task2Plan, task2OldItems, sessionId, new Date().toISOString());
    const extracted = await extractor.extract({
      sessionId,
      recentUserTurns: dialogue.user,
      recentAssistantTurns: dialogue.assistant,
      currentStates: initialStates,
      createdAt: new Date().toISOString(),
    });
    const admittedEvents = [
      ...task2Events,
      ...extracted.filter((event) => shouldAdmitLifecycleMemory({
        axis: event.axis,
        polarity: event.polarity,
        operationHint: event.operationHint,
      })),
    ];
    const stateUpdate = applyMemoryEvents(initialStates, admittedEvents);
    const updated = stateUpdate.states;
    const task2MemoryItems = assembleTask2MemoryItems(task2OldItems, task2Plan, updated, extracted);
    const task2Prediction = {
      benchmark_id: String(task2.benchmark_id),
      memory_items: task2MemoryItems,
    };

    const task3Input = task3.input as JsonObject;
    const query = String(task3Input.query ?? "");
    const candidates = asObjects(task3Input.candidate_memories);
    const retrievedStates = retrieveConditionalMemories({ query, states: updated, maxItems: 8 });
    const shortlisted = shortlistCandidates(query, candidates, retrievedStates.map((item) => item.state), 24);
    let selection: Awaited<ReturnType<typeof selectTask3Memory>>;
    try {
      selection = await selectTask3Memory(runtime, modelRef, query, shortlisted, retrievedStates.map((item) => item.state));
    } catch (error) {
      if (!args.continueOnError) throw error;
      const failure = {
        session_id: sessionId,
        stage: "task3_selection",
        error: error instanceof Error ? (error.stack ?? error.message) : String(error),
        timestamp: new Date().toISOString(),
      };
      await appendFile(path.join(args.outputDir, "failures.jsonl"), `${JSON.stringify(failure)}\n`, "utf8");
      process.stderr.write(`[lifecycle-skip] ${index + 1}/${sessions.length} ${sessionId}: task3 selection failed\n`);
      continue;
    }
    task2Predictions.push(task2Prediction);
    task3Predictions.push({
      benchmark_id: String(task3.benchmark_id),
      ...selection,
    });
    const diagnostic = {
      session_id: sessionId,
      task1_state_count: initialStates.length,
      task2_update_plan: task2Plan,
      task2_plan_coverage: task2PlanCoverage(task2Plan, task2OldItems),
      task2_state_event_count: task2Events.length,
      task2_extracted_event_count: extracted.length,
      task2_extracted_events: extracted.map((event) => ({
        axis: event.axis,
        value: event.value,
        operation_hint: event.operationHint,
        polarity: event.polarity,
        scope: event.scope,
        evidence: event.evidence,
      })),
      task2_preference_event_count: admittedEvents.length,
      updated_state_count: updated.length,
      state_transitions: stateUpdate.transitions.map((transition) => ({
        operation: transition.operation,
        reason: transition.reason,
        state_id: transition.state?.stateId ?? null,
        value: transition.state?.value ?? null,
        replaced_state_ids: transition.replacedStateIds,
      })),
      task3_candidate_count: candidates.length,
      task3_shortlist_count: shortlisted.length,
      retrieved_state_values: retrievedStates.map((item) => item.state.value),
      selected_memory_id: selection.selected_memory_id,
      extractor_debug: extractorDebug.get(sessionId) ?? [],
    };
    diagnostics.push(diagnostic);
    const checkpoint: LifecycleCheckpoint = {
      sessionId,
      task2Prediction: task2Predictions.at(-1)!,
      task3Prediction: task3Predictions.at(-1)!,
      diagnostic,
    };
    await writeFile(
      path.join(checkpointDir, `${sanitizeFileName(sessionId)}.json`),
      `${JSON.stringify(checkpoint, null, 2)}\n`,
      "utf8",
    );
  }

  await writeJsonl(path.join(args.outputDir, "task2.predictions.jsonl"), task2Predictions);
  await writeJsonl(path.join(args.outputDir, "task3.predictions.jsonl"), task3Predictions);
  await writeJsonl(path.join(args.outputDir, "diagnostics.jsonl"), diagnostics);
  await writeFile(path.join(args.outputDir, "sessions.json"), `${JSON.stringify(sessions, null, 2)}\n`, "utf8");
  const referenceById = new Map(task3References.map((row) => [String(row.benchmark_id), row]));
  const correct = task3Predictions.filter((prediction) => {
    const reference = referenceById.get(String(prediction.benchmark_id));
    const gold = reference?.gold as JsonObject | undefined;
    return String(prediction.selected_memory_id ?? "") === String(gold?.selected_memory_id ?? "");
  }).length;
  const summary = {
    status: "ok",
    requested_sessions: sessions.length,
    sessions: task3Predictions.length,
    failed_sessions: sessions.length - task3Predictions.length,
    task3_correct: correct,
    task3_accuracy: task3Predictions.length > 0 ? correct / task3Predictions.length : 0,
    outputDir: args.outputDir,
  };
  await writeFile(path.join(args.outputDir, "summary.json"), `${JSON.stringify(summary, null, 2)}\n`, "utf8");
  process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
}

async function updateTask2MemoryPlan(
  runtime: ReturnType<typeof createModelRuntime>,
  model: { provider: string; model: string },
  row: JsonObject,
  states: ConditionalMemoryState[],
): Promise<Task2UpdatePlan> {
  const request: Parameters<ReturnType<typeof createModelRuntime>["complete"]>[0] = {
    ...model,
    systemPrompt: [
      "You are the update planner for a conditional long-term memory system.",
      "The system stores p|c memory states and then applies a programmatic state machine.",
      "Given old memory items and new dialogue, output the final memory update plan.",
      "Do not summarize the dialogue. Only update durable user memory.",
      "First, decide exactly one action for every old memory item: keep, replace, or delete.",
      "Use keep only when the old memory remains valid after the new dialogue.",
      "Use replace/delete when the new dialogue corrects, contradicts, narrows, invalidates, or makes an old memory non-durable.",
      "Second, independently scan the new dialogue for additional durable user facts, preferences, goals, constraints, beliefs, relationships, or stable experiences that are not already represented by a kept/replaced old memory.",
      "Use add for those new durable memories. Do not use add for a correction of an old memory; use replace instead.",
      "Use reinforce when new evidence supports an old memory without changing its content.",
      "When replacing an item, preserve its original schema fields such as label, type, time_scope, emotion, and preference_attitude unless the new evidence explicitly changes them.",
      "For add items, use concise values that state the memory itself; include evidence from the new dialogue.",
      "Do not drop valid old memories just because the new dialogue does not mention them.",
      "Do not invent memories from assistant content or task instructions. Store user-specific memory only.",
      "For preference_updates, use condition + dimension + value as the state-machine key/value.",
      "Return JSON only.",
    ].join("\n"),
    messages: [{
      role: "user",
      content: [{
        type: "text",
        text: JSON.stringify({
          benchmark_id: row.benchmark_id,
          session_id: row.session_id,
          stratum: row.stratum,
          old_memory_items: getTask2OldMemoryItems(row),
          current_conditional_states: states.map(renderState),
          old_dialogue: (row.input as JsonObject | undefined)?.old_dialogue ?? [],
          new_dialogue: (row.input as JsonObject | undefined)?.new_dialogue ?? [],
          output_contract: {
            old_item_actions: "Every old memory id must appear in exactly one of keep_memory_ids, replace_memory_items.target_memory_id, or delete_memory_ids.",
            keep_memory_ids: "old memory ids that remain valid and unchanged",
            replace_memory_items: "old memory ids whose content should be updated; each entry has target_memory_id and replacement memory_item",
            add_memory_items: "new durable user memories from new_dialogue that are not duplicates of kept/replaced memories",
            delete_memory_ids: "old memory ids that are invalidated or should no longer be stored as durable memory",
            preference_updates: "atomic state updates: operation, target_memory_id, condition, dimension, value, evidence_text",
          },
        }),
      }],
    }],
    maxOutputTokens: 2400,
    thinking: { enabled: false },
    stream: false,
    outputSchema: TASK2_UPDATE_SCHEMA,
  };
  const response = await completeWithRetry(runtime, request);
  const parsed = extractStructuredOutput(response, { validate: validateTask2UpdatePlan });
  if (!parsed.ok) {
    return emptyTask2Plan(getTask2OldMemoryItems(row));
  }
  return normalizeTask2UpdatePlan(parsed.value as Task2UpdatePlan, getTask2OldMemoryItems(row));
}

function task2PlanToEvents(
  plan: Task2UpdatePlan,
  oldItems: JsonObject[],
  sessionId: string,
  createdAt: string,
): MemoryEvent[] {
  const oldById = new Map(oldItems.map((item) => [String(item.memory_id ?? ""), item]));
  const events: MemoryEvent[] = [];
  for (const update of plan.preference_updates) {
    const value = String(update.value ?? "").trim();
    const evidence = String(update.evidence_text ?? "").trim() || value;
    const operation = String(update.operation ?? "").trim().toLowerCase();
    if (!value && operation !== "delete") continue;
    const targetId = String(update.target_memory_id ?? "").trim();
    const old = oldById.get(targetId);
    const condition = conditionFromUpdate(update, old);
    const axis = String(update.dimension ?? "").trim() || axisFromMemoryItem(old) || "general";
    const oldValue = String(old?.value ?? "").trim();
    const eventValue = operation === "delete" ? oldValue : value;
    if (!eventValue) continue;
    events.push({
      eventId: randomUUID(),
      sessionId,
      sourceRole: "user",
      condition,
      conditionSignature: old ? conditionSignature(condition) : conditionSignature(condition),
      axis,
      value: eventValue,
      polarity: polarityFromMemoryItem(old),
      scope: scopeFromMemoryItem(old),
      operationHint: operationHintFromTask2Operation(operation),
      evidence,
      confidence: old ? 0.86 : 0.78,
      createdAt,
    });
  }
  return events;
}

function assembleTask2MemoryItems(
  oldItems: JsonObject[],
  plan: Task2UpdatePlan,
  states: ConditionalMemoryState[],
  extractedEvents: MemoryEvent[] = [],
): JsonObject[] {
  const oldById = new Map(oldItems.map((item) => [String(item.memory_id ?? ""), item]));
  const deleted = new Set(plan.delete_memory_ids.map((id) => id.trim()).filter(Boolean));
  const replaced = new Map(plan.replace_memory_items.map((entry) => [entry.target_memory_id.trim(), entry.memory_item]));
  for (const update of plan.preference_updates) {
    const operation = String(update.operation ?? "").trim().toLowerCase();
    const targetId = String(update.target_memory_id ?? "").trim();
    if (operation === "delete" && targetId) deleted.add(targetId);
  }

  const result: JsonObject[] = [];
  for (const item of oldItems) {
    const id = String(item.memory_id ?? "").trim();
    if (deleted.has(id)) continue;
    const replacement = replaced.get(id);
    if (replacement) {
      result.push(mergeMemoryItem(item, replacement, id));
    } else {
      result.push(item);
    }
  }
  for (const item of plan.add_memory_items) {
    if (!String(item.value ?? "").trim()) continue;
    result.push(ensureMemoryItemDefaults(item, `m_new_${result.length + 1}`));
  }
  const merged = mergeExtractedEventsIntoMemoryItems(result, oldItems, extractedEvents);
  if (merged.length > 0) return dedupeMemoryItems(merged);
  return dedupeMemoryItems(states.filter(isLiveState).map(stateToMemoryItem));
}

async function selectTask3Memory(
  runtime: ReturnType<typeof createModelRuntime>,
  model: { provider: string; model: string },
  query: string,
  candidates: JsonObject[],
  states: ConditionalMemoryState[],
): Promise<{ answer: string; reason: string; selected_memory_id: string }> {
  const request: Parameters<ReturnType<typeof createModelRuntime>["complete"]>[0] = {
    ...model,
    systemPrompt: [
      "Select the single candidate memory that best answers the current query.",
      "Conditional preference states are supporting context, not answer candidates unless represented in the candidate list.",
      "Return JSON only.",
    ].join("\n"),
    messages: [{
      role: "user",
      content: [{
        type: "text",
        text: JSON.stringify({ query, conditional_preference_states: states.map(renderState), candidate_memories: candidates }),
      }],
    }],
    maxOutputTokens: 1200,
    thinking: { enabled: false },
    stream: false,
    outputSchema: SELECTION_SCHEMA,
  };
  const response = await completeWithRetry(runtime, request);
  const parsed = extractStructuredOutput(response, { validate: validateSelection });
  if (!parsed.ok) {
    const fallback = parseSelectionFromText(JSON.stringify(response), candidates);
    if (fallback) return fallback;
    const first = candidates[0];
    return {
      answer: "",
      reason: `fallback_first_candidate_after_parse_failed:${parsed.reason}`,
      selected_memory_id: String(first?.memory_id ?? ""),
    };
  }
  return parsed.value as { answer: string; reason: string; selected_memory_id: string };
}

function parseSelectionFromText(
  text: string,
  candidates: JsonObject[],
): { answer: string; reason: string; selected_memory_id: string } | null {
  const candidateIds = new Set(candidates.map((candidate) => String(candidate.memory_id ?? "")).filter(Boolean));
  const match = text.match(/\{[\s\S]*\}/u);
  if (match) {
    try {
      const parsed = JSON.parse(match[0]) as JsonObject;
      const selected = String(parsed.selected_memory_id ?? "").trim();
      if (candidateIds.has(selected)) {
        return {
          answer: String(parsed.answer ?? ""),
          reason: String(parsed.reason ?? ""),
          selected_memory_id: selected,
        };
      }
    } catch {
      // Fall through to id scan.
    }
  }
  for (const id of candidateIds) {
    if (id && text.includes(id)) {
      return { answer: "", reason: "fallback_id_scan", selected_memory_id: id };
    }
  }
  return null;
}

async function completeWithRetry(
  runtime: ReturnType<typeof createModelRuntime>,
  request: Parameters<ReturnType<typeof createModelRuntime>["complete"]>[0],
): Promise<Awaited<ReturnType<ReturnType<typeof createModelRuntime>["complete"]>>> {
  let lastError: unknown;
  for (let attempt = 0; attempt < 3; attempt += 1) {
    try {
      return await runtime.complete(request);
    } catch (error) {
      lastError = error;
      if (!isRetryableModelError(error) || attempt === 2) break;
      await sleep(1500 * (attempt + 1));
    }
  }
  throw lastError;
}

function isRetryableModelError(error: unknown): boolean {
  const record = error && typeof error === "object" ? error as { error?: { retryable?: unknown; status?: unknown; code?: unknown } } : {};
  const inner = record.error;
  return inner?.retryable === true ||
    Number(inner?.status) >= 500 ||
    String(inner?.code ?? "").includes("server");
}

async function sleep(ms: number): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, ms));
}

function shortlistCandidates(query: string, candidates: JsonObject[], states: ConditionalMemoryState[], limit: number): JsonObject[] {
  return candidates
    .map((candidate, index) => {
      const value = String(candidate.value ?? "");
      const queryScore = overlap(query, value);
      const stateScore = states.reduce((best, state) => Math.max(best, overlap(state.value, value)), 0);
      return { candidate, index, score: queryScore * 0.68 + stateScore * 0.32 };
    })
    .sort((a, b) => b.score - a.score || a.index - b.index)
    .slice(0, limit)
    .map((item) => item.candidate);
}

function statesFromTask1Trace(trace: JsonObject, sessionId: string): ConditionalMemoryState[] {
  const replay = trace.memoryReplay as JsonObject | undefined;
  const seed = replay?.conditionalSeed as JsonObject | undefined;
  return asObjects(seed?.stateEntries)
    .map((state, index): ConditionalMemoryState | null => {
      const axis = String(state.dimension ?? state.axis ?? "");
      const polarity = normalizePolarity(state.polarity);
      if (!axis || !shouldAdmitLifecycleMemory({ axis, polarity })) return null;
      const condition = conditionFromMaybeObject(state.condition);
      const signature = String(state.conditionSignature ?? "general");
      const value = String(state.value ?? "").trim();
      if (!value) return null;
      const scope = normalizeScope(state.scope);
      const evidence = String(state.evidence ?? value);
      return {
        stateId: `${sessionId}:${index}`,
        sessionId,
        condition,
        conditionSignature: signature,
        axis,
        value,
        polarity,
        scope,
        status: "active",
        strength: number(state.strength, 0.7),
        confidence: number(state.confidence, 0.75),
        evidenceCount: number(state.evidenceCount, 1),
        lastSeenAt: String(state.lastSeenAt ?? new Date(0).toISOString()),
        sourceEventIds: [],
        history: [],
      };
    })
    .filter((state): state is ConditionalMemoryState => Boolean(state));
}

function shouldAdmitLifecycleMemory(candidate: {
  axis?: string;
  polarity?: string;
  operationHint?: string;
}): boolean {
  if (process.env.PILOTDECK_CONDITIONAL_STATE_POLICY !== "preference_only") return true;
  return shouldPromoteToConditionalPreferenceState(candidate);
}

function stateFromTask2OldMemoryItem(item: JsonObject, sessionId: string, index: number): ConditionalMemoryState {
  const condition = conditionFromMemoryItem(item);
  const axis = axisFromMemoryItem(item) || "general";
  const value = String(item.value ?? "").trim();
  const evidenceValue = evidenceTextFromMemoryItem(item) || value;
  return {
    stateId: String(item.memory_id ?? "").trim() || `${sessionId}:old:${index}`,
    sessionId,
    condition,
    conditionSignature: conditionSignature(condition),
    axis,
    value,
    polarity: polarityFromMemoryItem(item),
    scope: scopeFromMemoryItem(item),
    status: "active",
    strength: 0.72,
    confidence: number(item.confidence, 0.75),
    evidenceCount: 1,
    lastSeenAt: String(item.updated_at ?? new Date(0).toISOString()),
    sourceEventIds: [],
    history: value
      ? [{
        value,
        polarity: polarityFromMemoryItem(item),
        operation: "create",
        status: "active",
        confidence: number(item.confidence, 0.75),
        eventId: `seed:${String(item.memory_id ?? index)}`,
        evidence: evidenceValue,
        createdAt: String(item.updated_at ?? new Date(0).toISOString()),
        reason: "seeded_from_task2_existing_memory",
      }]
      : [],
  };
}

function mergeStates(states: ConditionalMemoryState[]): ConditionalMemoryState[] {
  const byId = new Map<string, ConditionalMemoryState>();
  for (const state of states) {
    if (!state.value.trim()) continue;
    const key = state.stateId || `${state.sessionId}:${state.conditionSignature}:${state.axis}:${state.value}`;
    if (!byId.has(key)) byId.set(key, state);
  }
  return [...byId.values()];
}

function stateToMemoryItem(state: ConditionalMemoryState): JsonObject {
  return {
    memory_id: state.stateId,
    type: "direct",
    label: state.polarity === "constraint" ? "Constraints_and_Boundaries/General" : "Preferences/General",
    value: state.value,
    confidence: state.confidence,
    time_scope: state.scope,
    preference_attitude: state.polarity === "disprefer" ? "dislike" : state.polarity === "constraint" ? "requirement" : "preference",
  };
}

function mergeExtractedEventsIntoMemoryItems(
  items: JsonObject[],
  oldItems: JsonObject[],
  events: MemoryEvent[],
): JsonObject[] {
  const result = [...items];
  for (const event of events) {
    const value = event.value.trim();
    if (!value || event.operationHint === "ignore" || event.scope === "task_local") continue;
    if (hasSimilarMemoryValue(result, value)) continue;

    const correction = isCorrectionEvent(event);
    const candidate = eventToMemoryItem(event, `m_extracted_${result.length + 1}`);
    if (correction) {
      const match = findBestMemoryMatch(result.length > 0 ? result : oldItems, event);
      if (match && match.score >= 0.08) {
        result[match.index] = mergeMemoryItem(match.item, candidate, String(match.item.memory_id ?? `m_extracted_${match.index + 1}`));
        continue;
      }
    }
    result.push(candidate);
  }
  return result;
}

function eventToMemoryItem(event: MemoryEvent, fallbackId: string): JsonObject {
  const label = labelFromEvent(event);
  return ensureMemoryItemDefaults({
    memory_id: fallbackId,
    type: event.polarity === "fact" ? "direct" : "indirect",
    label,
    label_suggestion: null,
    value: event.value,
    reasoning: "Extracted from new user dialogue and admitted into conditional memory state.",
    evidence: {
      session_id: event.sessionId,
      utterance_index: null,
      text: event.evidence,
    },
    confidence: event.confidence,
    time_scope: event.scope === "long_term" ? "long_term" : "unknown",
    emotion: null,
    preference_attitude: preferenceAttitudeFromEvent(event),
    updated_at: event.createdAt,
  }, fallbackId);
}

function labelFromEvent(event: MemoryEvent): string {
  const domain = typeof event.condition.domain === "string" && event.condition.domain.trim()
    ? titleToken(event.condition.domain)
    : event.polarity === "fact"
      ? "Personal"
      : "Preferences";
  const axis = event.axis.trim() ? titleToken(event.axis) : "General";
  return `${domain}/${axis}`;
}

function titleToken(value: string): string {
  return value
    .replace(/[^\p{L}\p{N}_]+/gu, "_")
    .split(/_+/u)
    .filter(Boolean)
    .map((token) => token.slice(0, 1).toUpperCase() + token.slice(1))
    .join("_") || "General";
}

function preferenceAttitudeFromEvent(event: MemoryEvent): string | null {
  switch (event.polarity) {
    case "prefer":
      return "preference";
    case "disprefer":
      return "dislike";
    case "constraint":
      return "requirement";
    case "interest":
      return "interest";
    case "need":
      return "need";
    default:
      return null;
  }
}

function hasSimilarMemoryValue(items: JsonObject[], value: string): boolean {
  const normalized = normalizeComparableText(value);
  return items.some((item) => {
    const itemValue = normalizeComparableText(String(item.value ?? ""));
    return itemValue === normalized ||
      itemValue.includes(normalized) ||
      normalized.includes(itemValue) ||
      overlap(itemValue, normalized) >= 0.72;
  });
}

function findBestMemoryMatch(items: JsonObject[], event: MemoryEvent): { item: JsonObject; index: number; score: number } | null {
  let best: { item: JsonObject; index: number; score: number } | null = null;
  const eventText = [
    event.axis,
    event.value,
    event.evidence,
    conditionSignature(event.condition),
  ].join(" ");
  for (let index = 0; index < items.length; index += 1) {
    const item = items[index]!;
    const itemText = [
      item.label,
      item.label_suggestion,
      item.value,
      evidenceTextFromMemoryItem(item),
    ].join(" ");
    const score = overlap(eventText, itemText);
    if (!best || score > best.score) best = { item, index, score };
  }
  return best;
}

function isCorrectionEvent(event: MemoryEvent): boolean {
  if (event.operationHint === "replace" || event.operationHint === "negate") return true;
  const text = `${event.evidence} ${event.value}`.toLowerCase();
  return /\b(correct|correction|wrong|mistaken|actually|instead|not quite|no longer|rather than)\b/u.test(text) ||
    /(?:me equivoqu[eé]|corrijo|corregir|no es|não é|não foi)/iu.test(text) ||
    /(?:更正|纠正|不是|其實不是|其实不是|而是|不再)/u.test(text);
}

function normalizeComparableText(value: string): string {
  return value.toLowerCase().replace(/\s+/gu, " ").trim();
}

function validateTask2UpdatePlan(value: unknown): boolean {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const row = value as JsonObject;
  return Array.isArray(row.keep_memory_ids) &&
    Array.isArray(row.replace_memory_items) &&
    Array.isArray(row.add_memory_items) &&
    Array.isArray(row.delete_memory_ids) &&
    Array.isArray(row.preference_updates);
}

function normalizeTask2UpdatePlan(plan: Task2UpdatePlan, oldItems: JsonObject[]): Task2UpdatePlan {
  const oldIds = new Set(oldItems.map((item) => String(item.memory_id ?? "").trim()).filter(Boolean));
  const replaceEntries = plan.replace_memory_items
    .filter((entry) => entry && typeof entry === "object" && !Array.isArray(entry))
    .map((entry) => ({
      target_memory_id: String(entry.target_memory_id ?? "").trim(),
      memory_item: ensureMemoryItemDefaults(entry.memory_item, String(entry.target_memory_id ?? "").trim()),
    }))
    .filter((entry) => entry.target_memory_id && oldIds.has(entry.target_memory_id) && String(entry.memory_item.value ?? "").trim());
  const replacementTargets = new Set(replaceEntries.map((entry) => entry.target_memory_id));
  const deleted = new Set(
    plan.delete_memory_ids
      .map((id) => String(id ?? "").trim())
      .filter((id) => oldIds.has(id) && !replacementTargets.has(id)),
  );
  return {
    keep_memory_ids: plan.keep_memory_ids
      .map((id) => String(id ?? "").trim())
      .filter((id) => id && oldIds.has(id) && !replacementTargets.has(id) && !deleted.has(id)),
    replace_memory_items: replaceEntries,
    add_memory_items: plan.add_memory_items
      .filter((item) => item && typeof item === "object" && !Array.isArray(item))
      .map((item, index) => ensureMemoryItemDefaults(item, `m_new_${index + 1}`))
      .filter((item) => String(item.value ?? "").trim()),
    delete_memory_ids: [...deleted],
    preference_updates: plan.preference_updates
      .filter((item) => item && typeof item === "object" && !Array.isArray(item))
      .map((item) => ({
        operation: String(item.operation ?? "").trim(),
        target_memory_id: String(item.target_memory_id ?? "").trim(),
        condition: String(item.condition ?? "").trim(),
        dimension: String(item.dimension ?? "").trim(),
        value: String(item.value ?? "").trim(),
        evidence_text: String(item.evidence_text ?? "").trim(),
      }))
      .filter((item) => item.operation && (item.value || item.operation === "delete")),
  };
}

function task2PlanCoverage(plan: Task2UpdatePlan, oldItems: JsonObject[]): JsonObject {
  const oldIds = oldItems.map((item) => String(item.memory_id ?? "").trim()).filter(Boolean);
  const counts = new Map<string, number>();
  const addAction = (id: string): void => {
    if (!id) return;
    counts.set(id, (counts.get(id) ?? 0) + 1);
  };
  for (const id of plan.keep_memory_ids) addAction(String(id ?? "").trim());
  for (const entry of plan.replace_memory_items) addAction(String(entry.target_memory_id ?? "").trim());
  for (const id of plan.delete_memory_ids) addAction(String(id ?? "").trim());
  const missing = oldIds.filter((id) => !counts.has(id));
  const duplicated = [...counts.entries()]
    .filter(([, count]) => count > 1)
    .map(([id, count]) => ({ id, count }));
  return {
    old_count: oldIds.length,
    keep_count: plan.keep_memory_ids.length,
    replace_count: plan.replace_memory_items.length,
    delete_count: plan.delete_memory_ids.length,
    add_count: plan.add_memory_items.length,
    covered_old_count: oldIds.length - missing.length,
    missing_old_action_ids: missing,
    duplicated_old_action_ids: duplicated,
  };
}

function emptyTask2Plan(oldItems: JsonObject[]): Task2UpdatePlan {
  return {
    keep_memory_ids: oldItems.map((item) => String(item.memory_id ?? "").trim()).filter(Boolean),
    replace_memory_items: [],
    add_memory_items: [],
    delete_memory_ids: [],
    preference_updates: [],
  };
}

function getTask2OldMemoryItems(row: JsonObject): JsonObject[] {
  return asObjects((row.input as JsonObject | undefined)?.memory);
}

function mergeMemoryItem(oldItem: JsonObject, replacement: JsonObject, fallbackId: string): JsonObject {
  return ensureMemoryItemDefaults({ ...oldItem, ...replacement, memory_id: replacement.memory_id ?? fallbackId }, fallbackId);
}

function ensureMemoryItemDefaults(item: JsonObject, fallbackId: string): JsonObject {
  return {
    memory_id: String(item.memory_id ?? "").trim() || fallbackId,
    type: String(item.type ?? "").trim() || "direct",
    label: String(item.label ?? "").trim() || "UNMAPPED",
    label_suggestion: item.label_suggestion ?? null,
    value: String(item.value ?? "").trim(),
    reasoning: String(item.reasoning ?? "").trim() || "Updated by conditional memory state transition.",
    evidence: normalizeEvidence(item.evidence, String(item.value ?? "").trim()),
    confidence: number(item.confidence, 0.78),
    time_scope: String(item.time_scope ?? "").trim() || "unknown",
    emotion: item.emotion ?? null,
    preference_attitude: item.preference_attitude ?? null,
    updated_at: String(item.updated_at ?? "").trim() || "2026-07-12T00:00:00+08:00",
  };
}

function normalizeEvidence(evidence: unknown, fallbackText: string): unknown {
  if (evidence && typeof evidence === "object" && !Array.isArray(evidence)) return evidence;
  return {
    session_id: "",
    utterance_index: 0,
    text: typeof evidence === "string" && evidence.trim() ? evidence.trim() : fallbackText,
  };
}

function dedupeMemoryItems(items: JsonObject[]): JsonObject[] {
  const seen = new Set<string>();
  const out: JsonObject[] = [];
  for (const item of items) {
    const key = [
      String(item.memory_id ?? "").trim(),
      String(item.value ?? "").toLowerCase().replace(/\s+/gu, " ").trim(),
    ].join("::");
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(item);
  }
  return out.slice(0, 12);
}

function conditionFromUpdate(update: JsonObject, old: JsonObject | undefined): MemoryCondition {
  if (old) return conditionFromMemoryItem(old);
  const conditionText = String(update.condition ?? "").trim();
  if (!conditionText) return {};
  return { custom: { condition: conditionText } };
}

function conditionFromMemoryItem(item: JsonObject | undefined): MemoryCondition {
  if (!item) return {};
  const label = String(item.label_suggestion ?? item.label ?? "").trim();
  const value = String(item.value ?? "").trim();
  const condition: MemoryCondition = {};
  const lower = `${label} ${value}`.toLowerCase();
  if (/food|diet|meal|snack|coffee|restaurant/u.test(lower)) condition.domain = "food";
  else if (/music|band|playlist|movie|book|story|entertainment/u.test(lower)) condition.domain = "entertainment";
  else if (/write|grammar|translation|language|formal|response|communication/u.test(lower)) condition.domain = "communication";
  else if (/code|technical|programming|software|data|table|excel/u.test(lower)) condition.domain = "technical_work";
  else if (/travel|trip|hotel/u.test(lower)) condition.domain = "travel";
  if (label) condition.custom = { label: label.toLowerCase().replace(/[^\p{L}\p{N}_]+/gu, "_").replace(/^_+|_+$/gu, "") };
  return condition;
}

function axisFromMemoryItem(item: JsonObject | undefined): string | undefined {
  if (!item) return undefined;
  const label = String(item.label_suggestion ?? item.label ?? "").toLowerCase();
  const value = String(item.value ?? "").toLowerCase();
  const text = `${label} ${value}`;
  if (/language|translation|spanish|english|chinese|russian/u.test(text)) return "language_preference";
  if (/format|table|excel|csv|bullet|structure|outline|image prompt|caption/u.test(text)) return "format_preference";
  if (/concise|brief|short|detailed|formal|tone|grammar|style/u.test(text)) return "response_style";
  if (/food|diet|meal|snack|coffee|restaurant/u.test(text)) return "food_preference";
  if (/music|movie|book|story|game|entertainment/u.test(text)) return "entertainment_preference";
  if (/location|occupation|identity|family|pet|car/u.test(text)) return "user_fact";
  return "general";
}

function polarityFromMemoryItem(item: JsonObject | undefined): ConditionalMemoryPolarity {
  const attitude = String(item?.preference_attitude ?? "").toLowerCase();
  const value = String(item?.value ?? "").toLowerCase();
  if (/dislike|avoid|negative|don't|do not|not into|reject/u.test(`${attitude} ${value}`)) return "disprefer";
  if (/require|constraint|must|need/u.test(`${attitude} ${value}`)) return "constraint";
  if (/curious|interest|interested/u.test(`${attitude} ${value}`)) return "interest";
  if (/need|needs/u.test(`${attitude} ${value}`)) return "need";
  return attitude ? "prefer" : "fact";
}

function scopeFromMemoryItem(item: JsonObject | undefined): ConditionalMemoryScope {
  const scope = String(item?.time_scope ?? "").toLowerCase();
  if (scope === "long_term") return "long_term";
  if (scope === "current" || scope === "short_term") return "session";
  return "session";
}

function operationHintFromTask2Operation(operation: string): ConditionalMemoryOperationHint {
  switch (operation) {
    case "replace":
      return "replace";
    case "delete":
      return "negate";
    case "reinforce":
      return "reinforce";
    case "coexist":
      return "exception";
    case "add":
    default:
      return "create_or_update";
  }
}

function evidenceTextFromMemoryItem(item: JsonObject): string {
  const evidence = item.evidence;
  if (typeof evidence === "string") return evidence;
  if (evidence && typeof evidence === "object" && !Array.isArray(evidence)) {
    return String((evidence as JsonObject).text ?? "");
  }
  return "";
}

function dialogueSegments(value: unknown): { user: string[]; assistant: string[] } {
  const out = { user: [] as string[], assistant: [] as string[] };
  for (const turn of asObjects(value)) {
    const role = String(turn.role ?? "");
    const text = String(turn.text ?? "").trim();
    if (!text) continue;
    if (role === "user") out.user.push(text);
    else if (role === "assistant") out.assistant.push(text);
  }
  return out;
}

function renderState(state: ConditionalMemoryState): JsonObject {
  return { condition: state.condition, axis: state.axis, value: state.value, polarity: state.polarity, status: state.status };
}

function isLiveState(state: ConditionalMemoryState): boolean {
  return state.status === "active" || state.status === "pending" || state.status === "session_exception";
}

function overlap(left: string, right: string): number {
  const a = tokens(left);
  const b = tokens(right);
  if (a.size === 0 || b.size === 0) return 0;
  const common = [...a].filter((token) => b.has(token)).length;
  return common / Math.sqrt(a.size * b.size);
}

function tokens(value: string): Set<string> {
  return new Set(value.toLowerCase().split(/[^\p{L}\p{N}_]+/u).filter((token) => token.length > 2 && !STOPWORDS.has(token)));
}

const STOPWORDS = new Set(["the", "and", "for", "with", "user", "this", "that", "from", "into", "want", "wants"]);

function normalizePolarity(value: unknown): ConditionalMemoryPolarity {
  const normalized = String(value ?? "fact");
  if (["prefer", "disprefer", "fact", "need", "interest", "constraint"].includes(normalized)) {
    return normalized as ConditionalMemoryPolarity;
  }
  return "fact";
}

function normalizeScope(value: unknown): ConditionalMemoryScope {
  const normalized = String(value ?? "long_term");
  if (["long_term", "session", "task_local"].includes(normalized)) return normalized as ConditionalMemoryScope;
  return "long_term";
}

function validateSelection(value: unknown): boolean {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const row = value as JsonObject;
  return typeof row.answer === "string" && typeof row.reason === "string" && typeof row.selected_memory_id === "string";
}

function asObjects(value: unknown): JsonObject[] {
  return Array.isArray(value) ? value.filter((item): item is JsonObject => Boolean(item) && typeof item === "object" && !Array.isArray(item)) : [];
}

function number(value: unknown, fallback: number): number {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function resolveModel(memoryModel: string | undefined, agentModel: { provider: string; model: string }): { provider: string; model: string } {
  if (memoryModel) {
    const [provider, ...rest] = memoryModel.split("/");
    if (provider && rest.length > 0) return { provider, model: rest.join("/") };
  }
  return agentModel;
}

async function readTask1Traces(dir: string): Promise<Map<string, JsonObject>> {
  const out = new Map<string, JsonObject>();
  for (const file of await readdir(dir)) {
    if (!file.endsWith(".trace.json")) continue;
    const trace = JSON.parse(await readFile(path.join(dir, file), "utf8")) as JsonObject;
    const row = trace.row as JsonObject | undefined;
    const sessionId = String(row?.session_id ?? "");
    if (sessionId) out.set(sessionId, trace);
  }
  return out;
}

async function readJsonl(file: string): Promise<JsonObject[]> {
  return (await readFile(file, "utf8")).split(/\r?\n/u).map((line) => line.trim()).filter(Boolean).map((line) => JSON.parse(line) as JsonObject);
}

async function writeJsonl(file: string, rows: JsonObject[]): Promise<void> {
  await writeFile(file, `${rows.map((row) => JSON.stringify(row)).join("\n")}\n`, "utf8");
}

async function readLifecycleCheckpoints(dir: string): Promise<Map<string, LifecycleCheckpoint>> {
  const checkpoints = new Map<string, LifecycleCheckpoint>();
  for (const file of await readdir(dir)) {
    if (!file.endsWith(".json")) continue;
    try {
      const checkpoint = JSON.parse(await readFile(path.join(dir, file), "utf8")) as LifecycleCheckpoint;
      if (checkpoint.sessionId && checkpoint.task2Prediction && checkpoint.task3Prediction && checkpoint.diagnostic) {
        checkpoints.set(checkpoint.sessionId, checkpoint);
      }
    } catch {
      // Ignore incomplete checkpoint files left by an interrupted write.
    }
  }
  return checkpoints;
}

function sanitizeFileName(value: string): string {
  return value.replace(/[^a-zA-Z0-9._-]+/gu, "_");
}

function parseArgs(argv: string[]): {
  config: string; projectRoot: string; task1TraceDir: string; task2Input: string; task3Input: string; task3Reference: string; outputDir: string; limit: number; resume: boolean; continueOnError: boolean;
} {
  const values = new Map<string, string>();
  for (let i = 0; i < argv.length; i += 1) {
    if (!argv[i]?.startsWith("--")) continue;
    const key = argv[i]!.slice(2);
    if (key === "resume" || key === "continue-on-error") values.set(key, "1");
    else values.set(key, argv[++i] ?? "");
  }
  const required = ["config", "project-root", "task1-trace-dir", "task2-input", "task3-input", "task3-reference", "output-dir"];
  for (const key of required) if (!values.get(key)) throw new Error(`Missing --${key}`);
  return {
    config: path.resolve(values.get("config")!),
    projectRoot: path.resolve(values.get("project-root")!),
    task1TraceDir: path.resolve(values.get("task1-trace-dir")!),
    task2Input: path.resolve(values.get("task2-input")!),
    task3Input: path.resolve(values.get("task3-input")!),
    task3Reference: path.resolve(values.get("task3-reference")!),
    outputDir: path.resolve(values.get("output-dir")!),
    limit: Math.max(1, Number(values.get("limit") ?? 5)),
    resume: values.get("resume") === "1",
    continueOnError: values.get("continue-on-error") === "1",
  };
}

void main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
