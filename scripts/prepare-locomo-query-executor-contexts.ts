#!/usr/bin/env tsx

import { mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import path from "node:path";
import {
  buildStructuredReflectiveEvidenceBundle,
  executeStructuredMemoryQueryPlan,
  inferStructuredMemoryQueryPlan,
  renderStructuredExecutionContext,
  renderStructuredQueryPlanContext,
  renderStructuredReflectiveEvidenceBundle,
  retrieveHybridStructuredMemoryStates,
  structuredMemoryRetrievalBudget,
  type StructuredMemoryExecutionResult,
  type StructuredMemoryFact,
  type StructuredMemoryQueryPlan,
  type StructuredMemoryRetrievalResult,
  type StructuredMemoryState,
} from "../src/context/memory/structuredFacts/index.js";

type Json = Record<string, unknown>;

type LocomoCase = {
  case_id: string;
  question_type: string;
  question: string;
  answer: string;
  evidence?: unknown[];
};

type Snapshot = {
  states: StructuredMemoryState[];
  facts?: StructuredMemoryFact[];
  sourceFacts?: StructuredMemoryFact[];
  derivedFacts?: StructuredMemoryFact[];
};

type Options = {
  casesRoot: string;
  snapshotRoot: string;
  fallbackContextsPath?: string;
  modelPlansPath?: string;
  outputDir: string;
  conversationLimit?: number;
  questionLimitPerConversation?: number;
  maxContextChars: number;
};

async function main(): Promise<void> {
  const options = parseArgs(process.argv.slice(2));
  const fallbackContexts = options.fallbackContextsPath
    ? new Map(
        parseJsonl<Json>(await readFile(options.fallbackContextsPath, "utf8"))
          .map((row) => [String(row.case_id ?? ""), row]),
      )
    : new Map<string, Json>();
  const modelPlans = options.modelPlansPath
    ? new Map(
        parseJsonl<Json>(await readFile(options.modelPlansPath, "utf8"))
          .map((row) => [String(row.case_id ?? ""), row]),
      )
    : new Map<string, Json>();
  const conversations = (await readdir(options.casesRoot, { withFileTypes: true }))
    .filter((entry) => entry.isDirectory() && entry.name.startsWith("conv-"))
    .map((entry) => entry.name)
    .sort()
    .slice(0, options.conversationLimit);
  const rows: Json[] = [];
  const operationCounts = new Map<string, number>();
  let executorAnswers = 0;
  let verifiedChains = 0;
  let fallbackContextsUsed = 0;
  let modelPlansAccepted = 0;
  let totalPlannerSeconds = 0;
  let totalPlannerTokens = 0;
  let totalRetrieved = 0;
  let totalRetrievalBudget = 0;

  for (const conversation of conversations) {
    const casesPath = path.join(options.casesRoot, conversation, "long_memory_cases.sample.jsonl");
    const snapshotPath = path.join(options.snapshotRoot, `${conversation}.json`);
    const cases = parseJsonl<LocomoCase>(await readFile(casesPath, "utf8"))
      .slice(0, options.questionLimitPerConversation);
    const snapshot = JSON.parse(await readFile(snapshotPath, "utf8")) as Snapshot;
    const states = snapshot.states ?? [];
    const stateByKey = new Map(states.map((state) => [state.stateKey, state]));
    const facts = snapshot.facts ?? [
      ...(snapshot.sourceFacts ?? []),
      ...(snapshot.derivedFacts ?? []),
    ];
    const factById = new Map(facts.map((fact) => [fact.factId, fact]));

    for (const benchmarkCase of cases) {
      const rulePlan = inferStructuredMemoryQueryPlan({ question: benchmarkCase.question });
      const modelPlanRow = modelPlans.get(benchmarkCase.case_id);
      const parsedModelFrame = parseModelQueryFrame(modelPlanRow?.frame);
      const modelFrame = parsedModelFrame
        ? normalizeModelQueryFrame(benchmarkCase.question, parsedModelFrame, rulePlan)
        : undefined;
      const plan = modelFrame
        ? compileModelQueryFrame(benchmarkCase.question, modelFrame, rulePlan)
        : rulePlan;
      if (modelFrame) modelPlansAccepted += 1;
      totalPlannerSeconds += Number(modelPlanRow?.planner_seconds ?? 0);
      totalPlannerTokens += Number(modelPlanRow?.total_tokens ?? 0);
      const retrievalBudget = structuredMemoryRetrievalBudget(plan);
      const candidates = retrieveHybridStructuredMemoryStates(states, plan, retrievalBudget);
      const execution = plan.shouldExecute
        ? executeStructuredMemoryQueryPlan({
            states,
            plan,
            useEntityProfiles: true,
          })
        : undefined;
      const selected = selectStatesForInjection({ states, candidates, execution, plan });
      const verifiedChain = buildVerifiedConditionalChain({
        question: benchmarkCase.question,
        states,
        plan,
        modelFrame,
      });
      const reflectiveBundle = plan.operation === "abstract"
        ? buildStructuredReflectiveEvidenceBundle({ facts, plan, limit: 18 })
        : undefined;
      const fallback = fallbackContexts.get(benchmarkCase.case_id);
      const fallbackContext = String(fallback?.memory_context ?? "").trim();
      const reliableExecution = isReliableExecution(execution)
        && (!modelFrame || Boolean(verifiedChain));
      const blocks = reliableExecution
        ? [
            renderStructuredExecutionContext(execution),
            renderVerifiedConditionalChain(verifiedChain),
            fallbackContext,
          ]
        : verifiedChain
          ? [renderVerifiedConditionalChain(verifiedChain), fallbackContext]
          : fallbackContext
            ? [fallbackContext]
            : [
                renderStructuredReflectiveEvidenceBundle(reflectiveBundle),
                renderStructuredQueryPlanContext(plan, selected, { includeEvidence: true }),
              ];
      if (verifiedChain) verifiedChains += 1;
      if (fallbackContext) fallbackContextsUsed += 1;
      const memoryContext = blocks.join("\n\n").slice(0, options.maxContextChars);
      const fallbackStates = stringArray(fallback?.retrieved_item_ids)
        .map((stateKey) => stateByKey.get(stateKey))
        .filter((state): state is StructuredMemoryState => Boolean(state));
      const selectedStates = uniqueStates([
        ...(verifiedChain?.states ?? []),
        ...selected.map((item) => item.state),
        ...fallbackStates,
      ]);
      const answerHit = contextMatchesAnswer(
        benchmarkCase.answer,
        selectedStates,
        execution,
        reflectiveBundle?.evidence ?? [],
      );
      const selectedSourceIds = stateSourceIds(selectedStates, factById);
      for (const sourceId of stringArray(fallback?.retrieved_evidence_ids)) {
        addSourceVariants(selectedSourceIds, sourceId);
      }
      for (const item of reflectiveBundle?.evidence ?? []) addSourceVariants(selectedSourceIds, item.sourceTurnId);
      const goldSourceIds = normalizedSourceIds(benchmarkCase.evidence ?? []);
      const evidenceRecall = goldSourceIds.size === 0
        ? 1
        : intersectionSize(goldSourceIds, selectedSourceIds) / goldSourceIds.size;

      operationCounts.set(plan.operation, (operationCounts.get(plan.operation) ?? 0) + 1);
      if (execution?.answer) executorAnswers += 1;
      totalRetrieved += selected.length;
      totalRetrievalBudget += retrievalBudget;
      rows.push({
        case_id: benchmarkCase.case_id,
        question_type: benchmarkCase.question_type,
        question: benchmarkCase.question,
        answer: benchmarkCase.answer,
        evidence: benchmarkCase.evidence ?? [],
        retrieval_method: modelFrame ? "model_assisted_query_executor" : "query_aware_executor",
        retrieval_top_k: selected.length,
        retrieval_budget: retrievalBudget,
        query_operation: plan.operation,
        query_confidence: plan.confidence,
        query_reasons: plan.reasons,
        model_query_planner_used: Boolean(modelFrame),
        model_query_operation: modelFrame?.operation ?? "",
        model_query_entities: modelFrame?.entities ?? [],
        model_query_event: modelFrame?.event ?? "",
        model_query_target_attributes: modelFrame?.targetAttributes ?? [],
        model_query_cardinality: modelFrame?.answerCardinality ?? "",
        planner_seconds: Number(modelPlanRow?.planner_seconds ?? 0),
        planner_prompt_tokens: Number(modelPlanRow?.prompt_tokens ?? 0),
        planner_completion_tokens: Number(modelPlanRow?.completion_tokens ?? 0),
        planner_total_tokens: Number(modelPlanRow?.total_tokens ?? 0),
        executor_used: Boolean(execution?.answer),
        executor_answer: execution?.answer ?? "",
        executor_confidence: execution?.confidence ?? 0,
        executor_used_state_ids: execution?.usedStateKeys ?? [],
        chain_verified: Boolean(verifiedChain),
        chain_target_attribute: verifiedChain?.targetAttribute ?? "",
        chain_target_value: verifiedChain?.targetState.value ?? "",
        chain_source_id: verifiedChain?.sourceTurnId ?? "",
        chain_event_tokens: verifiedChain?.eventTokens ?? [],
        fallback_context_used: Boolean(fallbackContext),
        retrieved_item_ids: uniqueStrings([
          ...selectedStates.map((state) => state.stateKey),
          ...stringArray(fallback?.retrieved_item_ids),
        ]),
        retrieved_evidence_ids: [...selectedSourceIds],
        retrieval_answer_hit: answerHit,
        retrieval_evidence_recall: evidenceRecall,
        memory_context: memoryContext,
      });
    }
    process.stdout.write(
      `[locomo-query-executor] prepared ${conversation} questions=${cases.length} states=${states.length}\n`,
    );
  }

  await mkdir(options.outputDir, { recursive: true });
  await writeFile(
    path.join(options.outputDir, "contexts.jsonl"),
    rows.map((row) => JSON.stringify(row)).join("\n") + "\n",
    "utf8",
  );
  const summary = {
    dataset: "LoCoMo full QA",
    questions: rows.length,
    conversations: conversations.length,
    retrievalMode: modelPlans.size > 0 ? "model_assisted_query_executor" : "query_aware_executor",
    planner: modelPlans.size > 0 ? "qwen_structured_query_frame_with_program_fallback" : "programmatic_structured_query_plan",
    dynamicRetrievalBudget: true,
    maxContextChars: options.maxContextChars,
    meanRetrievalBudget: rows.length > 0 ? totalRetrievalBudget / rows.length : 0,
    meanInjectedStates: rows.length > 0 ? totalRetrieved / rows.length : 0,
    executorAnswerRate: rows.length > 0 ? executorAnswers / rows.length : 0,
    verifiedChainRate: rows.length > 0 ? verifiedChains / rows.length : 0,
    fallbackContextRate: rows.length > 0 ? fallbackContextsUsed / rows.length : 0,
    modelPlannerAcceptanceRate: rows.length > 0 ? modelPlansAccepted / rows.length : 0,
    meanPlannerSeconds: rows.length > 0 ? totalPlannerSeconds / rows.length : 0,
    totalPlannerOperationSeconds: totalPlannerSeconds,
    meanPlannerTokens: rows.length > 0 ? totalPlannerTokens / rows.length : 0,
    totalPlannerTokens,
    retrievalAnswerHitRate: mean(rows.map((row) => Boolean(row.retrieval_answer_hit) ? 1 : 0)),
    retrievalEvidenceRecall: mean(rows.map((row) => Number(row.retrieval_evidence_recall ?? 0))),
    operationCounts: Object.fromEntries([...operationCounts.entries()].sort()),
  };
  await writeFile(
    path.join(options.outputDir, "context_summary.json"),
    JSON.stringify(summary, null, 2) + "\n",
    "utf8",
  );
  process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
}

type VerifiedConditionalChain = {
  states: StructuredMemoryState[];
  targetState: StructuredMemoryState;
  targetAttribute: string;
  sourceTurnId: string;
  subject: string;
  eventTokens: string[];
  evidence: string;
};

type ModelQueryFrame = {
  operation: "direct_lookup" | "condition_chain" | "multi_hop" | "aggregate" | "compare" | "transform" | "abstract";
  entities: string[];
  event: string;
  targetAttributes: string[];
  answerCardinality: "single" | "multiple" | "set" | "count";
  confidence: number;
};

function buildVerifiedConditionalChain(input: {
  question: string;
  states: StructuredMemoryState[];
  plan: StructuredMemoryQueryPlan;
  modelFrame?: ModelQueryFrame;
}): VerifiedConditionalChain | undefined {
  const targetAttribute = input.plan.targetAttribute || input.plan.query.attribute || "";
  if (!targetAttribute || ["aggregate", "abstract", "unsupported"].includes(input.plan.operation)) {
    return undefined;
  }
  if (input.modelFrame && input.modelFrame.answerCardinality !== "single") return undefined;
  const activeStates = input.states.filter((state) => state.status !== "pending");
  const questionTokens = semanticTokens(input.question);
  const modelSubject = input.modelFrame?.entities.find((entity) => questionTokens.has(normalizeTokenText(entity)))
    ?? input.modelFrame?.entities[0]
    ?? "";
  const subject = bestMatchingStateSubject(activeStates, modelSubject)
    || bestQuestionSubject(activeStates, questionTokens);
  const subjectTokens = new Set(semanticTokens(subject));
  const questionEventTokens = [...questionTokens].filter((token) =>
    !subjectTokens.has(token)
      && !QUERY_STOPWORDS.has(token)
      && !targetAttributeTokens(targetAttribute).has(token)
  );
  const modelEventTokens = [...semanticTokens([
    input.modelFrame?.event ?? "",
    ...(input.modelFrame?.entities.slice(1) ?? []),
  ].join(" "))].filter((token) =>
    !subjectTokens.has(token)
      && !QUERY_STOPWORDS.has(token)
      && !targetAttributeTokens(targetAttribute).has(token)
  );
  const eventTokens = questionEventTokens.length > 0 ? questionEventTokens : modelEventTokens;
  if (eventTokens.length === 0) return undefined;

  const sourceGroups = new Map<string, {
    states: StructuredMemoryState[];
    score: number;
    matchedTokens: Set<string>;
  }>();
  for (const state of activeStates) {
    if (subject && normalizeTokenText(state.condition.subject) !== normalizeTokenText(subject)) continue;
    for (const source of stateSources(state)) {
      const searchTokens = semanticTokens([
        state.condition.context ?? "",
        state.value,
        state.canonicalValue,
        source.evidence,
      ].join(" "));
      const matched = new Set(eventTokens.filter((token) => searchTokens.has(token)));
      if (matched.size === 0) continue;
      const coverage = matched.size / eventTokens.length;
      const phraseBonus = normalizedPhraseMatch(source.evidence, eventTokens) ? 2 : 0;
      const score = matched.size * 4 + coverage * 3 + phraseBonus;
      const previous = sourceGroups.get(source.sourceTurnId);
      if (!previous) {
        sourceGroups.set(source.sourceTurnId, { states: [state], score, matchedTokens: matched });
      } else {
        previous.states.push(state);
        previous.score = Math.max(previous.score, score);
        for (const token of matched) previous.matchedTokens.add(token);
      }
    }
  }

  const rankedGroups = [...sourceGroups.entries()]
    .map(([sourceTurnId, group]) => ({ sourceTurnId, ...group }))
    .filter((group) => sufficientEventCoverage(eventTokens, group.matchedTokens))
    .sort((left, right) => right.score - left.score
      || right.matchedTokens.size - left.matchedTokens.size
      || left.sourceTurnId.localeCompare(right.sourceTurnId));
  const best = rankedGroups[0];
  if (!best) return undefined;
  const second = rankedGroups[1];
  if (second && second.score === best.score && second.matchedTokens.size === best.matchedTokens.size) {
    return undefined;
  }

  const linkedStates = uniqueStates([
    ...best.states,
    ...activeStates.filter((state) => stateSources(state).some((source) => source.sourceTurnId === best.sourceTurnId)),
  ]);
  const targetStates = linkedStates.filter((state) => compatibleTargetAttribute(
    targetAttribute,
    state.condition.attribute,
  ));
  const uniqueValues = uniqueStrings(targetStates.map((state) => normalizeTokenText(state.canonicalValue || state.value)));
  if (targetStates.length === 0 || uniqueValues.length !== 1) return undefined;
  const targetState = targetStates
    .sort((left, right) => right.confidence - left.confidence || right.evidenceCount - left.evidenceCount)[0]!;
  const evidence = stateSources(targetState).find((source) => source.sourceTurnId === best.sourceTurnId)?.evidence
    ?? stateSources(best.states[0]!).find((source) => source.sourceTurnId === best.sourceTurnId)?.evidence
    ?? "";
  if (!evidence) return undefined;
  return {
    states: linkedStates,
    targetState,
    targetAttribute,
    sourceTurnId: best.sourceTurnId,
    subject: subject || targetState.condition.subject,
    eventTokens: [...best.matchedTokens],
    evidence,
  };
}

function parseModelQueryFrame(value: unknown): ModelQueryFrame | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const raw = value as Json;
  const operations = new Set<ModelQueryFrame["operation"]>([
    "direct_lookup", "condition_chain", "multi_hop", "aggregate", "compare", "transform", "abstract",
  ]);
  const cardinalities = new Set<ModelQueryFrame["answerCardinality"]>(["single", "multiple", "set", "count"]);
  const operation = String(raw.operation ?? "") as ModelQueryFrame["operation"];
  const answerCardinality = String(raw.answer_cardinality ?? "") as ModelQueryFrame["answerCardinality"];
  if (!operations.has(operation) || !cardinalities.has(answerCardinality)) return undefined;
  return {
    operation,
    entities: stringArray(raw.entities).slice(0, 6),
    event: String(raw.event ?? "").trim().slice(0, 240),
    targetAttributes: stringArray(raw.target_attributes).map(canonicalModelAttribute).filter(Boolean).slice(0, 4),
    answerCardinality,
    confidence: Math.max(0, Math.min(1, Number(raw.confidence ?? 0.75))),
  };
}

function compileModelQueryFrame(
  question: string,
  frame: ModelQueryFrame,
  rulePlan: StructuredMemoryQueryPlan,
): StructuredMemoryQueryPlan {
  const targetAttribute = frame.targetAttributes[0] || rulePlan.targetAttribute || rulePlan.query.attribute || "";
  const subject = frame.entities[0] ? normalizeModelIdentifier(frame.entities[0]) : "";
  const event = frame.event.trim();
  const operation = compileModelOperation(frame, Boolean(event), Boolean(targetAttribute));
  const query: StructuredMemoryQueryPlan["query"] = {
    rawText: question,
    ...(subject ? { subject } : {}),
    ...(targetAttribute ? { attribute: targetAttribute } : {}),
    tokens: semanticTokens(`${question} ${event} ${frame.entities.join(" ")}`),
    ...(event && targetAttribute ? {
      condition: {
        attribute: "event",
        value: event,
        canonicalValue: normalizeTokenText(event),
        tokens: semanticTokens(event),
      },
    } : {}),
  };
  const base: StructuredMemoryQueryPlan = {
    operation,
    shouldExecute: operation !== "unsupported",
    confidence: frame.confidence,
    query,
    reasons: [
      "llm_structured_query_frame",
      `model_operation:${frame.operation}`,
      `answer_cardinality:${frame.answerCardinality}`,
      ...(event ? ["event_anchor"] : []),
    ],
    ...(targetAttribute ? { targetAttribute } : {}),
    ...(frame.entities.length > 0 ? { entities: frame.entities } : {}),
  };
  if (operation === "aggregate") {
    return {
      ...base,
      aggregate: {
        function: frame.answerCardinality === "count" ? "count" : "list",
        ...(targetAttribute ? { attribute: targetAttribute } : {}),
      },
    };
  }
  if (operation === "transform" && rulePlan.transform) return { ...base, transform: rulePlan.transform };
  return base;
}

function compileModelOperation(
  frame: ModelQueryFrame,
  hasEvent: boolean,
  hasTarget: boolean,
): StructuredMemoryQueryPlan["operation"] {
  if (hasEvent && hasTarget && frame.operation === "direct_lookup") return "reverse_lookup";
  if (frame.operation === "condition_chain" || frame.operation === "multi_hop") {
    return hasEvent && hasTarget ? "reverse_lookup" : "abstract";
  }
  if (frame.operation === "aggregate") return "aggregate";
  if (frame.operation === "compare") return "compare";
  if (frame.operation === "transform") return "transform";
  if (frame.operation === "abstract") return "abstract";
  return hasTarget ? "direct_lookup" : "unsupported";
}

function normalizeModelQueryFrame(
  question: string,
  frame: ModelQueryFrame,
  rulePlan: StructuredMemoryQueryPlan,
): ModelQueryFrame {
  const normalizedQuestion = normalizeTokenText(question);
  const explicitCount = /\bhow many\b/u.test(normalizedQuestion);
  const explicitMultiple = explicitCount
    || /\b(list|which|what)\s+(activities|books|fields|places|locations|events|people|things|jobs|hobbies|reasons)\b/u.test(normalizedQuestion)
    || /\b(all|both|several|multiple)\b/u.test(normalizedQuestion)
    || /^(what|where|how)\b.*\b(are|were)\b/u.test(normalizedQuestion);
  const answerCardinality = explicitCount
    ? "count"
    : explicitMultiple
      ? "multiple"
      : "single";
  const operation = inferProgramQueryFrameOperation(
    normalizedQuestion,
    frame,
    rulePlan,
    answerCardinality,
  );
  return { ...frame, operation, answerCardinality };
}

function inferProgramQueryFrameOperation(
  normalizedQuestion: string,
  frame: ModelQueryFrame,
  rulePlan: StructuredMemoryQueryPlan,
  cardinality: ModelQueryFrame["answerCardinality"],
): ModelQueryFrame["operation"] {
  if (rulePlan.operation === "transform") return "transform";
  if (rulePlan.operation === "compare") return "compare";
  if (rulePlan.operation === "recommendation" || rulePlan.operation === "abstract"
    || /\b(would|could|likely|infer|suggests?|implies?|hypothetical)\b/u.test(normalizedQuestion)) {
    return "abstract";
  }
  if (rulePlan.operation === "aggregate" || cardinality === "count" || cardinality === "multiple") {
    return "aggregate";
  }
  if (frame.event && frame.targetAttributes.length > 0) return "condition_chain";
  return frame.targetAttributes.length > 0 ? "direct_lookup" : "abstract";
}

function bestMatchingStateSubject(states: StructuredMemoryState[], entity: string): string {
  const normalized = normalizeTokenText(entity);
  if (!normalized) return "";
  const exact = states.find((state) => normalizeTokenText(state.condition.subject) === normalized);
  if (exact) return exact.condition.subject;
  const entityTokens = semanticTokens(entity);
  const candidates = uniqueStrings(states.map((state) => state.condition.subject))
    .map((subject) => ({ subject, overlap: intersectionSize(semanticTokens(subject), entityTokens) }))
    .filter((item) => item.overlap > 0)
    .sort((left, right) => right.overlap - left.overlap || left.subject.length - right.subject.length);
  return candidates[0]?.subject ?? "";
}

function canonicalModelAttribute(value: string): string {
  const normalized = normalizeModelIdentifier(value);
  const aliases: Record<string, string> = {
    date: "time", datetime: "time", timestamp: "time", when: "time",
    place: "location", where: "location", job: "occupation", work: "occupation",
  };
  return aliases[normalized] ?? normalized;
}

function normalizeModelIdentifier(value: string): string {
  return normalizeTokenText(value).replace(/\s+/gu, "_");
}

function renderVerifiedConditionalChain(chain: VerifiedConditionalChain | undefined): string {
  if (!chain) return "";
  const condition = chain.targetState.condition.context
    ? `; condition=${chain.targetState.condition.context}`
    : "";
  return [
    "Verified conditional memory chain:",
    `MATCH_CHAIN: subject=${chain.subject}; event=${chain.eventTokens.join(" ")}; source=${chain.sourceTurnId}; target=${chain.targetAttribute}`,
    `DERIVED_ANSWER: ${chain.targetState.value}${condition}`,
    `EVIDENCE: \"${compactText(chain.evidence, 240)}\"`,
  ].join("\n");
}

function isReliableExecution(execution: StructuredMemoryExecutionResult | undefined): boolean {
  if (!execution?.answer || execution.usedStateKeys.length === 0) return false;
  if ((execution.warnings?.length ?? 0) > 0) return false;
  return execution.confidence >= 0.9;
}

function bestQuestionSubject(states: StructuredMemoryState[], questionTokens: Set<string>): string {
  const counts = new Map<string, number>();
  for (const state of states) {
    const subject = state.condition.subject;
    const tokens = semanticTokens(subject);
    if (tokens.size === 0 || ![...tokens].every((token) => questionTokens.has(token))) continue;
    counts.set(subject, (counts.get(subject) ?? 0) + 1);
  }
  return [...counts.entries()]
    .sort((left, right) => right[1] - left[1] || right[0].length - left[0].length)[0]?.[0] ?? "";
}

function stateSources(state: StructuredMemoryState): Array<{ sourceTurnId: string; evidence: string }> {
  const rows = state.history
    .filter((item) => item.sourceTurnId && item.evidence)
    .map((item) => ({ sourceTurnId: item.sourceTurnId, evidence: item.evidence }));
  return uniqueBy(rows, (row) => `${row.sourceTurnId}\u0000${row.evidence}`);
}

function sufficientEventCoverage(eventTokens: string[], matched: Set<string>): boolean {
  if (eventTokens.length <= 2) return matched.size >= 1;
  return matched.size >= 2 && matched.size / eventTokens.length >= 0.4;
}

function normalizedPhraseMatch(text: string, tokens: string[]): boolean {
  if (tokens.length < 2) return false;
  return normalizeTokenText(text).includes(tokens.join(" "));
}

function compatibleTargetAttribute(target: string, actual: string): boolean {
  const left = normalizeTokenText(target);
  const right = normalizeTokenText(actual);
  if (left === right) return true;
  const aliases: Record<string, string[]> = {
    time: ["date", "datetime", "timestamp", "year", "month", "day"],
    date: ["time", "datetime", "timestamp", "year", "month", "day"],
    location: ["place", "city", "country", "address"],
    person: ["name", "speaker", "owner"],
  };
  return (aliases[left] ?? []).includes(right) || (aliases[right] ?? []).includes(left);
}

function targetAttributeTokens(attribute: string): Set<string> {
  const tokens = semanticTokens(attribute);
  if (["time", "date", "datetime", "timestamp"].includes(normalizeTokenText(attribute))) {
    for (const token of ["when", "time", "date", "day", "month", "year"]) tokens.add(token);
  }
  return tokens;
}

function semanticTokens(value: string): Set<string> {
  return new Set(normalizeTokenText(value).split(" ").filter((token) => token.length > 1));
}

function normalizeTokenText(value: string): string {
  return value.toLowerCase().replace(/[_-]+/gu, " ")
    .match(/[a-z0-9\u00c0-\u024f\u0400-\u04ff\u4e00-\u9fff]+/gu)?.join(" ") ?? "";
}

function compactText(value: string, limit: number): string {
  const normalized = value.replace(/\s+/gu, " ").trim();
  return normalized.length <= limit ? normalized : `${normalized.slice(0, limit - 3)}...`;
}

function uniqueStates(states: StructuredMemoryState[]): StructuredMemoryState[] {
  return uniqueBy(states, (state) => state.stateKey);
}

function uniqueStrings(values: string[]): string[] {
  return [...new Set(values.filter(Boolean))];
}

function uniqueBy<T>(values: T[], key: (value: T) => string): T[] {
  const seen = new Set<string>();
  return values.filter((value) => {
    const current = key(value);
    if (seen.has(current)) return false;
    seen.add(current);
    return true;
  });
}

function stringArray(value: unknown): string[] {
  return Array.isArray(value) ? value.map((item) => String(item ?? "")).filter(Boolean) : [];
}

const QUERY_STOPWORDS = new Set([
  "a", "an", "and", "are", "at", "be", "been", "being", "by", "did", "do", "does",
  "for", "from", "give", "go", "had", "has", "have", "he", "her", "his", "how", "i",
  "in", "is", "it", "its", "of", "on", "or", "she", "that", "the", "their", "them",
  "they", "this", "to", "was", "were", "what", "when", "where", "which", "who", "why",
  "with", "would", "you", "your",
]);

function selectStatesForInjection(input: {
  states: StructuredMemoryState[];
  candidates: StructuredMemoryRetrievalResult[];
  execution: StructuredMemoryExecutionResult | undefined;
  plan: StructuredMemoryQueryPlan;
}): StructuredMemoryRetrievalResult[] {
  const budget = structuredInjectionBudget(input.plan, Boolean(input.execution?.answer));
  const executionKeys = new Set(input.execution?.usedStateKeys ?? []);
  if (input.execution?.answer && executionKeys.size > 0) {
    const candidateByKey = new Map(input.candidates.map((item) => [item.state.stateKey, item]));
    const executionRows = input.states
      .filter((state) => executionKeys.has(state.stateKey))
      .map((state) => candidateByKey.get(state.stateKey) ?? {
        state,
        score: 1_000,
        reasons: ["executor_evidence"],
      });
    const fallback = input.candidates.filter((item) => !executionKeys.has(item.state.stateKey));
    return [...executionRows, ...fallback].slice(0, budget);
  }
  return input.candidates.slice(0, budget);
}

function structuredInjectionBudget(plan: StructuredMemoryQueryPlan, executed: boolean): number {
  if (plan.operation === "direct_lookup") return executed ? 4 : 6;
  if (plan.operation === "reverse_lookup") return executed ? 8 : 10;
  if (plan.operation === "transform") return executed ? 4 : 6;
  if (plan.operation === "compare") return executed ? 10 : 14;
  if (plan.operation === "aggregate") return executed ? 12 : 20;
  if (plan.operation === "recommendation") return executed ? 8 : 10;
  if (plan.operation === "abstract") return 12;
  return 6;
}

function contextMatchesAnswer(
  answer: string,
  states: StructuredMemoryState[],
  execution: StructuredMemoryExecutionResult | undefined,
  reflectiveEvidence: Array<{ value: string; evidence: string }>,
): boolean {
  const values = [execution?.answer ?? ""];
  for (const state of states) {
    values.push(state.value, state.canonicalValue);
    for (const item of state.history ?? []) values.push(item.value, item.canonicalValue, item.evidence);
  }
  for (const item of reflectiveEvidence) values.push(item.value, item.evidence);
  return values.some((value) => valueMatchesAnswer(value, answer));
}

function valueMatchesAnswer(value: string, answer: string): boolean {
  const left = normalize(value);
  const right = normalize(answer);
  if (!left || !right) return false;
  if (left === right || left.includes(right) || right.includes(left)) return true;
  const leftDigits = left.replace(/\D/gu, "");
  const rightDigits = right.replace(/\D/gu, "");
  return leftDigits.length >= 5 && leftDigits === rightDigits;
}

function stateSourceIds(
  states: StructuredMemoryState[],
  factById: Map<string, StructuredMemoryFact>,
): Set<string> {
  const ids = new Set<string>();
  for (const state of states) {
    for (const item of [...(state.history ?? []), ...(state.transitions ?? [])]) {
      addSourceVariants(ids, item.sourceTurnId);
    }
    for (const factId of [...(state.sourceFactIds ?? []), ...(state.activeSourceFactIds ?? [])]) {
      addSourceVariants(ids, factById.get(factId)?.sourceTurnId ?? "");
    }
  }
  return ids;
}

function normalizedSourceIds(values: unknown[]): Set<string> {
  const ids = new Set<string>();
  for (const value of values) addSourceVariants(ids, String(value ?? ""));
  return ids;
}

function addSourceVariants(target: Set<string>, value: string): void {
  const normalized = value.trim();
  if (!normalized) return;
  target.add(normalized);
  target.add(normalized.replace(/^D+/u, ""));
}

function intersectionSize(left: Set<string>, right: Set<string>): number {
  let count = 0;
  for (const value of left) if (right.has(value)) count += 1;
  return count;
}

function normalize(value: string): string {
  return value.toLowerCase().match(/[a-z0-9\u00c0-\u024f\u0400-\u04ff\u4e00-\u9fff]+/gu)?.join(" ") ?? "";
}

function mean(values: number[]): number {
  return values.length > 0 ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;
}

function parseJsonl<T>(value: string): T[] {
  return value.split(/\r?\n/gu).filter(Boolean).map((line) => JSON.parse(line) as T);
}

function parseArgs(argv: string[]): Options {
  const values = new Map<string, string>();
  for (let index = 0; index < argv.length; index += 1) {
    const key = argv[index];
    if (!key?.startsWith("--")) continue;
    const inline = key.indexOf("=");
    if (inline >= 0) values.set(key.slice(2, inline), key.slice(inline + 1));
    else values.set(key.slice(2), argv[++index] ?? "");
  }
  const required = (name: string): string => {
    const value = values.get(name)?.trim();
    if (!value) throw new Error(`Missing --${name}`);
    return path.resolve(value);
  };
  const optionalPositiveInt = (name: string): number | undefined => {
    const raw = values.get(name);
    if (!raw) return undefined;
    const parsed = Number(raw);
    if (!Number.isInteger(parsed) || parsed <= 0) throw new Error(`Invalid --${name}: ${raw}`);
    return parsed;
  };
  return {
    casesRoot: required("cases-root"),
    snapshotRoot: required("snapshot-root"),
    fallbackContextsPath: values.get("fallback-contexts")
      ? path.resolve(values.get("fallback-contexts")!)
      : undefined,
    modelPlansPath: values.get("model-plans")
      ? path.resolve(values.get("model-plans")!)
      : undefined,
    outputDir: required("output-dir"),
    conversationLimit: optionalPositiveInt("conversation-limit"),
    questionLimitPerConversation: optionalPositiveInt("question-limit-per-conversation"),
    maxContextChars: optionalPositiveInt("max-context-chars") ?? 16_000,
  };
}

main().catch((error) => {
  process.stderr.write(`${error instanceof Error ? error.stack ?? error.message : String(error)}\n`);
  process.exitCode = 1;
});
