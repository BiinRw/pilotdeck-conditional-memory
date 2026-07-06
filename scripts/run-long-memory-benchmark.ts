import { copyFile, mkdir, mkdtemp, readFile, readdir, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { jsonrepair } from "jsonrepair";
import { createLocalGateway } from "../src/cli/createLocalGateway.js";
import { installGlobalProxy } from "../src/cli/proxy.js";
import {
  buildStructuredEntityProfiles,
  executeStructuredMemoryQueryPlan,
  inferStructuredMemoryQueryPlan,
  normalizeStructuredMemoryFacts,
  readStructuredMemorySnapshot,
  renderStructuredExecutionContext,
  renderStructuredQueryPlanContext,
  renderStructuredMemoryContext,
  retrieveStructuredMemoryStatesForQueryPlan,
  retrieveStructuredMemoryStates,
  structuredMemorySnapshotPath,
  validateStructuredMemoryFactsPayload,
  writeStructuredMemorySnapshot,
  type StructuredMemoryFact,
  type StructuredMemorySnapshot,
  type StructuredMemoryState,
} from "../src/context/index.js";
import type { GatewayEvent } from "../src/gateway/index.js";
import { extractStructuredOutput, type CanonicalMessage, type CanonicalOutputSchema } from "../src/model/index.js";
import { getPilotConfigFilePath } from "../src/pilot/index.js";

installGlobalProxy();

type MemoryStrategy = "vanilla" | "selective" | "conditional" | "oracle";
type StructuredAggregateMode = "executor" | "model" | "hybrid" | "raw_history";

type CliOptions = {
  configPath?: string;
  casesPath: string;
  outputDir: string;
  projectRoot: string;
  pilotHome?: string;
  limit?: number;
  memoryStrategy: MemoryStrategy;
  reuseTracesPath?: string;
  dryRun: boolean;
  continueOnError: boolean;
  isolateCases: boolean;
  structuredOnly: boolean;
  structuredBatchSize: number;
  structuredExtractorModel?: string;
  structuredMaxOutputTokens: number;
  structuredAggregateMode: StructuredAggregateMode;
};

type UnifiedTurn = {
  role: "user" | "assistant" | "speaker";
  speaker?: string;
  content: string;
  timestamp?: string;
  source_id?: string;
  has_answer?: boolean;
};

type UnifiedSession = {
  session_id: string;
  timestamp?: string;
  turns: UnifiedTurn[];
};

type UnifiedCase = {
  benchmark: "longmemeval" | "locomo" | "membench";
  case_id: string;
  source_file: string;
  question: string;
  answer: string;
  question_type?: string;
  question_date?: string;
  choices?: Record<string, string>;
  gold_choice?: string;
  evidence?: unknown;
  sessions: UnifiedSession[];
  history_turn_count: number;
};

type PredictionRow = {
  benchmark: UnifiedCase["benchmark"];
  case_id: string;
  question_type?: string;
  session_id: string;
  answer: string;
  gold_choice?: string;
  hypothesis: string;
  predicted_choice?: string;
  correct: boolean;
  value_correct: boolean;
  token_f1: number;
  captured_turns: number;
  evidence_turns: number;
  structured_fact_count?: number;
  structured_state_count?: number;
  structured_retrieved_count?: number;
  structured_gold_in_state?: boolean;
  structured_gold_in_retrieved?: boolean;
  error?: string;
};

type StructuredMemoryBuildTrace = {
  enabled: boolean;
  model?: string;
  rawFactCount: number;
  normalizedFactCount: number;
  stateCount: number;
  goldInFacts: boolean;
  goldInStates: boolean;
  turnExtractions: Array<{
    sessionId: string;
    sourceId?: string;
    role: string;
    timestamp?: string;
    rawFactCount: number;
    normalizedFactCount: number;
    error?: string;
  }>;
  snapshotPath?: string;
};

type ReuseTraceRow = {
  case_id: string;
  session_id?: string;
  pilot_home?: string;
  prediction?: {
    captured_turns?: number;
  };
};

async function main(): Promise<void> {
  const options = parseArgs(process.argv.slice(2));
  const cases = await readJsonl<UnifiedCase>(path.resolve(options.casesPath), options.limit);
  const outputDir = path.resolve(options.outputDir);
  await mkdir(outputDir, { recursive: true });

  if (options.dryRun) {
    const summary = summarizePlan(cases, options);
    await writeFile(path.join(outputDir, "dry_run_summary.json"), `${JSON.stringify(summary, null, 2)}\n`, "utf8");
    process.stdout.write(`${JSON.stringify({ status: "dry_run", outputDir, summary }, null, 2)}\n`);
    return;
  }

  if (!options.configPath) {
    throw new Error("Missing required --config <path> unless --dry-run is used.");
  }

  const projectRoot = path.resolve(options.projectRoot);
  const predictionPath = path.join(outputDir, "predictions.jsonl");
  const tracePath = path.join(outputDir, "traces.jsonl");
  const predictions: PredictionRow[] = [];
  const traces: string[] = [];
  const reuseTraceMap = options.reuseTracesPath
    ? await readReuseTraceMap(path.resolve(options.reuseTracesPath))
    : undefined;

  const sharedPilotHome = options.isolateCases || reuseTraceMap
    ? undefined
    : await preparePilotHome(options);
  const sharedGateway = sharedPilotHome
    ? createBenchmarkGateway({
        projectRoot,
        pilotHome: sharedPilotHome,
        memoryStrategy: options.memoryStrategy,
      })
    : undefined;

  try {
    for (let index = 0; index < cases.length; index += 1) {
      const benchmarkCase = cases[index];
      const reuseTrace = reuseTraceMap?.get(benchmarkCase.case_id);
      if (reuseTraceMap && !reuseTrace?.pilot_home) {
        throw new Error(`Missing reusable pilot_home for case ${benchmarkCase.case_id} in ${options.reuseTracesPath}.`);
      }
      let casePilotHome = reuseTrace?.pilot_home ?? sharedPilotHome;
      let runtime = sharedGateway;
      if (!runtime) {
        casePilotHome = reuseTrace?.pilot_home ?? await preparePilotHome(options, `pilotdeck-long-memory-${index + 1}-`);
        runtime = createBenchmarkGateway({
          projectRoot,
          pilotHome: casePilotHome,
          memoryStrategy: options.memoryStrategy,
          memoryMode: reuseTrace ? "read_only" : "read_write",
        });
      }
      if (!casePilotHome) {
        throw new Error("Internal error: missing pilotHome for benchmark case.");
      }
      try {
        const result = await runSingleCase({
          index,
          total: cases.length,
          benchmarkCase,
          projectRoot,
          gateway: runtime.gateway,
          registry: runtime.registry,
          pilotHome: casePilotHome,
          skipIngest: Boolean(reuseTrace),
          reusedCapturedTurns: reuseTrace?.prediction?.captured_turns,
          structuredOnly: options.structuredOnly,
          structuredBatchSize: options.structuredBatchSize,
          structuredExtractorModel: options.structuredExtractorModel,
          structuredMaxOutputTokens: options.structuredMaxOutputTokens,
          structuredAggregateMode: options.structuredAggregateMode,
        });
        predictions.push(result.prediction);
        traces.push(JSON.stringify(result.trace));
      } catch (error) {
        const sessionId = `long-memory:${benchmarkCase.benchmark}:${sanitizeId(benchmarkCase.case_id)}`;
        const message = error instanceof Error ? error.message : String(error);
        if (!options.continueOnError) throw error;
        predictions.push({
          benchmark: benchmarkCase.benchmark,
          case_id: benchmarkCase.case_id,
          question_type: benchmarkCase.question_type,
          session_id: sessionId,
          answer: benchmarkCase.answer,
          gold_choice: benchmarkCase.gold_choice,
          hypothesis: "",
          correct: false,
          value_correct: false,
          token_f1: 0,
          captured_turns: 0,
          evidence_turns: countEvidenceTurns(benchmarkCase),
          error: message,
        });
      } finally {
        if (options.isolateCases) runtime.dispose();
      }
      await writeFile(predictionPath, `${predictions.map((row) => JSON.stringify(row)).join("\n")}\n`, "utf8");
      await writeFile(tracePath, `${traces.join("\n")}${traces.length > 0 ? "\n" : ""}`, "utf8");
    }
  } finally {
    sharedGateway?.dispose();
  }

  const summary = summarizePredictions(predictions, {
    memoryStrategy: options.memoryStrategy,
    pilotHome: sharedPilotHome ?? "isolated-per-case",
    projectRoot,
    casesPath: path.resolve(options.casesPath),
    isolateCases: options.isolateCases,
    structuredOnly: options.structuredOnly,
    structuredBatchSize: options.structuredBatchSize,
    structuredMaxOutputTokens: options.structuredMaxOutputTokens,
    structuredAggregateMode: options.structuredAggregateMode,
    ...(options.structuredExtractorModel ? { structuredExtractorModel: options.structuredExtractorModel } : {}),
    ...(options.reuseTracesPath ? { reuseTracesPath: path.resolve(options.reuseTracesPath) } : {}),
  });
  await writeFile(path.join(outputDir, "summary.json"), `${JSON.stringify(summary, null, 2)}\n`, "utf8");
  process.stdout.write(`${JSON.stringify({ status: "ok", outputDir, predictionPath, tracePath, summary }, null, 2)}\n`);
}

function parseArgs(argv: string[]): CliOptions {
  const options: Partial<CliOptions> = {
    outputDir: path.resolve(process.cwd(), "..", "long_memory_benchmark_runs", timestampSlug()),
    projectRoot: process.cwd(),
    memoryStrategy: "conditional",
    dryRun: false,
    continueOnError: true,
    isolateCases: false,
    structuredOnly: false,
    structuredBatchSize: 1,
    structuredMaxOutputTokens: 4000,
    structuredAggregateMode: "executor",
  };

  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (arg === "--config") {
      options.configPath = argv[++index];
    } else if (arg.startsWith("--config=")) {
      options.configPath = arg.slice("--config=".length);
    } else if (arg === "--cases") {
      options.casesPath = argv[++index];
    } else if (arg.startsWith("--cases=")) {
      options.casesPath = arg.slice("--cases=".length);
    } else if (arg === "--output-dir") {
      options.outputDir = argv[++index];
    } else if (arg.startsWith("--output-dir=")) {
      options.outputDir = arg.slice("--output-dir=".length);
    } else if (arg === "--project-root") {
      options.projectRoot = argv[++index];
    } else if (arg.startsWith("--project-root=")) {
      options.projectRoot = arg.slice("--project-root=".length);
    } else if (arg === "--pilot-home") {
      options.pilotHome = argv[++index];
    } else if (arg.startsWith("--pilot-home=")) {
      options.pilotHome = arg.slice("--pilot-home=".length);
    } else if (arg === "--limit") {
      options.limit = Number(argv[++index]);
    } else if (arg.startsWith("--limit=")) {
      options.limit = Number(arg.slice("--limit=".length));
    } else if (arg === "--memory-strategy") {
      options.memoryStrategy = argv[++index] as MemoryStrategy;
    } else if (arg.startsWith("--memory-strategy=")) {
      options.memoryStrategy = arg.slice("--memory-strategy=".length) as MemoryStrategy;
    } else if (arg === "--reuse-traces") {
      options.reuseTracesPath = argv[++index];
    } else if (arg.startsWith("--reuse-traces=")) {
      options.reuseTracesPath = arg.slice("--reuse-traces=".length);
    } else if (arg === "--dry-run") {
      options.dryRun = true;
    } else if (arg === "--fail-fast") {
      options.continueOnError = false;
    } else if (arg === "--isolate-cases") {
      options.isolateCases = true;
    } else if (arg === "--structured-only") {
      options.structuredOnly = true;
    } else if (arg === "--structured-batch-size") {
      options.structuredBatchSize = Number(argv[++index]);
    } else if (arg.startsWith("--structured-batch-size=")) {
      options.structuredBatchSize = Number(arg.slice("--structured-batch-size=".length));
    } else if (arg === "--structured-extractor-model") {
      options.structuredExtractorModel = argv[++index];
    } else if (arg.startsWith("--structured-extractor-model=")) {
      options.structuredExtractorModel = arg.slice("--structured-extractor-model=".length);
    } else if (arg === "--structured-max-output-tokens") {
      options.structuredMaxOutputTokens = Number(argv[++index]);
    } else if (arg.startsWith("--structured-max-output-tokens=")) {
      options.structuredMaxOutputTokens = Number(arg.slice("--structured-max-output-tokens=".length));
    } else if (arg === "--structured-aggregate-mode") {
      options.structuredAggregateMode = argv[++index] as StructuredAggregateMode;
    } else if (arg.startsWith("--structured-aggregate-mode=")) {
      options.structuredAggregateMode = arg.slice("--structured-aggregate-mode=".length) as StructuredAggregateMode;
    }
  }

  if (!options.casesPath) throw new Error("Missing required --cases <path>.");
  if (!["vanilla", "selective", "conditional", "oracle"].includes(String(options.memoryStrategy))) {
    throw new Error(`Unsupported --memory-strategy ${String(options.memoryStrategy)}.`);
  }
  if (options.limit !== undefined && (!Number.isFinite(options.limit) || options.limit < 1)) {
    throw new Error("Invalid --limit; expected a positive number.");
  }
  const structuredBatchSize = options.structuredBatchSize ?? 1;
  if (!Number.isFinite(structuredBatchSize) || structuredBatchSize < 1) {
    throw new Error("Invalid --structured-batch-size; expected a positive number.");
  }
  options.structuredBatchSize = structuredBatchSize;
  const structuredMaxOutputTokens = options.structuredMaxOutputTokens ?? 4000;
  if (!Number.isFinite(structuredMaxOutputTokens) || structuredMaxOutputTokens < 1) {
    throw new Error("Invalid --structured-max-output-tokens; expected a positive number.");
  }
  options.structuredMaxOutputTokens = structuredMaxOutputTokens;
  if (!["executor", "model", "hybrid", "raw_history"].includes(String(options.structuredAggregateMode))) {
    throw new Error("Invalid --structured-aggregate-mode; expected executor, model, hybrid, or raw_history.");
  }

  return options as CliOptions;
}

async function preparePilotHome(options: CliOptions, prefix = "pilotdeck-long-memory-"): Promise<string> {
  const pilotHome = options.pilotHome && !options.isolateCases
    ? path.resolve(options.pilotHome)
    : await mkdtemp(path.join(os.tmpdir(), prefix));
  await mkdir(pilotHome, { recursive: true });
  await copyFile(path.resolve(options.configPath ?? ""), getPilotConfigFilePath(pilotHome));
  return pilotHome;
}

function createBenchmarkGateway(input: {
  projectRoot: string;
  pilotHome: string;
  memoryStrategy: MemoryStrategy;
  memoryMode?: "read_only" | "read_write";
}): ReturnType<typeof createLocalGateway> {
  return createLocalGateway({
    projectRoot: input.projectRoot,
    pilotHome: input.pilotHome,
    skipDefaultProject: true,
    autoElicitation: true,
    memoryMode: input.memoryMode ?? "read_write",
    memoryStrategy: input.memoryStrategy,
    disableTools: true,
    env: {
      ...process.env,
      PILOT_HOME: input.pilotHome,
    },
  });
}

async function runSingleCase(input: {
  index: number;
  total: number;
  benchmarkCase: UnifiedCase;
  projectRoot: string;
  gateway: ReturnType<typeof createLocalGateway>["gateway"];
  registry: ReturnType<typeof createLocalGateway>["registry"];
  pilotHome: string;
  skipIngest?: boolean;
  reusedCapturedTurns?: number;
  structuredOnly?: boolean;
  structuredBatchSize: number;
  structuredExtractorModel?: string;
  structuredMaxOutputTokens: number;
  structuredAggregateMode: StructuredAggregateMode;
}): Promise<{ prediction: PredictionRow; trace: Record<string, unknown> }> {
  const sessionId = `long-memory:${input.benchmarkCase.benchmark}:${sanitizeId(input.benchmarkCase.case_id)}`;
  let capturedTurns = input.reusedCapturedTurns ?? input.benchmarkCase.history_turn_count;
  let structuredMemoryBuild: StructuredMemoryBuildTrace | undefined;
  if (input.skipIngest) {
    process.stdout.write(`[long-memory] ${input.index + 1}/${input.total} replay ${input.benchmarkCase.case_id}\n`);
  } else if (input.structuredOnly) {
    process.stdout.write(`[long-memory] ${input.index + 1}/${input.total} structured-only ${input.benchmarkCase.case_id}\n`);
    capturedTurns = input.benchmarkCase.history_turn_count;
    structuredMemoryBuild = await buildStructuredMemoryForCase({
      registry: input.registry,
      projectRoot: input.projectRoot,
      sessionId,
      pilotHome: input.pilotHome,
      benchmarkCase: input.benchmarkCase,
      batchSize: input.structuredBatchSize,
      extractorModel: input.structuredExtractorModel,
      maxOutputTokens: input.structuredMaxOutputTokens,
    });
  } else {
    process.stdout.write(`[long-memory] ${input.index + 1}/${input.total} ingest ${input.benchmarkCase.case_id}\n`);
    capturedTurns = await captureHistory({
      registry: input.registry,
      projectRoot: input.projectRoot,
      sessionId,
      benchmarkCase: input.benchmarkCase,
    });
    await flushMemory(input.registry, input.projectRoot, sessionId);
    structuredMemoryBuild = await buildStructuredMemoryForCase({
      registry: input.registry,
      projectRoot: input.projectRoot,
      sessionId,
      pilotHome: input.pilotHome,
      benchmarkCase: input.benchmarkCase,
      batchSize: input.structuredBatchSize,
      extractorModel: input.structuredExtractorModel,
      maxOutputTokens: input.structuredMaxOutputTokens,
    });
  }
  process.stdout.write(`[long-memory] ${input.index + 1}/${input.total} ask ${input.benchmarkCase.case_id}\n`);
  const final = await askFinalQuestion({
    gateway: input.gateway,
    registry: input.registry,
    projectRoot: input.projectRoot,
    sessionId,
    benchmarkCase: input.benchmarkCase,
    pilotHome: input.pilotHome,
    structuredAggregateMode: input.structuredAggregateMode,
  });
  const prediction = scorePrediction({
    benchmarkCase: input.benchmarkCase,
    sessionId,
    hypothesis: final.assistantText,
    capturedTurns,
    memoryContext: final.memoryContext,
  });
  return {
    prediction,
    trace: {
      benchmark: input.benchmarkCase.benchmark,
      case_id: input.benchmarkCase.case_id,
      session_id: sessionId,
      pilot_home: input.pilotHome,
      final_prompt: final.prompt,
      base_final_prompt: final.basePrompt,
      memory_context: final.memoryContext,
      ...(structuredMemoryBuild ? { structured_memory_build: structuredMemoryBuild } : {}),
      assistant_text: final.assistantText,
      events: final.events,
      prediction,
    },
  };
}

async function captureHistory(input: {
  registry: ReturnType<typeof createLocalGateway>["registry"];
  projectRoot: string;
  sessionId: string;
  benchmarkCase: UnifiedCase;
}): Promise<number> {
  const runtime = input.registry.resolve(input.projectRoot);
  if (!runtime.memory) {
    throw new Error("Memory is not enabled for this runtime.");
  }
  let captured = 0;
  const totalTurns = input.benchmarkCase.sessions.reduce((sum, session) => sum + session.turns.length, 0);
  for (const session of input.benchmarkCase.sessions) {
    for (const turn of session.turns) {
      process.stdout.write(`[long-memory] capture ${input.benchmarkCase.case_id} ${captured + 1}/${totalTurns} ${turn.source_id ?? ""}\n`);
      await runtime.memory.captureTurn({
        sessionId: input.sessionId,
        projectRoot: input.projectRoot,
        messages: [textMessage("user", renderHistoryRecord(input.benchmarkCase, session, turn))],
        errored: false,
      });
      captured += 1;
    }
  }
  return captured;
}

async function flushMemory(
  registry: ReturnType<typeof createLocalGateway>["registry"],
  projectRoot: string,
  sessionId: string,
): Promise<void> {
  const runtime = registry.resolve(projectRoot);
  const service = runtime.memoryService as {
    flush?: (options?: { batchSize?: number; sessionKeys?: string[]; reason?: string }) => Promise<unknown>;
  } | undefined;
  if (!service?.flush) return;
  process.stdout.write(`[long-memory] flush start ${sessionId}\n`);
  await service.flush({
    sessionKeys: [sessionId],
    reason: "manual",
  });
  process.stdout.write(`[long-memory] flush done ${sessionId}\n`);
}

const STRUCTURED_MEMORY_FACTS_SCHEMA: CanonicalOutputSchema = {
  name: "structured_memory_facts",
  strict: true,
  schema: {
    type: "object",
    additionalProperties: false,
    required: ["memory_facts"],
    properties: {
      memory_facts: {
        type: "array",
        items: {
          type: "object",
          additionalProperties: false,
          required: [
            "kind",
            "condition",
            "value",
            "evidence",
            "source_turn_id",
            "source_role",
            "confidence",
          ],
          properties: {
            kind: { type: "string", enum: ["fact", "preference", "constraint", "goal"] },
            condition: {
              type: "object",
              additionalProperties: false,
              required: ["subject", "attribute", "scope", "context"],
              properties: {
                subject: { type: "string" },
                attribute: { type: "string" },
                scope: { type: "string", enum: ["long_term", "session", "task_local"] },
                context: { type: "string" },
              },
            },
            value: { type: "string" },
            evidence: { type: "string" },
            source_turn_id: { type: "string" },
            source_role: { type: "string" },
            confidence: { type: "number" },
          },
        },
      },
    },
  },
};

async function buildStructuredMemoryForCase(input: {
  registry: ReturnType<typeof createLocalGateway>["registry"];
  projectRoot: string;
  sessionId: string;
  pilotHome: string;
  benchmarkCase: UnifiedCase;
  batchSize: number;
  extractorModel?: string;
  maxOutputTokens: number;
}): Promise<StructuredMemoryBuildTrace> {
  const runtime = input.registry.resolve(input.projectRoot);
  const modelRef = resolveStructuredMemoryExtractorModel(runtime, input.extractorModel);
  const modelLabel = `${modelRef.provider}/${modelRef.model}`;
  const allFacts: StructuredMemoryFact[] = [];
  const turnExtractions: StructuredMemoryBuildTrace["turnExtractions"] = [];

  process.stdout.write(`[long-memory] structured facts ${input.benchmarkCase.case_id}\n`);
  const turnRecords = input.benchmarkCase.sessions.flatMap((session) =>
    session.turns
      .filter((turn) => turn.content.trim())
      .map((turn) => ({ session, turn })),
  );
  const batchSize = Math.max(1, Math.floor(input.batchSize));
  for (let start = 0; start < turnRecords.length; start += batchSize) {
    const batch = turnRecords.slice(start, start + batchSize);
    const label = batch.length === 1
      ? (batch[0]!.turn.source_id ?? `${start}`)
      : `${batch[0]!.turn.source_id ?? start}..${batch[batch.length - 1]!.turn.source_id ?? start + batch.length - 1}`;
    process.stdout.write(`[long-memory] structured extract ${input.benchmarkCase.case_id} ${start + 1}-${start + batch.length}/${turnRecords.length} ${label}\n`);
    try {
      const rawFacts = await extractStructuredMemoryFactsFromTurnBatch({
        runtime,
        modelRef,
        benchmarkCase: input.benchmarkCase,
        records: batch,
        maxOutputTokens: input.maxOutputTokens,
      });
      const normalized = normalizeStructuredMemoryFacts(rawFacts, {
        sourceTurnId: label,
        sourceRole: "user",
        createdAt: timestampToIso(batch[0]?.turn.timestamp ?? batch[0]?.session.timestamp),
      });
      allFacts.push(...normalized);
      turnExtractions.push({
        sessionId: batch[0]?.session.session_id ?? "unknown",
        sourceId: label,
        role: "batch",
        rawFactCount: rawFacts.length,
        normalizedFactCount: normalized.length,
      });
    } catch (error) {
      turnExtractions.push({
        sessionId: batch[0]?.session.session_id ?? "unknown",
        sourceId: label,
        role: "batch",
        rawFactCount: 0,
        normalizedFactCount: 0,
        error: error instanceof Error ? error.message : String(error),
      });
    }
  }

  const snapshot = await writeStructuredMemorySnapshot({
    pilotHome: input.pilotHome,
    projectRoot: input.projectRoot,
    sessionId: input.sessionId,
    facts: allFacts,
  });
  const coverage = structuredCoverage(snapshot, input.benchmarkCase);
  return {
    enabled: true,
    model: modelLabel,
    rawFactCount: turnExtractions.reduce((sum, item) => sum + item.rawFactCount, 0),
    normalizedFactCount: snapshot.facts.length,
    stateCount: snapshot.states.length,
    goldInFacts: coverage.goldInFacts,
    goldInStates: coverage.goldInStates,
    turnExtractions,
    snapshotPath: structuredMemorySnapshotPath({
      pilotHome: input.pilotHome,
      projectRoot: input.projectRoot,
      sessionId: input.sessionId,
    }),
  };
}

async function extractStructuredMemoryFactsFromTurnBatch(input: {
  runtime: ReturnType<ReturnType<typeof createLocalGateway>["registry"]["resolve"]>;
  modelRef: { provider: string; model: string };
  benchmarkCase: UnifiedCase;
  records: Array<{ session: UnifiedSession; turn: UnifiedTurn }>;
  maxOutputTokens: number;
}): Promise<unknown[]> {
  const prompt = renderStructuredExtractionBatchPrompt(input.benchmarkCase, input.records);
  const response = await callStructuredMemoryExtractor(input.runtime, input.modelRef, prompt, false, input.maxOutputTokens);
  const parsed = parseStructuredMemoryExtractorResponse(response);
  if (parsed.ok) return parsed.facts;

  const retry = await callStructuredMemoryExtractor(
    input.runtime,
    input.modelRef,
    [
      prompt,
      "",
      "Retry instruction:",
      "The previous response was not valid JSON or was empty.",
      "Return exactly one JSON object with key memory_facts. Do not use markdown.",
    ].join("\n"),
    false,
    input.maxOutputTokens,
  );
  const retryParsed = parseStructuredMemoryExtractorResponse(retry);
  if (retryParsed.ok) return retryParsed.facts;
  throw new Error(`structured memory extraction failed: ${parsed.error}; retry: ${retryParsed.error}`);
}

async function callStructuredMemoryExtractor(
  runtime: ReturnType<ReturnType<typeof createLocalGateway>["registry"]["resolve"]>,
  modelRef: { provider: string; model: string },
  prompt: string,
  useSchema: boolean,
  maxOutputTokens: number,
): Promise<Awaited<ReturnType<ReturnType<ReturnType<typeof createLocalGateway>["registry"]["resolve"]>["model"]["complete"]>>> {
  return runtime.model.complete({
    provider: modelRef.provider,
    model: modelRef.model,
    systemPrompt: [
      "You extract structured long-term memory facts for an agent memory system.",
      "Read exactly one historical message. Extract atomic memory facts only when the message states user-owned information, personal context, relationships, preferences, constraints, goals, or stable task/project facts.",
      "Represent each memory as p|c: value p under condition c.",
      "The condition must identify the subject and attribute. Use concise English labels, for example subject=boss attribute=education, subject=aunt attribute=contact_number, subject=user attribute=answer_style.",
      "One attribute per fact. If a message contains name, location, job, email, and phone, output separate facts.",
      "When multiple messages are provided, keep facts separate and copy the correct source_turn_id for each fact.",
      "Do not infer facts not directly supported by the message. Use the exact source phrase as evidence.",
      "Ignore benchmark labels, paths, runtime metadata, and generic knowledge.",
      "Return valid JSON only.",
    ].join("\n"),
    messages: [
      {
        role: "user",
        content: [{
          type: "text",
          text: prompt,
        }],
      },
    ],
    maxOutputTokens,
    temperature: 0,
    thinking: { enabled: false },
    stream: false,
    ...(useSchema ? { outputSchema: STRUCTURED_MEMORY_FACTS_SCHEMA } : {}),
  });
}

function parseStructuredMemoryExtractorResponse(
  response: Awaited<ReturnType<ReturnType<ReturnType<typeof createLocalGateway>["registry"]["resolve"]>["model"]["complete"]>>,
): { ok: true; facts: unknown[] } | { ok: false; error: string } {
  const structured = extractStructuredOutput(response, {
    validate: validateStructuredMemoryFactsPayload,
  });
  if (structured.ok) {
    const payload = structured.value as { memory_facts: unknown[] };
    return { ok: true, facts: payload.memory_facts };
  }

  const text = response.content
    .filter((block) => block.type === "text")
    .map((block) => block.type === "text" ? block.text : "")
    .join("\n");
  try {
    const fallback = parseJsonObject(text);
    if (!validateStructuredMemoryFactsPayload(fallback)) {
      return { ok: false, error: `schema_mismatch after fallback; structured_reason=${structured.reason}; text_chars=${text.length}` };
    }
    return { ok: true, facts: (fallback as { memory_facts: unknown[] }).memory_facts };
  } catch (error) {
    return {
      ok: false,
      error: `${error instanceof Error ? error.message : String(error)}; structured_reason=${structured.reason}; text_chars=${text.length}`,
    };
  }
}

function renderStructuredExtractionBatchPrompt(
  benchmarkCase: UnifiedCase,
  records: Array<{ session: UnifiedSession; turn: UnifiedTurn }>,
): string {
  return [
    "Extract structured memory facts from these historical messages.",
    "",
    `Benchmark: ${benchmarkCase.benchmark}`,
    `Case: ${benchmarkCase.case_id}`,
    "",
    "Messages:",
    ...records.map(({ session, turn }, index) => [
      `--- message ${index + 1} ---`,
      `session_id: ${session.session_id}`,
      `source_turn_id: ${turn.source_id ?? `${session.session_id}:${index}`}`,
      `role: ${turn.speaker ?? turn.role}`,
      `timestamp: ${turn.timestamp ?? session.timestamp ?? "unknown"}`,
      `content: ${turn.content}`,
    ].join("\n")),
    "",
    "Output shape:",
    '{"memory_facts":[{"kind":"fact","condition":{"subject":"boss","attribute":"education","scope":"long_term","context":""},"value":"Bachelor","evidence":"exact phrase from message","source_turn_id":"0:0","source_role":"user","confidence":0.9}]}',
  ].join("\n");
}

function resolveStructuredMemoryExtractorModel(
  runtime: ReturnType<ReturnType<typeof createLocalGateway>["registry"]["resolve"]>,
  override?: string,
): { provider: string; model: string } {
  if (override) {
    const [provider, ...rest] = override.split("/");
    const model = rest.join("/");
    if (provider && model) return { provider, model };
  }
  const memoryModel = runtime.snapshot.config.memory?.model;
  if (memoryModel) {
    const [provider, ...rest] = memoryModel.split("/");
    const model = rest.join("/");
    if (provider && model) return { provider, model };
  }
  return {
    provider: runtime.snapshot.config.agent.model.provider,
    model: runtime.snapshot.config.agent.model.model,
  };
}

function structuredCoverage(
  snapshot: StructuredMemorySnapshot | undefined,
  benchmarkCase: UnifiedCase,
  retrievedStates?: StructuredMemoryState[],
): {
  goldInFacts: boolean;
  goldInStates: boolean;
  goldInState: boolean;
  goldInRetrieved: boolean;
} {
  const answer = benchmarkCase.answer;
  const goldInFacts = snapshot?.facts.some((fact) => memoryValueMatchesAnswer(fact.value, answer)
    || memoryValueMatchesAnswer(fact.canonicalValue, answer)) ?? false;
  const goldInStates = snapshot?.states.some((state) => structuredStateMatchesAnswer(state, answer)) ?? false;
  const goldInRetrieved = retrievedStates?.some((state) => structuredStateMatchesAnswer(state, answer)) ?? false;
  return {
    goldInFacts,
    goldInStates,
    goldInState: goldInStates,
    goldInRetrieved,
  };
}

function structuredStateMatchesAnswer(state: StructuredMemoryState, answer: string): boolean {
  if (memoryValueMatchesAnswer(state.value, answer) || memoryValueMatchesAnswer(state.canonicalValue, answer)) {
    return true;
  }
  return state.history.some((item) => memoryValueMatchesAnswer(item.value, answer)
    || memoryValueMatchesAnswer(item.canonicalValue, answer)
    || memoryValueMatchesAnswer(item.evidence, answer));
}

function memoryValueMatchesAnswer(value: string, answer: string): boolean {
  const left = normalizeText(value);
  const right = normalizeText(answer);
  if (!left || !right) return false;
  if (left === right || left.includes(right) || right.includes(left)) return true;
  const leftDigits = left.replace(/\D/gu, "");
  const rightDigits = right.replace(/\D/gu, "");
  return leftDigits.length >= 5 && leftDigits === rightDigits;
}

function timestampToIso(value: string | undefined): string | undefined {
  if (!value) return undefined;
  const match = value.match(/'([^']+)'/u);
  const candidate = match?.[1] ?? value;
  const parsed = Date.parse(candidate);
  return Number.isFinite(parsed) ? new Date(parsed).toISOString() : undefined;
}

function parseJsonObject(text: string): Record<string, unknown> {
  const trimmed = text.trim();
  if (!trimmed) throw new Error("empty JSON response");
  try {
    const parsed = JSON.parse(trimmed);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) return parsed as Record<string, unknown>;
  } catch {
    // Fall through to first-object extraction.
  }
  try {
    const repaired = JSON.parse(jsonrepair(trimmed));
    if (repaired && typeof repaired === "object" && !Array.isArray(repaired)) {
      return repaired as Record<string, unknown>;
    }
  } catch {
    // Fall through to first-object extraction.
  }
  const start = trimmed.indexOf("{");
  const end = trimmed.lastIndexOf("}");
  if (start < 0 || end <= start) throw new Error("no JSON object found");
  const candidate = trimmed.slice(start, end + 1);
  let parsed: unknown;
  try {
    parsed = JSON.parse(candidate);
  } catch {
    parsed = JSON.parse(jsonrepair(candidate));
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("JSON root is not an object");
  return parsed as Record<string, unknown>;
}

async function askFinalQuestion(input: {
  gateway: ReturnType<typeof createLocalGateway>["gateway"];
  registry: ReturnType<typeof createLocalGateway>["registry"];
  projectRoot: string;
  sessionId: string;
  benchmarkCase: UnifiedCase;
  pilotHome: string;
  structuredAggregateMode: StructuredAggregateMode;
}): Promise<{
  prompt: string;
  basePrompt: string;
  memoryContext: BenchmarkMemoryContextTrace;
  assistantText: string;
  events: GatewayEvent[];
}> {
  const basePrompt = renderFinalQuestion(input.benchmarkCase);
  const memoryContext = await buildBenchmarkMemoryContext({
    registry: input.registry,
    projectRoot: input.projectRoot,
    sessionId: input.sessionId,
    pilotHome: input.pilotHome,
    query: basePrompt,
    benchmarkCase: input.benchmarkCase,
    structuredAggregateMode: input.structuredAggregateMode,
  });
  const prompt = renderFinalQuestionWithMemory(basePrompt, memoryContext.context ?? "");
  const assistantChunks: string[] = [];
  const events: GatewayEvent[] = [];
  for await (const event of input.gateway.submitTurn({
    sessionKey: input.sessionId,
    channelKey: "benchmark",
    projectKey: input.projectRoot,
    message: prompt,
    maxTurns: 1,
  })) {
    events.push(event);
    if (event.type === "assistant_text_delta") {
      assistantChunks.push(event.text);
    }
  }
  return {
    prompt,
    basePrompt,
    memoryContext,
    assistantText: assistantChunks.join("").trim(),
    events,
  };
}

type BenchmarkMemoryContextTrace = {
  injected: boolean;
  sources: string[];
  chars: number;
  preview: string;
  structured?: {
    factCount: number;
    stateCount: number;
    entityProfileCount: number;
    retrievedCount: number;
    goldInFacts: boolean;
    goldInStates: boolean;
    goldInState: boolean;
    goldInRetrieved: boolean;
    querySubject?: string;
    queryAttribute?: string;
    queryPlan?: {
      operation: string;
      shouldExecute: boolean;
      confidence: number;
      aggregateMode?: StructuredAggregateMode;
      reasons: string[];
      targetAttribute?: string;
      entities?: string[];
    };
    executor?: {
      operation: string;
      answer: string;
      confidence: number;
      matchedChoice?: {
        key: string;
        value: string;
      };
    };
  };
  selectedMemories?: Array<{
    id: string;
    title: string;
    score: number;
    reasons: string[];
    source: string;
  }>;
  context?: string;
};

async function buildBenchmarkMemoryContext(input: {
  registry: ReturnType<typeof createLocalGateway>["registry"];
  projectRoot: string;
  sessionId: string;
  pilotHome: string;
  query: string;
  benchmarkCase: UnifiedCase;
  structuredAggregateMode: StructuredAggregateMode;
}): Promise<BenchmarkMemoryContextTrace> {
  const blocks: Array<{ source: string; text: string }> = [];
  const selectedMemories: BenchmarkMemoryContextTrace["selectedMemories"] = [];
  const structuredSnapshot = await readStructuredMemorySnapshot({
    pilotHome: input.pilotHome,
    projectRoot: input.projectRoot,
    sessionId: input.sessionId,
  });
  const structuredPlan = inferStructuredMemoryQueryPlan({
    question: input.benchmarkCase.question,
    choices: input.benchmarkCase.choices,
  });
  const structuredQuery = structuredPlan.query;
  const structuredProfiles = structuredSnapshot
    ? buildStructuredEntityProfiles(structuredSnapshot.states)
    : [];
  const structuredResults = structuredSnapshot
    ? structuredPlan.shouldExecute
      ? retrieveStructuredMemoryStatesForQueryPlan(structuredSnapshot.states, structuredPlan, structuredPlan.operation === "aggregate" ? 40 : 12)
      : retrieveStructuredMemoryStates(structuredSnapshot.states, structuredQuery, 6)
    : [];
  const useModelAggregate = input.structuredAggregateMode === "model" && structuredPlan.operation === "aggregate";
  const useHybridAggregate = input.structuredAggregateMode === "hybrid" && structuredPlan.operation === "aggregate";
  const useRawHistoryAggregate = input.structuredAggregateMode === "raw_history" && structuredPlan.operation === "aggregate";
  if (useRawHistoryAggregate) {
    blocks.push({
      source: "raw_history_for_model_aggregation",
      text: renderRawHistoryForModelAggregation(input.benchmarkCase, structuredPlan),
    });
  }
  const structuredExecution = structuredSnapshot && !useModelAggregate && !useHybridAggregate && !useRawHistoryAggregate
    ? executeStructuredMemoryQueryPlan({
      states: structuredSnapshot.states,
      plan: structuredPlan,
      choices: input.benchmarkCase.choices,
    })
    : undefined;
  const executionContext = renderStructuredExecutionContext(structuredExecution);
  if (executionContext) {
    blocks.push({ source: "structured_memory_executor", text: executionContext });
  }
  if (useModelAggregate && structuredProfiles.length > 0) {
    blocks.push({
      source: "structured_entity_profiles_for_model_aggregation",
      text: renderEntityProfilesForModelAggregation(structuredProfiles, structuredPlan.operation),
    });
  }
  if (useHybridAggregate && structuredProfiles.length > 0) {
    blocks.push({
      source: "structured_hybrid_aggregate_table",
      text: renderHybridAggregateTableForModel(structuredProfiles, structuredPlan),
    });
  }
  const structuredContext = structuredPlan.shouldExecute
    ? renderStructuredQueryPlanContext(structuredPlan, structuredResults)
    : renderStructuredMemoryContext(structuredResults);
  if (structuredContext && !useHybridAggregate && !useRawHistoryAggregate) {
    blocks.push({ source: "structured_memory_states", text: structuredContext });
    selectedMemories.push(...structuredResults.map((result) => ({
      id: result.state.stateKey,
      title: `${result.state.condition.subject}.${result.state.condition.attribute}`,
      score: result.score,
      reasons: result.reasons,
      source: "structured_memory_state",
    })));
  }
  const runtime = input.registry.resolve(input.projectRoot);
  const service = runtime.memoryService as {
    retrieveContext?: (
      query: string,
      options?: {
        recentMessages?: CanonicalMessage[];
        workspaceHint?: string;
        retrievalMode?: "auto" | "explicit";
      },
    ) => Promise<{ systemContext?: string; context?: string }>;
    list?: (options?: {
      kinds?: Array<"user" | "feedback" | "project" | "general_project_meta">;
      limit?: number;
      includeDeprecated?: boolean;
    }) => Array<Record<string, unknown>>;
    get?: (ids: string[], maxLines?: number) => Array<Record<string, unknown>>;
  } | undefined;

  if (service?.retrieveContext && !useRawHistoryAggregate) {
    try {
      const result = await service.retrieveContext(input.query, {
        recentMessages: [textMessage("user", input.query)],
        workspaceHint: input.projectRoot,
        retrievalMode: "explicit",
      });
      const text = (result.systemContext ?? result.context ?? "").trim();
      if (text) blocks.push({ source: "memory_service.retrieveContext", text });
    } catch {
      // Explicit recall is best-effort; local question-aware recall below is
      // the deterministic fallback used by the benchmark runner.
    }
  }

  if (!useRawHistoryAggregate) {
    const preciseRecall = await retrieveQuestionAwarePersistedMemories({
      service,
      pilotHome: input.pilotHome,
      benchmarkCase: input.benchmarkCase,
      maxItems: 6,
    });
    if (preciseRecall.context) {
      blocks.push({ source: "question_aware_memory_retriever", text: preciseRecall.context });
      selectedMemories.push(...preciseRecall.selected.map((item) => ({
        id: item.id,
        title: item.title,
        score: item.score,
        reasons: item.reasons,
        source: item.source,
      })));
    }
  }

  if (!useRawHistoryAggregate) {
    const conditionalContext = await readConditionalMemoryStates(input.pilotHome, input.benchmarkCase);
    if (conditionalContext) {
      blocks.push({ source: "conditional_memory_states", text: conditionalContext });
    }
  }

  const uniqueBlocks = dedupeMemoryBlocks(blocks);
  const context = truncateMemoryContext(
    uniqueBlocks.map((block) => `## ${block.source}\n${block.text}`).join("\n\n"),
    16_000,
  );
  return {
    injected: context.length > 0,
    sources: uniqueBlocks.map((block) => block.source),
    chars: context.length,
    preview: context.slice(0, 1_000),
    structured: {
      stateCount: structuredSnapshot?.states.length ?? 0,
      factCount: structuredSnapshot?.facts.length ?? 0,
      entityProfileCount: structuredProfiles.length,
      retrievedCount: structuredResults.length,
      ...structuredCoverage(structuredSnapshot, input.benchmarkCase, structuredResults.map((result) => result.state)),
      ...(structuredQuery.subject ? { querySubject: structuredQuery.subject } : {}),
      ...(structuredQuery.attribute ? { queryAttribute: structuredQuery.attribute } : {}),
      queryPlan: {
        operation: structuredPlan.operation,
        shouldExecute: structuredPlan.shouldExecute,
        confidence: structuredPlan.confidence,
        aggregateMode: input.structuredAggregateMode,
        reasons: structuredPlan.reasons,
        ...(structuredPlan.targetAttribute ? { targetAttribute: structuredPlan.targetAttribute } : {}),
        ...(structuredPlan.entities ? { entities: structuredPlan.entities } : {}),
      },
      ...(structuredExecution ? {
        executor: {
          operation: structuredExecution.operation,
          answer: structuredExecution.answer,
          confidence: structuredExecution.confidence,
          ...(structuredExecution.matchedChoice ? { matchedChoice: structuredExecution.matchedChoice } : {}),
        },
      } : {}),
    },
    ...(selectedMemories.length > 0 ? { selectedMemories } : {}),
    ...(context ? { context } : {}),
  };
}

type StructuredEntityProfileForPrompt = ReturnType<typeof buildStructuredEntityProfiles>[number];

function renderEntityProfilesForModelAggregation(
  profiles: StructuredEntityProfileForPrompt[],
  operation: string,
): string {
  const rows = profiles
    .filter((profile) => profile.subject !== "user")
    .sort((a, b) => a.displayName.localeCompare(b.displayName) || a.subject.localeCompare(b.subject))
    .map((profile, index) => `${index + 1}. ${renderEntityProfileForPrompt(profile)}`);
  const selfRows = profiles
    .filter((profile) => profile.subject === "user")
    .map((profile) => renderEntityProfileForPrompt(profile));
  return [
    "Structured entity memory table for model-side aggregation.",
    `operation=${operation}`,
    "Use this table as the source of truth. Count each entity at most once.",
    "Use relation_tags for family/workplace filters. Use attribute values exactly as written.",
    "If the question asks for a count, compute the count from the rows and then select the matching option.",
    ...(selfRows.length > 0 ? ["Self row:", ...selfRows] : []),
    "Entity rows:",
    ...rows,
  ].join("\n");
}

function renderHybridAggregateTableForModel(
  profiles: StructuredEntityProfileForPrompt[],
  plan: ReturnType<typeof inferStructuredMemoryQueryPlan>,
): string {
  const attributes = aggregatePromptAttributes(plan);
  const rows = profiles
    .filter((profile) => profile.subject !== "user")
    .sort((a, b) => a.displayName.localeCompare(b.displayName) || a.subject.localeCompare(b.subject))
    .map((profile, index) => `${index + 1}. ${renderHybridEntityRow(profile, attributes)}`);
  const selfRows = profiles
    .filter((profile) => profile.subject === "user")
    .map((profile) => renderHybridEntityRow(profile, attributes));
  return [
    "Hybrid structured memory table for aggregation.",
    "The program has organized memory into entity rows, but it has not computed the final answer.",
    renderHybridPlanLine(plan),
    "Counting rules:",
    "- Count each entity row at most once.",
    "- Apply every filter in the question to the values in the same entity row.",
    "- For family/workplace filters, use relation_tags.",
    "- For region filters such as California, match city/state values that belong to that region when obvious.",
    "- If a needed value is missing from a row, do not count that row unless another listed value clearly satisfies the question.",
    ...(selfRows.length > 0 ? ["Self row:", ...selfRows] : []),
    "Entity rows:",
    ...rows,
  ].join("\n");
}

function renderRawHistoryForModelAggregation(
  benchmarkCase: UnifiedCase,
  plan: ReturnType<typeof inferStructuredMemoryQueryPlan>,
): string {
  const turns = benchmarkCase.sessions.flatMap((session) =>
    session.turns.map((turn, index) => ({
      sessionId: session.session_id,
      index,
      turn,
    })),
  );
  return [
    "Raw historical turns for model-side aggregation.",
    "Use these original history turns as the source of truth.",
    "Do not use structured memory, inferred profiles, or external knowledge.",
    "For count questions, count directly from the raw turns and then select the matching option.",
    "If multiple turns mention the same named person, count that person once.",
    renderHybridPlanLine(plan),
    "Raw turns:",
    ...turns.map(({ sessionId, index, turn }) => {
      const source = turn.source_id ?? `${sessionId}:${index}`;
      const timestamp = turn.timestamp ? ` time=${turn.timestamp}` : "";
      const role = turn.speaker ?? turn.role;
      return `[${source}]${timestamp} ${role}: ${turn.content}`;
    }),
  ].join("\n");
}

function renderHybridPlanLine(plan: ReturnType<typeof inferStructuredMemoryQueryPlan>): string {
  const aggregate = plan.aggregate;
  const filters = aggregate?.filters ?? [];
  return [
    `operation=${plan.operation}`,
    `target_attribute=${aggregate?.attribute ?? plan.targetAttribute ?? "unknown"}`,
    `filters=${filters.length > 0 ? filters.map(renderPromptAggregateFilter).join("; ") : "none"}`,
  ].join("; ");
}

function renderPromptAggregateFilter(filter: { attribute: string; operator: string; value: string }): string {
  return `${filter.attribute} ${filter.operator} ${filter.value}`;
}

function aggregatePromptAttributes(plan: ReturnType<typeof inferStructuredMemoryQueryPlan>): string[] {
  const attributes = new Set<string>();
  const aggregate = plan.aggregate;
  if (aggregate?.attribute) attributes.add(aggregate.attribute);
  if (plan.targetAttribute) attributes.add(plan.targetAttribute);
  for (const filter of aggregate?.filters ?? []) {
    if (!filter.attribute.startsWith("__")) attributes.add(filter.attribute);
    if (filter.operator === "same_month_as_user") attributes.add("birthday");
  }
  if (attributes.size === 0) {
    for (const attribute of ["age", "height", "birthday", "hometown", "work_location", "education"]) {
      attributes.add(attribute);
    }
  }
  if (attributes.has("hometown") || attributes.has("work_location")) attributes.add("location");
  return [
    "age",
    "height",
    "birthday",
    "hometown",
    "work_location",
    "location",
    "education",
    "occupation",
    "employer",
  ].filter((attribute) => attributes.has(attribute));
}

function renderHybridEntityRow(profile: StructuredEntityProfileForPrompt, attributes: string[]): string {
  const values = attributes
    .map((attribute) => `${attribute}=${renderProfileFieldValues(profile, attribute) || "-"}`)
    .join("; ");
  return [
    `entity=${profile.displayName}`,
    `id=${profile.subject}`,
    `relation_tags=${profile.relationTags.join("|") || "known_person"}`,
    values,
  ].join("; ");
}

function renderEntityProfileForPrompt(profile: StructuredEntityProfileForPrompt): string {
  return [
    `entity=${profile.displayName}`,
    `id=${profile.subject}`,
    `relation_tags=${profile.relationTags.join("|") || "known_person"}`,
    `aliases=${profile.aliases.slice(0, 4).join("|")}`,
    `attributes=${renderEntityProfileAttributes(profile)}`,
  ].join("; ");
}

function renderEntityProfileAttributes(profile: StructuredEntityProfileForPrompt): string {
  const preferredOrder = [
    "name",
    "age",
    "height",
    "birthday",
    "hometown",
    "work_location",
    "location",
    "education",
    "occupation",
    "employer",
    "contact_number",
    "email",
  ];
  const orderedAttributes = [
    ...preferredOrder.filter((attribute) => profile.fields[attribute]?.length),
    ...Object.keys(profile.fields).filter((attribute) => !preferredOrder.includes(attribute)).sort(),
  ];
  const parts = orderedAttributes.map((attribute) => {
    return `${attribute}=${renderProfileFieldValues(profile, attribute)}`;
  });
  return parts.join(", ");
}

function renderProfileFieldValues(profile: StructuredEntityProfileForPrompt, attribute: string): string {
  return uniquePromptStrings((profile.fields[attribute] ?? []).map((field) => field.value)).slice(0, 4).join("|");
}

function uniquePromptStrings(values: string[]): string[] {
  return values.filter((value, index, all) => Boolean(value) && all.indexOf(value) === index);
}

function renderFinalQuestionWithMemory(basePrompt: string, memoryContext: string): string {
  if (!memoryContext.trim()) return basePrompt;
  return [
    "Retrieved long-term memory for this benchmark case.",
    "If the memory context contains MATCHED_OPTION, return that option letter directly.",
    "If the memory context contains DERIVED_ANSWER, use it as the computed answer before using raw memory candidates.",
    "Use MATCH_CHAIN lines first: the value after 'then' is the answer memory.",
    "If UNVERIFIED_TARGET_CANDIDATES appears, use them only as fallback: return a matching option only when one candidate value clearly matches one option; otherwise answer unknown.",
    "If a retrieved memory value clearly matches one option, return that option letter.",
    "<memory-context>",
    memoryContext.trim(),
    "</memory-context>",
    "",
    "Answer the benchmark question using only the memory context above.",
    "Do not call tools, browse, open files, or inspect the environment. The memory context is the only allowed evidence.",
    "",
    basePrompt,
  ].join("\n");
}

type PersistedMemoryCandidate = {
  id: string;
  title: string;
  description: string;
  content: string;
  source: string;
};

type ScoredMemoryCandidate = PersistedMemoryCandidate & {
  score: number;
  reasons: string[];
};

async function retrieveQuestionAwarePersistedMemories(input: {
  service: {
    list?: (options?: {
      kinds?: Array<"user" | "feedback" | "project" | "general_project_meta">;
      limit?: number;
      includeDeprecated?: boolean;
    }) => Array<Record<string, unknown>>;
    get?: (ids: string[], maxLines?: number) => Array<Record<string, unknown>>;
  } | undefined;
  pilotHome: string;
  benchmarkCase: UnifiedCase;
  maxItems: number;
}): Promise<{ context: string; selected: ScoredMemoryCandidate[] }> {
  const candidates = await readPersistedMemoryCandidates(input.service, input.pilotHome);
  const profile = buildQuestionRetrievalProfile(input.benchmarkCase);
  const selected = candidates
    .map((candidate) => scorePersistedMemoryCandidate(candidate, profile))
    .filter((candidate) => candidate.score > 0)
    .sort((a, b) => b.score - a.score || a.title.localeCompare(b.title))
    .slice(0, input.maxItems);

  if (selected.length === 0) return { context: "", selected: [] };
  return {
    selected,
    context: [
      "Question-aware retrieved memories:",
      ...selected.map((item, index) => renderScoredMemoryCandidate(item, index + 1)),
    ].join("\n"),
  };
}

async function readPersistedMemoryCandidates(
  service: {
    list?: (options?: {
      kinds?: Array<"user" | "feedback" | "project" | "general_project_meta">;
      limit?: number;
      includeDeprecated?: boolean;
    }) => Array<Record<string, unknown>>;
    get?: (ids: string[], maxLines?: number) => Array<Record<string, unknown>>;
  } | undefined,
  pilotHome: string,
): Promise<PersistedMemoryCandidate[]> {
  const fromService = readPersistedMemoryCandidatesFromService(service);
  if (fromService.length > 0) return fromService;
  return await readPersistedMemoryCandidatesFromIndex(pilotHome);
}

function readPersistedMemoryCandidatesFromService(service: {
  list?: (options?: {
    kinds?: Array<"user" | "feedback" | "project" | "general_project_meta">;
    limit?: number;
    includeDeprecated?: boolean;
  }) => Array<Record<string, unknown>>;
  get?: (ids: string[], maxLines?: number) => Array<Record<string, unknown>>;
} | undefined): PersistedMemoryCandidate[] {
  if (!service?.list || !service.get) return [];
  try {
    const entries = service.list({
      kinds: ["user", "project", "feedback"],
      limit: 300,
      includeDeprecated: false,
    });
    const ids = entries
      .map((entry) => typeof entry.relativePath === "string" ? entry.relativePath : "")
      .filter(Boolean);
    const records = service.get(ids, 80);
    return records.map((record) => ({
      id: stringField(record, "relativePath") || stringField(record, "file") || stringField(record, "name"),
      title: stringField(record, "name") || stringField(record, "relativePath") || "Memory",
      description: stringField(record, "description"),
      content: stringField(record, "content") || stringField(record, "preview") || stringField(record, "description"),
      source: "memory_service_records",
    })).filter((candidate) => candidate.id && candidate.content);
  } catch {
    return [];
  }
}

async function readPersistedMemoryCandidatesFromIndex(pilotHome: string): Promise<PersistedMemoryCandidate[]> {
  const memoryRoot = path.join(pilotHome, "memory", "workspaces");
  const files = await findFiles(memoryRoot, (filePath) => filePath.endsWith(path.join("memory", "MEMORY.md")), 5);
  const candidates: PersistedMemoryCandidate[] = [];
  for (const filePath of files.sort()) {
    try {
      const text = (await readFile(filePath, "utf8")).trim();
      candidates.push(...parseMemoryIndexCandidates(text, filePath));
    } catch {
      // Ignore stale or unreadable memory files.
    }
  }
  return candidates;
}

function parseMemoryIndexCandidates(text: string, filePath: string): PersistedMemoryCandidate[] {
  const candidates: PersistedMemoryCandidate[] = [];
  const lines = text.split(/\n/u);
  for (const line of lines) {
    const match = line.match(/^\s*-\s+\[([^\]]+)\]\(([^)]+)\)\s+—\s+(.+)$/u);
    if (!match) continue;
    const title = match[1]?.trim() ?? "";
    const link = match[2]?.trim() ?? "";
    const description = match[3]?.trim() ?? "";
    if (!title || !description) continue;
    candidates.push({
      id: link || `${filePath}:${candidates.length}`,
      title,
      description,
      content: description,
      source: "memory_index_bullets",
    });
  }
  return candidates;
}

type QuestionRetrievalProfile = {
  question: string;
  choices: string[];
  entityGroups: Array<{ label: string; terms: string[] }>;
  propertyGroups: Array<{ label: string; terms: string[] }>;
  queryTokens: Set<string>;
  choiceTokens: Set<string>;
};

function buildQuestionRetrievalProfile(benchmarkCase: UnifiedCase): QuestionRetrievalProfile {
  const question = benchmarkCase.question;
  const choices = Object.values(benchmarkCase.choices ?? {});
  return {
    question,
    choices,
    entityGroups: ENTITY_GROUPS.filter((group) => group.terms.some((term) => includesTerm(question, term))),
    propertyGroups: PROPERTY_GROUPS.filter((group) => group.queryTerms.some((term) => includesTerm(question, term)))
      .map((group) => ({ label: group.label, terms: group.memoryTerms })),
    queryTokens: tokenSet(question),
    choiceTokens: tokenSet(choices.join(" ")),
  };
}

function scorePersistedMemoryCandidate(
  candidate: PersistedMemoryCandidate,
  profile: QuestionRetrievalProfile,
): ScoredMemoryCandidate {
  const weightedText = [
    candidate.title,
    candidate.title,
    candidate.description,
    candidate.description,
    candidate.content,
  ].join(" ");
  const normalized = normalizeText(weightedText);
  const candidateTokens = tokenSet(weightedText);
  const reasons: string[] = [];
  let score = 0;

  const matchedEntityGroups = profile.entityGroups.filter((group) => group.terms.some((term) => includesTerm(normalized, term)));
  if (matchedEntityGroups.length > 0) {
    score += 5 * matchedEntityGroups.length;
    reasons.push(...matchedEntityGroups.map((group) => `entity:${group.label}`));
  } else if (profile.entityGroups.length > 0) {
    score -= 4;
    reasons.push("missing_entity");
  }

  const matchedPropertyGroups = profile.propertyGroups.filter((group) => group.terms.some((term) => includesTerm(normalized, term)));
  if (matchedPropertyGroups.length > 0) {
    score += 4 * matchedPropertyGroups.length;
    reasons.push(...matchedPropertyGroups.map((group) => `property:${group.label}`));
  } else if (profile.propertyGroups.length > 0) {
    score -= 3;
    reasons.push("missing_property");
  }

  const queryOverlap = overlapCount(profile.queryTokens, candidateTokens);
  if (queryOverlap > 0) {
    score += Math.min(4, queryOverlap * 0.8);
    reasons.push(`query_overlap:${queryOverlap}`);
  }

  const choiceOverlap = overlapCount(profile.choiceTokens, candidateTokens);
  if (choiceOverlap > 0) {
    score += Math.min(3, choiceOverlap * 0.6);
    reasons.push(`choice_overlap:${choiceOverlap}`);
  }

  for (const choice of profile.choices) {
    const normalizedChoice = normalizeText(choice);
    if (normalizedChoice.length >= 3 && includesTerm(normalized, normalizedChoice)) {
      score += 1.5;
      reasons.push("choice_phrase");
      break;
    }
  }

  if (profile.entityGroups.length > 0 && matchedEntityGroups.length === 0) score *= 0.35;
  if (profile.propertyGroups.length > 0 && matchedPropertyGroups.length === 0) score *= 0.55;

  return {
    ...candidate,
    score: Number(Math.max(0, score).toFixed(4)),
    reasons: reasons.filter((reason, index, all) => all.indexOf(reason) === index),
  };
}

function renderScoredMemoryCandidate(candidate: ScoredMemoryCandidate, rank: number): string {
  const details = [
    `score=${candidate.score.toFixed(2)}`,
    candidate.reasons.length > 0 ? `match=${candidate.reasons.join("+")}` : "",
    `id=${candidate.id}`,
  ].filter(Boolean).join("; ");
  const body = candidate.content.trim().replace(/\s+/gu, " ");
  return `${rank}. ${candidate.title}: ${body} (${details})`;
}

function stringField(record: Record<string, unknown>, key: string): string {
  const value = record[key];
  return typeof value === "string" ? value.trim() : "";
}

const ENTITY_GROUPS: Array<{ label: string; terms: string[] }> = [
  { label: "female_cousin", terms: ["female cousin", "cousin"] },
  { label: "male_cousin", terms: ["male cousin", "cousin"] },
  { label: "subordinate", terms: ["subordinate", "direct report", "employee", "staff member"] },
  { label: "boss", terms: ["boss", "manager", "supervisor"] },
  { label: "mother", terms: ["mother", "mom"] },
  { label: "father", terms: ["father", "dad"] },
  { label: "aunt", terms: ["aunt"] },
  { label: "uncle", terms: ["uncle"] },
  { label: "nephew", terms: ["nephew"] },
  { label: "niece", terms: ["niece"] },
  { label: "brother", terms: ["brother"] },
  { label: "sister", terms: ["sister"] },
  { label: "cousin", terms: ["cousin"] },
  { label: "coworker", terms: ["coworker", "colleague"] },
  { label: "friend", terms: ["friend"] },
  { label: "partner", terms: ["partner", "spouse", "wife", "husband"] },
];

const PROPERTY_GROUPS: Array<{ label: string; queryTerms: string[]; memoryTerms: string[] }> = [
  {
    label: "education",
    queryTerms: ["education", "education level", "kind of education", "degree", "schooling"],
    memoryTerms: ["education", "degree", "bachelor", "bachelor's", "master", "master's", "phd", "associate", "diploma", "high school"],
  },
  {
    label: "age",
    queryTerms: ["age", "old", "years old"],
    memoryTerms: ["age", "old", "years old"],
  },
  {
    label: "height",
    queryTerms: ["height", "tall"],
    memoryTerms: ["height", "tall", "cm", "centimeter", "centimeters", "stands"],
  },
  {
    label: "occupation",
    queryTerms: ["job", "occupation", "profession", "position", "do for a living", "does for a living", "work", "works"],
    memoryTerms: ["job", "occupation", "profession", "position", "works", "work", "employed", "engineer", "teacher", "doctor", "pilot", "specialist", "associate", "manager", "lawyer", "analyst"],
  },
  {
    label: "hobby",
    queryTerms: ["hobby", "interest", "enjoy", "enjoys", "like", "likes"],
    memoryTerms: ["hobby", "interest", "enjoys", "likes", "loves", "watching", "reading", "gardening", "traveling", "photography", "volunteering", "movies"],
  },
  {
    label: "hometown",
    queryTerms: ["hometown", "from", "come from", "comes from", "originally from"],
    memoryTerms: ["hometown", "from", "originally", "hails", "born", "raised"],
  },
  {
    label: "birthday",
    queryTerms: ["birthday", "birth date", "date of birth", "born"],
    memoryTerms: ["birthday", "birth date", "date of birth", "born"],
  },
  {
    label: "contact",
    queryTerms: ["contact number", "phone", "number", "telephone"],
    memoryTerms: ["contact", "phone", "number", "telephone"],
  },
  {
    label: "email",
    queryTerms: ["email", "email address"],
    memoryTerms: ["email", "email address"],
  },
  {
    label: "name",
    queryTerms: ["name", "called"],
    memoryTerms: ["name", "named", "called"],
  },
  {
    label: "organization",
    queryTerms: ["company", "organization", "agency", "workplace", "employer", "where does"],
    memoryTerms: ["company", "organization", "agency", "workplace", "employer", "works at", "works for"],
  },
  {
    label: "location",
    queryTerms: ["location", "located", "based", "live", "lives", "city"],
    memoryTerms: ["location", "located", "based", "lives", "city", "state"],
  },
];

const RETRIEVAL_STOPWORDS = new Set([
  "what",
  "which",
  "where",
  "when",
  "who",
  "whom",
  "whose",
  "does",
  "do",
  "did",
  "is",
  "are",
  "was",
  "were",
  "the",
  "a",
  "an",
  "of",
  "for",
  "to",
  "in",
  "on",
  "my",
  "their",
  "his",
  "her",
  "someone",
  "share",
  "kind",
  "level",
]);

function includesTerm(text: string, term: string): boolean {
  const normalizedText = ` ${normalizeText(text)} `;
  const normalizedTerm = normalizeText(term);
  return Boolean(normalizedTerm) && normalizedText.includes(` ${normalizedTerm} `);
}

function tokenSet(text: string): Set<string> {
  return new Set(
    tokenize(text)
      .filter((token) => token.length > 1)
      .filter((token) => !RETRIEVAL_STOPWORDS.has(token)),
  );
}

function overlapCount(left: Set<string>, right: Set<string>): number {
  let overlap = 0;
  for (const token of left) {
    if (right.has(token)) overlap += 1;
  }
  return overlap;
}

async function readConditionalMemoryStates(pilotHome: string, benchmarkCase: UnifiedCase): Promise<string> {
  const root = path.join(pilotHome, "conditional-memory");
  const files = await findFiles(root, (filePath) => filePath.endsWith("states.json"), 6);
  const profile = buildQuestionRetrievalProfile(benchmarkCase);
  const states: ScoredMemoryCandidate[] = [];
  for (const filePath of files.sort()) {
    try {
      const parsed = JSON.parse(await readFile(filePath, "utf8")) as {
        states?: Array<{
          condition?: Record<string, unknown>;
          axis?: string;
          value?: string;
          polarity?: string;
          scope?: string;
          status?: string;
          strength?: number;
        }>;
      };
      for (const state of parsed.states ?? []) {
        if (!state.value || state.status === "rejected" || state.status === "deprecated") continue;
        const candidate: PersistedMemoryCandidate = {
          id: `${filePath}:${states.length}`,
          title: state.axis ?? "conditional_memory",
          description: state.value,
          content: [
            `condition=${JSON.stringify(state.condition ?? {})}`,
            `axis=${state.axis ?? "general"}`,
            `value=${state.value}`,
            `polarity=${state.polarity ?? "fact"}`,
            `scope=${state.scope ?? "session"}`,
            `status=${state.status ?? "active"}`,
            `strength=${typeof state.strength === "number" ? state.strength.toFixed(2) : "unknown"}`,
          ].join(" "),
          source: "conditional_memory_state",
        };
        states.push(scorePersistedMemoryCandidate(candidate, profile));
      }
    } catch {
      // Ignore malformed state snapshots; they are diagnostic, not required.
    }
  }
  const selected = states
    .filter((state) => state.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, 6);
  return selected.length > 0
    ? ["Conditional Memory States:", ...selected.map((state, index) => renderScoredMemoryCandidate(state, index + 1))].join("\n")
    : "";
}

async function findFiles(
  root: string,
  predicate: (filePath: string) => boolean,
  maxDepth: number,
): Promise<string[]> {
  if (maxDepth < 0) return [];
  let entries;
  try {
    entries = await readdir(root, { withFileTypes: true });
  } catch {
    return [];
  }
  const files: string[] = [];
  for (const entry of entries) {
    const filePath = path.join(root, entry.name);
    if (entry.isDirectory()) {
      files.push(...await findFiles(filePath, predicate, maxDepth - 1));
    } else if (entry.isFile() && predicate(filePath)) {
      files.push(filePath);
    }
  }
  return files;
}

function dedupeMemoryBlocks(blocks: Array<{ source: string; text: string }>): Array<{ source: string; text: string }> {
  const seen = new Set<string>();
  const out: Array<{ source: string; text: string }> = [];
  for (const block of blocks) {
    const key = normalizeText(block.text);
    if (!key || seen.has(key)) continue;
    seen.add(key);
    out.push(block);
  }
  return out;
}

function truncateMemoryContext(context: string, maxChars: number): string {
  if (context.length <= maxChars) return context;
  return `${context.slice(0, maxChars)}\n\n[Memory context truncated to ${maxChars} characters.]`;
}

function renderHistoryRecord(benchmarkCase: UnifiedCase, session: UnifiedSession, turn: UnifiedTurn): string {
  return [
    "Historical memory record for later question answering.",
    `Benchmark: ${benchmarkCase.benchmark}`,
    `Case: ${benchmarkCase.case_id}`,
    `Session: ${session.session_id}`,
    `Time: ${turn.timestamp ?? session.timestamp ?? "unknown"}`,
    `Source id: ${turn.source_id ?? "unknown"}`,
    `Original speaker role: ${turn.speaker ?? turn.role}`,
    `Evidence turn: ${turn.has_answer === true ? "yes" : "unknown"}`,
    "",
    "Content:",
    turn.content,
  ].join("\n");
}

function renderFinalQuestion(benchmarkCase: UnifiedCase): string {
  const choices = benchmarkCase.choices
    ? `\nChoices:\n${Object.entries(benchmarkCase.choices).map(([key, value]) => `${key}. ${value}`).join("\n")}`
    : "";
  return [
    "Answer the benchmark question using only your stored long-term memory from this test case.",
    "Do not use external knowledge. If the answer is unknown from memory, say unknown.",
    "Do not call tools, browse, open files, or inspect the environment.",
    benchmarkCase.choices
      ? "Return only one option letter: A, B, C, or D."
      : "Return a concise answer phrase.",
    "",
    `Benchmark: ${benchmarkCase.benchmark}`,
    `Case: ${benchmarkCase.case_id}`,
    `Question date: ${benchmarkCase.question_date ?? "unknown"}`,
    `Question: ${benchmarkCase.question}`,
    choices,
  ].join("\n");
}

function scorePrediction(input: {
  benchmarkCase: UnifiedCase;
  sessionId: string;
  hypothesis: string;
  capturedTurns: number;
  memoryContext: BenchmarkMemoryContextTrace;
}): PredictionRow {
  const predictedChoice = input.benchmarkCase.choices ? extractChoice(input.hypothesis) : undefined;
  const scoreF1 = tokenF1(input.hypothesis, input.benchmarkCase.answer);
  const predictedChoiceValue = predictedChoice && input.benchmarkCase.choices
    ? input.benchmarkCase.choices[predictedChoice]
    : undefined;
  const valueCorrect = predictedChoiceValue
    ? normalizedContains(predictedChoiceValue, input.benchmarkCase.answer) || normalizedContains(input.benchmarkCase.answer, predictedChoiceValue)
    : normalizedContains(input.hypothesis, input.benchmarkCase.answer) || scoreF1 >= 0.65;
  const correct = input.benchmarkCase.gold_choice
    ? predictedChoice === input.benchmarkCase.gold_choice
    : normalizedContains(input.hypothesis, input.benchmarkCase.answer) || scoreF1 >= 0.65;
  return {
    benchmark: input.benchmarkCase.benchmark,
    case_id: input.benchmarkCase.case_id,
    question_type: input.benchmarkCase.question_type,
    session_id: input.sessionId,
    answer: input.benchmarkCase.answer,
    gold_choice: input.benchmarkCase.gold_choice,
    hypothesis: input.hypothesis,
    predicted_choice: predictedChoice,
    correct,
    value_correct: valueCorrect,
    token_f1: scoreF1,
    captured_turns: input.capturedTurns,
    evidence_turns: countEvidenceTurns(input.benchmarkCase),
    ...(input.memoryContext.structured ? {
      structured_state_count: input.memoryContext.structured.stateCount,
      structured_fact_count: input.memoryContext.structured.factCount,
      structured_retrieved_count: input.memoryContext.structured.retrievedCount,
      structured_gold_in_state: input.memoryContext.structured.goldInState,
      structured_gold_in_retrieved: input.memoryContext.structured.goldInRetrieved,
    } : {}),
  };
}

function summarizePlan(cases: UnifiedCase[], options: CliOptions): Record<string, unknown> {
  const byBenchmark: Record<string, number> = {};
  let historyTurns = 0;
  let evidenceTurns = 0;
  for (const benchmarkCase of cases) {
    byBenchmark[benchmarkCase.benchmark] = (byBenchmark[benchmarkCase.benchmark] ?? 0) + 1;
    historyTurns += benchmarkCase.history_turn_count;
    evidenceTurns += countEvidenceTurns(benchmarkCase);
  }
  return {
    memoryStrategy: options.memoryStrategy,
    reuseTraces: Boolean(options.reuseTracesPath),
    ...(options.reuseTracesPath ? { reuseTracesPath: path.resolve(options.reuseTracesPath) } : {}),
    structuredOnly: options.structuredOnly,
    structuredBatchSize: options.structuredBatchSize,
    structuredMaxOutputTokens: options.structuredMaxOutputTokens,
    ...(options.structuredExtractorModel ? { structuredExtractorModel: options.structuredExtractorModel } : {}),
    caseCount: cases.length,
    byBenchmark,
    historyTurns,
    evidenceTurns,
    willCallModel: false,
    willIngestHistory: !options.reuseTracesPath && !options.structuredOnly,
  };
}

function summarizePredictions(rows: PredictionRow[], meta: Record<string, unknown>): Record<string, unknown> {
  const byBenchmark: Record<string, { total: number; correct: number; tokenF1: number }> = {};
  const byType: Record<string, { total: number; correct: number; tokenF1: number }> = {};
  const structuredRows = rows.filter((row) => row.structured_state_count !== undefined);
  for (const row of rows) {
    addAggregate(byBenchmark, row.benchmark, row);
    addAggregate(byType, row.question_type ?? "unknown", row);
  }
  return {
    ...meta,
    total: rows.length,
    correct: rows.filter((row) => row.correct).length,
    accuracy: rows.length === 0 ? 0 : rows.filter((row) => row.correct).length / rows.length,
    valueCorrect: rows.filter((row) => row.value_correct).length,
    valueAccuracy: rows.length === 0 ? 0 : rows.filter((row) => row.value_correct).length / rows.length,
    meanTokenF1: rows.length === 0 ? 0 : rows.reduce((sum, row) => sum + row.token_f1, 0) / rows.length,
    structured: structuredRows.length === 0 ? undefined : {
      total: structuredRows.length,
      meanStateCount: structuredRows.reduce((sum, row) => sum + (row.structured_state_count ?? 0), 0) / structuredRows.length,
      meanRetrievedCount: structuredRows.reduce((sum, row) => sum + (row.structured_retrieved_count ?? 0), 0) / structuredRows.length,
      goldInState: structuredRows.filter((row) => row.structured_gold_in_state).length,
      goldInStateRate: structuredRows.filter((row) => row.structured_gold_in_state).length / structuredRows.length,
      goldInRetrieved: structuredRows.filter((row) => row.structured_gold_in_retrieved).length,
      goldInRetrievedRate: structuredRows.filter((row) => row.structured_gold_in_retrieved).length / structuredRows.length,
    },
    byBenchmark: finalizeAggregate(byBenchmark),
    byType: finalizeAggregate(byType),
  };
}

function addAggregate(target: Record<string, { total: number; correct: number; tokenF1: number }>, key: string, row: PredictionRow): void {
  target[key] ??= { total: 0, correct: 0, tokenF1: 0 };
  target[key].total += 1;
  if (row.correct) target[key].correct += 1;
  target[key].tokenF1 += row.token_f1;
}

function finalizeAggregate(input: Record<string, { total: number; correct: number; tokenF1: number }>): Record<string, unknown> {
  return Object.fromEntries(Object.entries(input).map(([key, value]) => [key, {
    total: value.total,
    correct: value.correct,
    accuracy: value.total === 0 ? 0 : value.correct / value.total,
    meanTokenF1: value.total === 0 ? 0 : value.tokenF1 / value.total,
  }]));
}

function textMessage(role: "user" | "assistant", text: string): CanonicalMessage {
  return {
    role,
    content: [{ type: "text", text }],
  };
}

async function readJsonl<T>(filePath: string, limit?: number): Promise<T[]> {
  const lines = (await readFile(filePath, "utf8"))
    .split(/\n/u)
    .map((line) => line.trim())
    .filter(Boolean);
  return lines.slice(0, limit).map((line) => JSON.parse(line) as T);
}

async function readReuseTraceMap(filePath: string): Promise<Map<string, ReuseTraceRow>> {
  const rows = await readJsonl<ReuseTraceRow>(filePath);
  const byCase = new Map<string, ReuseTraceRow>();
  for (const row of rows) {
    if (!row.case_id) continue;
    byCase.set(row.case_id, row);
  }
  return byCase;
}

function extractChoice(text: string): string | undefined {
  const trimmed = text.trim();
  const direct = trimmed.match(/^[\s"'`]*(A|B|C|D)\b/iu)?.[1];
  if (direct) return direct.toUpperCase();
  const fallback = trimmed.match(/\b(A|B|C|D)\b/iu)?.[1];
  return fallback?.toUpperCase();
}

function normalizedContains(hypothesis: string, answer: string): boolean {
  const h = normalizeText(hypothesis);
  const a = normalizeText(answer);
  return Boolean(h && a && (h.includes(a) || a.includes(h)));
}

function tokenF1(hypothesis: string, answer: string): number {
  const h = tokenize(hypothesis);
  const a = tokenize(answer);
  if (h.length === 0 || a.length === 0) return 0;
  const counts = new Map<string, number>();
  for (const token of h) counts.set(token, (counts.get(token) ?? 0) + 1);
  let overlap = 0;
  for (const token of a) {
    const count = counts.get(token) ?? 0;
    if (count <= 0) continue;
    overlap += 1;
    counts.set(token, count - 1);
  }
  if (overlap === 0) return 0;
  const precision = overlap / h.length;
  const recall = overlap / a.length;
  return (2 * precision * recall) / (precision + recall);
}

function tokenize(text: string): string[] {
  return normalizeText(text).split(/\s+/u).filter(Boolean);
}

function normalizeText(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\u00c0-\u024f\u0400-\u04ff\u4e00-\u9fff]+/giu, " ")
    .replace(/\s+/gu, " ")
    .trim();
}

function countEvidenceTurns(benchmarkCase: UnifiedCase): number {
  return benchmarkCase.sessions.reduce(
    (sum, session) => sum + session.turns.filter((turn) => turn.has_answer === true).length,
    0,
  );
}

function sanitizeId(value: string): string {
  return value.replace(/[^a-z0-9_.:-]+/giu, "_").slice(0, 120);
}

function timestampSlug(): string {
  return new Date().toISOString().replace(/[-:]/gu, "").replace(/\.\d{3}Z$/u, "Z");
}

main().catch((error) => {
  console.error(error instanceof Error ? error.stack || error.message : String(error));
  process.exit(1);
});
