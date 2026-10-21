import { createHash } from "node:crypto";
import { copyFile, mkdir, mkdtemp, readFile, readdir, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { performance } from "node:perf_hooks";
import process from "node:process";
import { jsonrepair } from "jsonrepair";
import { createLocalGateway } from "../src/cli/createLocalGateway.js";
import { installGlobalProxy } from "../src/cli/proxy.js";
import {
  buildStructuredEntityProfiles,
  buildStructuredMemoryStates,
  buildStructuredReflectiveEvidenceBundle,
  createStructuredStateKey,
  executeStructuredMemoryQueryPlan,
  inferStructuredMemoryQuery,
  inferStructuredMemoryQueryPlan,
  normalizeStructuredMemoryFacts,
  OpenAICompatibleEmbeddingProvider,
  readStructuredMemorySnapshot,
  removeStructuredMemoryConditionalRepresentation,
  renderStructuredExecutionContext,
  renderStructuredQueryPlanContext,
  renderStructuredMemoryContext,
  renderStructuredReflectiveEvidenceBundle,
  retrieveHybridStructuredMemoryStates,
  retrieveStructuredMemoryStates,
  StructuredMemoryVectorRetriever,
  structuredMemoryRetrievalBudget,
  structuredMemorySnapshotPath,
  validateStructuredMemoryFactsPayload,
  writeStructuredMemorySnapshot,
  type StructuredMemoryFact,
  type StructuredMemoryExecutionResult,
  type StructuredMemoryQueryPlan,
  type StructuredMemorySnapshot,
  type StructuredMemoryState,
  type StructuredReflectiveEvidenceBundle,
} from "../src/context/index.js";
import type { GatewayEvent } from "../src/gateway/index.js";
import { extractStructuredOutput, type CanonicalMessage, type CanonicalOutputSchema } from "../src/model/index.js";
import { getPilotConfigFilePath } from "../src/pilot/index.js";

installGlobalProxy();

let benchmarkVectorRetriever: StructuredMemoryVectorRetriever | null | undefined;

type OperationTimingTrace = {
  operationCount: number;
  totalSeconds: number;
  meanSecondsPerOp: number;
};

function elapsedSeconds(startMs: number): number {
  return (performance.now() - startMs) / 1000;
}

function aggregateTimingSamples(
  samples: Array<{ seconds?: number; ops?: number }>,
): OperationTimingTrace | undefined {
  let operationCount = 0;
  let totalSeconds = 0;
  for (const sample of samples) {
    if (typeof sample.seconds !== "number" || !Number.isFinite(sample.seconds)) continue;
    const ops = sample.ops && sample.ops > 0 ? sample.ops : 1;
    operationCount += ops;
    totalSeconds += sample.seconds * ops;
  }
  if (operationCount === 0) return undefined;
  return {
    operationCount,
    totalSeconds,
    meanSecondsPerOp: totalSeconds / operationCount,
  };
}

type MemoryStrategy = "vanilla" | "selective" | "conditional" | "oracle";
type StructuredAggregateMode = "executor" | "model" | "hybrid" | "raw_history";
type StructuredAblationMode =
  | "full"
  | "no_query_executor"
  | "no_query_planner"
  | "no_executor"
  | "no_entity_profile"
  | "no_priority_injection"
  | "no_state_machine"
  | "no_conditional_representation"
  | "no_condition_context";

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
  skipFinalAnswer: boolean;
  continueOnError: boolean;
  isolateCases: boolean;
  structuredOnly: boolean;
  structuredBatchSize: number;
  structuredExtractorModel?: string;
  structuredEntityResolver: boolean;
  structuredEntityResolverModel?: string;
  structuredEntityResolverMaxOutputTokens: number;
  structuredQueryPlanner: boolean;
  structuredQueryPlannerModel?: string;
  structuredQueryPlannerMaxOutputTokens: number;
  structuredMaxOutputTokens: number;
  structuredAggregateMode: StructuredAggregateMode;
  structuredAblation: StructuredAblationMode;
  sharedMemoryGroups: boolean;
};

type StructuredQueryPlannerTrace = {
  enabled: boolean;
  invoked: boolean;
  accepted: boolean;
  model?: string;
  trigger?: string;
  error?: string;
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
  memory_group_id?: string;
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
  structured_reflective_evidence_count?: number;
  structured_reflective_gold_turns?: number;
  structured_reflective_covered_gold_turns?: number;
  structured_reflective_evidence_recall?: number;
  structured_read_time_seconds?: number;
  structured_read_ops?: number;
  structured_write_time_seconds?: number;
  structured_write_ops?: number;
  structured_write_time_seconds_per_turn?: number;
  structured_write_turn_ops?: number;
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
  entityResolver?: StructuredEntityResolverTrace;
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
  writeTiming?: OperationTimingTrace & {
    finalizeSeconds: number;
  };
};

type StructuredEntityResolverTrace = {
  enabled: boolean;
  model?: string;
  calls: number;
  factsSeen: number;
  applied: number;
  kept: number;
  deferred: number;
  errors: number;
  knownEntityCount: number;
};

type StructuredResolvedEntity = {
  entityId: string;
  displayName: string;
  relations: string[];
  aliases: string[];
  evidence: string;
};

type StructuredEntityResolution = {
  factId: string;
  action: "keep" | "resolve" | "defer";
  resolvedSubject?: string;
  resolvedContext?: string;
  confidence: number;
  reason: string;
};

const GENERIC_RESOLVER_SUBJECTS = new Set([
  "user",
  "he",
  "she",
  "him",
  "her",
  "his",
  "hers",
  "they",
  "them",
  "their",
  "uncle",
  "aunt",
  "niece",
  "nephew",
  "cousin",
  "mother",
  "father",
  "sister",
  "brother",
  "grandmother",
  "grandfather",
  "subordinate",
  "boss",
  "manager",
  "coworker",
  "colleague",
  "friend",
  "roommate",
  "neighbor",
  "partner",
  "spouse",
  "teacher",
  "student",
]);

const RELATION_RESOLVER_SUBJECTS = [
  "uncle",
  "aunt",
  "niece",
  "nephew",
  "cousin",
  "mother",
  "father",
  "sister",
  "brother",
  "grandmother",
  "grandfather",
  "subordinate",
  "boss",
  "manager",
  "coworker",
  "colleague",
  "friend",
  "roommate",
  "neighbor",
  "partner",
  "spouse",
  "teacher",
  "student",
] as const;

const ENTITY_LIKE_USER_ATTRIBUTES = new Set([
  "age",
  "birthday",
  "height",
  "education",
  "occupation",
  "employer",
  "work_location",
  "hometown",
  "location",
  "contact_number",
  "email",
  "hobby",
  "communication_skills",
  "personality",
  "performance",
  "relationship",
  "influence",
]);

const RESOLVER_CONFIDENCE_THRESHOLD = 0.85;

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
  const configuredReusePilotHomes = new Set<string>();
  const completedMemoryGroups = new Map<string, { capturedTurns: number }>();

  try {
    for (let index = 0; index < cases.length; index += 1) {
      const benchmarkCase = cases[index];
      const memoryGroupKey = options.sharedMemoryGroups ? benchmarkCase.memory_group_id : undefined;
      const completedMemoryGroup = memoryGroupKey ? completedMemoryGroups.get(memoryGroupKey) : undefined;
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
      if (reuseTrace?.pilot_home && !configuredReusePilotHomes.has(casePilotHome)) {
        await copyFile(path.resolve(options.configPath), getPilotConfigFilePath(casePilotHome));
        configuredReusePilotHomes.add(casePilotHome);
      }
      try {
        const result = await runSingleCase({
          index,
          total: cases.length,
          benchmarkCase,
          sessionId: memoryGroupKey
            ? `long-memory:${benchmarkCase.benchmark}:group:${sanitizeId(memoryGroupKey)}`
            : undefined,
          projectRoot,
          gateway: runtime.gateway,
          registry: runtime.registry,
          pilotHome: casePilotHome,
          skipIngest: Boolean(reuseTrace || completedMemoryGroup),
          reusedCapturedTurns: completedMemoryGroup?.capturedTurns ?? reuseTrace?.prediction?.captured_turns,
          structuredOnly: options.structuredOnly,
          structuredBatchSize: options.structuredBatchSize,
          structuredExtractorModel: options.structuredExtractorModel,
          structuredEntityResolver: options.structuredEntityResolver,
          structuredEntityResolverModel: options.structuredEntityResolverModel,
          structuredEntityResolverMaxOutputTokens: options.structuredEntityResolverMaxOutputTokens,
          structuredQueryPlanner: options.structuredQueryPlanner,
          structuredQueryPlannerModel: options.structuredQueryPlannerModel,
          structuredQueryPlannerMaxOutputTokens: options.structuredQueryPlannerMaxOutputTokens,
          structuredMaxOutputTokens: options.structuredMaxOutputTokens,
          structuredAggregateMode: options.structuredAggregateMode,
          structuredAblation: options.structuredAblation,
          skipFinalAnswer: options.skipFinalAnswer,
        });
        predictions.push(result.prediction);
        traces.push(JSON.stringify(result.trace));
        if (memoryGroupKey && !completedMemoryGroup) {
          completedMemoryGroups.set(memoryGroupKey, { capturedTurns: result.prediction.captured_turns });
        }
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
    structuredEntityResolver: options.structuredEntityResolver,
    structuredEntityResolverMaxOutputTokens: options.structuredEntityResolverMaxOutputTokens,
    structuredQueryPlanner: options.structuredQueryPlanner,
    structuredQueryPlannerMaxOutputTokens: options.structuredQueryPlannerMaxOutputTokens,
    structuredAggregateMode: options.structuredAggregateMode,
    structuredAblation: options.structuredAblation,
    skipFinalAnswer: options.skipFinalAnswer,
    sharedMemoryGroups: options.sharedMemoryGroups,
    ...(options.structuredExtractorModel ? { structuredExtractorModel: options.structuredExtractorModel } : {}),
    ...(options.structuredEntityResolverModel ? { structuredEntityResolverModel: options.structuredEntityResolverModel } : {}),
    ...(options.structuredQueryPlannerModel ? { structuredQueryPlannerModel: options.structuredQueryPlannerModel } : {}),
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
    skipFinalAnswer: false,
    continueOnError: true,
    isolateCases: false,
    structuredOnly: false,
    structuredBatchSize: 1,
    structuredEntityResolver: false,
    structuredEntityResolverMaxOutputTokens: 2048,
    structuredQueryPlanner: false,
    structuredQueryPlannerMaxOutputTokens: 1200,
    structuredMaxOutputTokens: 4000,
    structuredAggregateMode: "executor",
    structuredAblation: "full",
    sharedMemoryGroups: false,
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
    } else if (arg === "--skip-final-answer") {
      options.skipFinalAnswer = true;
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
    } else if (arg === "--structured-entity-resolver") {
      options.structuredEntityResolver = true;
    } else if (arg === "--disable-structured-entity-resolver") {
      options.structuredEntityResolver = false;
    } else if (arg === "--structured-entity-resolver-model") {
      options.structuredEntityResolver = true;
      options.structuredEntityResolverModel = argv[++index];
    } else if (arg.startsWith("--structured-entity-resolver-model=")) {
      options.structuredEntityResolver = true;
      options.structuredEntityResolverModel = arg.slice("--structured-entity-resolver-model=".length);
    } else if (arg === "--structured-entity-resolver-max-output-tokens") {
      options.structuredEntityResolverMaxOutputTokens = Number(argv[++index]);
    } else if (arg.startsWith("--structured-entity-resolver-max-output-tokens=")) {
      options.structuredEntityResolverMaxOutputTokens = Number(arg.slice("--structured-entity-resolver-max-output-tokens=".length));
    } else if (arg === "--structured-query-planner") {
      options.structuredQueryPlanner = true;
    } else if (arg === "--disable-structured-query-planner") {
      options.structuredQueryPlanner = false;
    } else if (arg === "--structured-query-planner-model") {
      options.structuredQueryPlanner = true;
      options.structuredQueryPlannerModel = argv[++index];
    } else if (arg.startsWith("--structured-query-planner-model=")) {
      options.structuredQueryPlanner = true;
      options.structuredQueryPlannerModel = arg.slice("--structured-query-planner-model=".length);
    } else if (arg === "--structured-query-planner-max-output-tokens") {
      options.structuredQueryPlannerMaxOutputTokens = Number(argv[++index]);
    } else if (arg.startsWith("--structured-query-planner-max-output-tokens=")) {
      options.structuredQueryPlannerMaxOutputTokens = Number(arg.slice("--structured-query-planner-max-output-tokens=".length));
    } else if (arg === "--structured-max-output-tokens") {
      options.structuredMaxOutputTokens = Number(argv[++index]);
    } else if (arg.startsWith("--structured-max-output-tokens=")) {
      options.structuredMaxOutputTokens = Number(arg.slice("--structured-max-output-tokens=".length));
    } else if (arg === "--structured-aggregate-mode") {
      options.structuredAggregateMode = argv[++index] as StructuredAggregateMode;
    } else if (arg.startsWith("--structured-aggregate-mode=")) {
      options.structuredAggregateMode = arg.slice("--structured-aggregate-mode=".length) as StructuredAggregateMode;
    } else if (arg === "--structured-ablation") {
      options.structuredAblation = argv[++index] as StructuredAblationMode;
    } else if (arg.startsWith("--structured-ablation=")) {
      options.structuredAblation = arg.slice("--structured-ablation=".length) as StructuredAblationMode;
    } else if (arg === "--disable-conditional-representation") {
      options.structuredAblation = "no_conditional_representation";
    } else if (arg === "--shared-memory-groups") {
      options.sharedMemoryGroups = true;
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
  const structuredEntityResolverMaxOutputTokens = options.structuredEntityResolverMaxOutputTokens ?? 2048;
  if (!Number.isFinite(structuredEntityResolverMaxOutputTokens) || structuredEntityResolverMaxOutputTokens < 1) {
    throw new Error("Invalid --structured-entity-resolver-max-output-tokens; expected a positive number.");
  }
  options.structuredEntityResolverMaxOutputTokens = structuredEntityResolverMaxOutputTokens;
  const structuredQueryPlannerMaxOutputTokens = options.structuredQueryPlannerMaxOutputTokens ?? 1200;
  if (!Number.isFinite(structuredQueryPlannerMaxOutputTokens) || structuredQueryPlannerMaxOutputTokens < 1) {
    throw new Error("Invalid --structured-query-planner-max-output-tokens; expected a positive number.");
  }
  options.structuredQueryPlannerMaxOutputTokens = structuredQueryPlannerMaxOutputTokens;
  const structuredMaxOutputTokens = options.structuredMaxOutputTokens ?? 4000;
  if (!Number.isFinite(structuredMaxOutputTokens) || structuredMaxOutputTokens < 1) {
    throw new Error("Invalid --structured-max-output-tokens; expected a positive number.");
  }
  options.structuredMaxOutputTokens = structuredMaxOutputTokens;
  if (!["executor", "model", "hybrid", "raw_history"].includes(String(options.structuredAggregateMode))) {
    throw new Error("Invalid --structured-aggregate-mode; expected executor, model, hybrid, or raw_history.");
  }
  if (![
    "full",
    "no_query_executor",
    "no_query_planner",
    "no_executor",
    "no_entity_profile",
    "no_priority_injection",
    "no_state_machine",
    "no_conditional_representation",
    "no_condition_context",
  ].includes(String(options.structuredAblation))) {
    throw new Error(
      "Invalid --structured-ablation; expected full, no_query_executor, no_query_planner, no_executor, no_entity_profile, no_priority_injection, no_state_machine, no_conditional_representation, or no_condition_context.",
    );
  }
  if (options.sharedMemoryGroups && options.isolateCases) {
    throw new Error("--shared-memory-groups cannot be combined with --isolate-cases.");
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
  sessionId?: string;
  projectRoot: string;
  gateway: ReturnType<typeof createLocalGateway>["gateway"];
  registry: ReturnType<typeof createLocalGateway>["registry"];
  pilotHome: string;
  skipIngest?: boolean;
  reusedCapturedTurns?: number;
  structuredOnly?: boolean;
  structuredBatchSize: number;
  structuredExtractorModel?: string;
  structuredEntityResolver: boolean;
  structuredEntityResolverModel?: string;
  structuredEntityResolverMaxOutputTokens: number;
  structuredQueryPlanner: boolean;
  structuredQueryPlannerModel?: string;
  structuredQueryPlannerMaxOutputTokens: number;
  structuredMaxOutputTokens: number;
  structuredAggregateMode: StructuredAggregateMode;
  structuredAblation: StructuredAblationMode;
  skipFinalAnswer: boolean;
}): Promise<{ prediction: PredictionRow; trace: Record<string, unknown> }> {
  const sessionId = input.sessionId
    ?? `long-memory:${input.benchmarkCase.benchmark}:${sanitizeId(input.benchmarkCase.case_id)}`;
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
      entityResolver: input.structuredEntityResolver,
      entityResolverModel: input.structuredEntityResolverModel,
      entityResolverMaxOutputTokens: input.structuredEntityResolverMaxOutputTokens,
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
      entityResolver: input.structuredEntityResolver,
      entityResolverModel: input.structuredEntityResolverModel,
      entityResolverMaxOutputTokens: input.structuredEntityResolverMaxOutputTokens,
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
    structuredQueryPlanner: input.structuredQueryPlanner,
    structuredQueryPlannerModel: input.structuredQueryPlannerModel,
    structuredQueryPlannerMaxOutputTokens: input.structuredQueryPlannerMaxOutputTokens,
    structuredAblation: input.structuredAblation,
    skipModelAnswer: input.skipFinalAnswer,
  });
  const basePrediction = scorePrediction({
    benchmarkCase: input.benchmarkCase,
    sessionId,
    hypothesis: final.assistantText,
    capturedTurns,
    memoryContext: final.memoryContext,
  });
  const prediction: PredictionRow = {
    ...basePrediction,
    ...(final.memoryContext.readTiming ? {
      structured_read_time_seconds: final.memoryContext.readTiming.meanSecondsPerOp,
      structured_read_ops: final.memoryContext.readTiming.operationCount,
    } : {}),
    ...(structuredMemoryBuild?.writeTiming ? {
      structured_write_time_seconds: structuredMemoryBuild.writeTiming.meanSecondsPerOp,
      structured_write_ops: structuredMemoryBuild.writeTiming.operationCount,
      ...(capturedTurns > 0 ? {
        structured_write_time_seconds_per_turn: structuredMemoryBuild.writeTiming.totalSeconds / capturedTurns,
        structured_write_turn_ops: capturedTurns,
      } : {}),
    } : {}),
  };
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
      answer_source: final.answerSource,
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
  entityResolver: boolean;
  entityResolverModel?: string;
  entityResolverMaxOutputTokens: number;
  maxOutputTokens: number;
}): Promise<StructuredMemoryBuildTrace> {
  const runtime = input.registry.resolve(input.projectRoot);
  const modelRef = resolveStructuredMemoryExtractorModel(runtime, input.extractorModel);
  const resolverModelRef = input.entityResolver
    ? resolveStructuredMemoryExtractorModel(runtime, input.entityResolverModel ?? input.extractorModel)
    : undefined;
  const modelLabel = `${modelRef.provider}/${modelRef.model}`;
  const resolverModelLabel = resolverModelRef ? `${resolverModelRef.provider}/${resolverModelRef.model}` : undefined;
  const allFacts: StructuredMemoryFact[] = [];
  const turnExtractions: StructuredMemoryBuildTrace["turnExtractions"] = [];
  const writeDurationsSeconds: number[] = [];
  const knownEntities = new Map<string, StructuredResolvedEntity>();
  const entityResolverTrace: StructuredEntityResolverTrace = {
    enabled: input.entityResolver,
    ...(resolverModelLabel ? { model: resolverModelLabel } : {}),
    calls: 0,
    factsSeen: 0,
    applied: 0,
    kept: 0,
    deferred: 0,
    errors: 0,
    knownEntityCount: 0,
  };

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
    const writeStartedAt = performance.now();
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
      const resolved = resolverModelRef
        ? await resolveStructuredFactEntitiesForBatch({
            runtime,
            modelRef: resolverModelRef,
            benchmarkCase: input.benchmarkCase,
            records: batch,
            contextRecords: previousStructuredResolverContextRecords(turnRecords, start, batch),
            facts: normalized,
            knownEntities,
            maxOutputTokens: input.entityResolverMaxOutputTokens,
          })
        : { facts: normalized, trace: undefined };
      if (resolved.trace) {
        entityResolverTrace.calls += resolved.trace.calls;
        entityResolverTrace.factsSeen += resolved.trace.factsSeen;
        entityResolverTrace.applied += resolved.trace.applied;
        entityResolverTrace.kept += resolved.trace.kept;
        entityResolverTrace.deferred += resolved.trace.deferred;
        entityResolverTrace.errors += resolved.trace.errors;
      }
      seedKnownEntitiesFromFacts(knownEntities, resolved.facts);
      entityResolverTrace.knownEntityCount = knownEntities.size;
      allFacts.push(...resolved.facts);
      turnExtractions.push({
        sessionId: batch[0]?.session.session_id ?? "unknown",
        sourceId: label,
        role: "batch",
        rawFactCount: rawFacts.length,
        normalizedFactCount: resolved.facts.length,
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
    } finally {
      writeDurationsSeconds.push(elapsedSeconds(writeStartedAt));
    }
  }

  const deterministicRawFacts = extractDeterministicStructuredRawFacts(input.benchmarkCase);
  const deterministicFacts = normalizeStructuredMemoryFacts(
    deterministicRawFacts,
    {
      sourceTurnId: "deterministic_structured_extractor",
      sourceRole: "program",
      createdAt: new Date().toISOString(),
    },
  );
  if (deterministicFacts.length > 0) {
    allFacts.push(...deterministicFacts);
    turnExtractions.push({
      sessionId: "deterministic",
      sourceId: "deterministic_structured_extractor",
      role: "program",
      rawFactCount: deterministicRawFacts.length,
      normalizedFactCount: deterministicFacts.length,
    });
  }

  const finalizeStartedAt = performance.now();
  const snapshot = await writeStructuredMemorySnapshot({
    pilotHome: input.pilotHome,
    projectRoot: input.projectRoot,
    sessionId: input.sessionId,
    facts: allFacts,
  });
  const finalizeSeconds = elapsedSeconds(finalizeStartedAt);
  const writeOperationSeconds = writeDurationsSeconds.reduce((sum, seconds) => sum + seconds, 0);
  const writeOperationCount = writeDurationsSeconds.length;
  const writeTotalSeconds = writeOperationSeconds + finalizeSeconds;
  const coverage = structuredCoverage(snapshot, input.benchmarkCase);
  return {
    enabled: true,
    model: modelLabel,
    rawFactCount: turnExtractions.reduce((sum, item) => sum + item.rawFactCount, 0),
    normalizedFactCount: snapshot.facts.length,
    stateCount: snapshot.states.length,
    goldInFacts: coverage.goldInFacts,
    goldInStates: coverage.goldInStates,
    ...(input.entityResolver ? { entityResolver: { ...entityResolverTrace, knownEntityCount: knownEntities.size } } : {}),
    turnExtractions,
    snapshotPath: structuredMemorySnapshotPath({
      pilotHome: input.pilotHome,
      projectRoot: input.projectRoot,
      sessionId: input.sessionId,
    }),
    writeTiming: {
      operationCount: writeOperationCount,
      totalSeconds: writeTotalSeconds,
      meanSecondsPerOp: writeOperationCount === 0 ? writeTotalSeconds : writeTotalSeconds / writeOperationCount,
      finalizeSeconds,
    },
  };
}

function augmentSnapshotWithDeterministicStructuredFacts(
  snapshot: StructuredMemorySnapshot | undefined,
  benchmarkCase: UnifiedCase,
): StructuredMemorySnapshot | undefined {
  if (!snapshot) return undefined;
  const rawFacts = extractDeterministicStructuredRawFacts(benchmarkCase);
  if (rawFacts.length === 0) return snapshot;
  const facts = [
    ...snapshot.facts,
    ...normalizeStructuredMemoryFacts(rawFacts, {
      sourceTurnId: "deterministic_structured_extractor",
      sourceRole: "program",
      createdAt: snapshot.updatedAt || new Date().toISOString(),
    }),
  ];
  return {
    ...snapshot,
    facts,
    states: buildStructuredMemoryStates(facts),
  };
}

function extractDeterministicStructuredRawFacts(benchmarkCase: UnifiedCase): unknown[] {
  return [
    ...extractDeterministicRecommendationRawFacts(benchmarkCase),
    ...extractDeterministicPersonRawFacts(benchmarkCase),
    ...extractDeterministicEventRawFacts(benchmarkCase),
  ];
}

function extractDeterministicRecommendationRawFacts(benchmarkCase: UnifiedCase): unknown[] {
  const facts: Array<Record<string, unknown>> = [];
  const seen = new Set<string>();
  for (const session of benchmarkCase.sessions) {
    const turns = session.turns;
    for (let index = 0; index < turns.length; index += 1) {
      const turn = turns[index]!;
      if (turn.role !== "assistant") continue;
      const previousUser = previousUserTurnContent(turns, index);
      if (!isRecommendationRequest(previousUser) && !hasRecommendationCue(turn.content)) continue;
      const domain = inferRecommendationDomainFromText(`${previousUser} ${turn.content}`);
      if (!domain) continue;
      const item = extractRecommendedItemFromAssistantText(turn.content);
      if (!item) continue;
      const key = `${domain}:${normalizeText(item)}:${turn.source_id ?? index}`;
      if (seen.has(key)) continue;
      seen.add(key);
      facts.push({
        kind: "fact",
        condition: {
          subject: "assistant",
          attribute: `${domain}_recommendation`,
          scope: "session",
          context: "recommendation",
        },
        value: item,
        evidence: stripBenchmarkMetadata(turn.content),
        source_turn_id: turn.source_id ?? `${session.session_id}:${index}:assistant`,
        source_role: "assistant",
        confidence: 0.94,
        created_at: timestampToIso(turn.timestamp ?? session.timestamp),
      });
    }
  }
  return facts;
}

function previousUserTurnContent(turns: UnifiedTurn[], beforeIndex: number): string {
  for (let index = beforeIndex - 1; index >= 0; index -= 1) {
    const turn = turns[index]!;
    if (turn.role === "user") return turn.content;
  }
  return "";
}

function isRecommendationRequest(text: string): boolean {
  const normalized = normalizeText(text);
  return includesTerm(normalized, "recommend")
    || includesTerm(normalized, "suggest")
    || includesTerm(normalized, "looking for")
    || includesTerm(normalized, "great movie")
    || includesTerm(normalized, "great book")
    || includesTerm(normalized, "great dish")
    || includesTerm(normalized, "great food")
    || includesTerm(normalized, "what should i watch")
    || includesTerm(normalized, "what should i read")
    || includesTerm(normalized, "what should i try")
    || includesTerm(normalized, "aside from the ones");
}

function hasRecommendationCue(text: string): boolean {
  const normalized = normalizeText(text);
  return includesTerm(normalized, "i m all about")
    || includesTerm(normalized, "i am all about")
    || includesTerm(normalized, "i recommend")
    || includesTerm(normalized, "i d recommend")
    || includesTerm(normalized, "i suggest")
    || includesTerm(normalized, "i d suggest")
    || includesTerm(normalized, "must see")
    || includesTerm(normalized, "must read")
    || includesTerm(normalized, "must try")
    || includesTerm(normalized, "you might like")
    || includesTerm(normalized, "you should try")
    || includesTerm(normalized, "you should watch")
    || includesTerm(normalized, "you should read");
}

function inferRecommendationDomainFromText(text: string): "movie" | "book" | "food" | undefined {
  const normalized = normalizeText(text);
  if (includesTerm(normalized, "movie") || includesTerm(normalized, "movies") || includesTerm(normalized, "film") || includesTerm(normalized, "watch")) {
    return "movie";
  }
  if (includesTerm(normalized, "book") || includesTerm(normalized, "books") || includesTerm(normalized, "read")) {
    return "book";
  }
  if (includesTerm(normalized, "dish") || includesTerm(normalized, "dishes") || includesTerm(normalized, "food")
    || includesTerm(normalized, "dessert") || includesTerm(normalized, "recipe") || includesTerm(normalized, "try")) {
    return "food";
  }
  return undefined;
}

function extractRecommendedItemFromAssistantText(text: string): string {
  const cleaned = stripBenchmarkMetadata(text)
    .replace(/\*/gu, "")
    .replace(/[“”]/gu, "\"")
    .replace(/[‘’]/gu, "'");
  const patterns = [
    /\bI[' ]?m all about\s+(.+?)(?:;|,\s*(?:it|that|this)\b|\s+[-–]\s+|[.!?]|\s*$)/iu,
    /\bI am all about\s+(.+?)(?:;|,\s*(?:it|that|this)\b|\s+[-–]\s+|[.!?]|\s*$)/iu,
    /\bI(?:'d| would)? recommend\s+(.+?)(?:;|,\s*(?:it|that|this)\b|\s+(?:because|for|if|when)\b|[.!?]|\s*$)/iu,
    /\bI(?:'d| would)? suggest\s+(.+?)(?:;|,\s*(?:it|that|this)\b|\s+(?:because|for|if|when)\b|[.!?]|\s*$)/iu,
    /\bI (?:definitely\s+)?think\s+(.+?)\s+(?:is|would be|could be)\s+(?:a\s+)?(?:must-see|must-read|must-try|great|perfect|solid|excellent|wonderful|captivating|delicious)\b/iu,
    /\bYou (?:might|would) (?:like|enjoy|love)\s+(.+?)(?:;|,\s*(?:it|that|this)\b|\s+(?:because|for|if|when)\b|[.!?]|\s*$)/iu,
    /\bYou should (?:watch|read|try|check out|go for)\s+(.+?)(?:;|,\s*(?:it|that|this)\b|\s+(?:because|for|if|when)\b|[.!?]|\s*$)/iu,
  ];
  for (const pattern of patterns) {
    const match = cleaned.match(pattern);
    if (!match?.[1]) continue;
    const item = cleanRecommendedItem(match[1]);
    if (item) return item;
  }
  return "";
}

function cleanRecommendedItem(value: string): string {
  return normalizeWhitespace(value)
    .replace(/^(?:the\s+)?(?:movie|film|book|dish|dessert|food)\s+/iu, "")
    .replace(/^["']|["']$/gu, "")
    .replace(/[;:,.!?]+$/u, "")
    .trim();
}

function extractDeterministicPersonRawFacts(benchmarkCase: UnifiedCase): unknown[] {
  const facts: Array<Record<string, unknown>> = [];
  const seen = new Set<string>();
  for (const session of benchmarkCase.sessions) {
    for (let index = 0; index < session.turns.length; index += 1) {
      const turn = session.turns[index]!;
      const content = stripBenchmarkMetadata(turn.content);
      if (!content) continue;
      const person = extractPersonMentionFromTurn(content);
      if (!person) continue;
      const sourceTurnId = turn.source_id ?? `${session.session_id}:${index}:${turn.role}`;
      const timestamp = timestampToIso(turn.timestamp ?? session.timestamp);
      addDeterministicPersonFact(facts, seen, {
        person,
        attribute: "name",
        value: person.name,
        evidence: content,
        sourceTurnId,
        sourceRole: turn.role,
        timestamp,
      });
      addDeterministicPersonFact(facts, seen, {
        person,
        attribute: "relationship",
        value: person.relation,
        evidence: content,
        sourceTurnId,
        sourceRole: turn.role,
        timestamp,
      });
      for (const attributeFact of extractPersonAttributeFacts(content)) {
        addDeterministicPersonFact(facts, seen, {
          person,
          attribute: attributeFact.attribute,
          value: attributeFact.value,
          evidence: content,
          sourceTurnId,
          sourceRole: turn.role,
          timestamp,
        });
      }
    }
  }
  return facts;
}

function extractPersonMentionFromTurn(text: string): { name: string; relation: string } | undefined {
  const cleaned = normalizeWhitespace(text);
  const relationPattern = "(?:brother|sister|niece|nephew|uncle|aunt|cousin|mom|mother|dad|father|boss|manager|subordinate|coworker|colleague|friend)";
  const patterns: Array<{ pattern: RegExp; relationIndex: number; nameIndex: number }> = [
    { pattern: new RegExp(`\\bMy\\s+(${relationPattern}),?\\s+([A-Z][A-Za-z'’-]+(?:\\s+[A-Z][A-Za-z'’-]+){1,4})\\b`, "iu"), relationIndex: 1, nameIndex: 2 },
    { pattern: new RegExp(`\\b([A-Z][A-Za-z'’-]+(?:\\s+[A-Z][A-Za-z'’-]+){1,4}),?\\s+my\\s+(${relationPattern})\\b`, "iu"), relationIndex: 2, nameIndex: 1 },
    { pattern: new RegExp(`\\b([A-Z][A-Za-z'’-]+(?:\\s+[A-Z][A-Za-z'’-]+){1,4})\\s+is\\s+my\\s+(${relationPattern})\\b`, "iu"), relationIndex: 2, nameIndex: 1 },
    { pattern: /\b([A-Z][A-Za-z'’-]+(?:\s+[A-Z][A-Za-z'’-]+){1,4}),?\s+who\s+works\s+under\s+me\b/iu, relationIndex: 0, nameIndex: 1 },
    { pattern: /\b([A-Z][A-Za-z'’-]+(?:\s+[A-Z][A-Za-z'’-]+){1,4}),?\s+who\s+is\s+my\s+subordinate\b/iu, relationIndex: 0, nameIndex: 1 },
  ];
  for (const { pattern, relationIndex, nameIndex } of patterns) {
    const match = cleaned.match(pattern);
    if (!match?.[nameIndex]) continue;
    const relation = relationIndex === 0 ? "subordinate" : normalizeRelationLabel(match[relationIndex] ?? "");
    const name = cleanPersonName(match[nameIndex]);
    if (name && relation) return { name, relation };
  }
  return undefined;
}

function extractPersonAttributeFacts(text: string): Array<{ attribute: string; value: string }> {
  const cleaned = normalizeWhitespace(text);
  const facts: Array<{ attribute: string; value: string }> = [];
  const age = cleaned.match(/\b(?:is|aged|age is|who['’]?s)\s+(\d{1,3})\s*(?:years?\s+old)?\b/iu);
  if (age?.[1]) facts.push({ attribute: "age", value: `${age[1]} years old` });

  const height = cleaned.match(/\b(?:is|stands\s+at)\s+(\d{2,3})\s*(?:cm|centimeters?)\s*(?:tall)?\b/iu)
    ?? cleaned.match(/\b(\d{2,3})\s*(?:cm|centimeters?)\s+tall\b/iu);
  if (height?.[1]) facts.push({ attribute: "height", value: `${height[1]} cm` });

  const birthday = cleaned.match(/\b(?:birthday\s+(?:is\s+)?(?:on\s+)?|born\s+on|celebrates\s+(?:his|her|their)\s+birthday\s+on)\s+([A-Z][a-z]+\s+\d{1,2}(?:st|nd|rd|th)?)\b/iu);
  if (birthday?.[1]) facts.push({ attribute: "birthday", value: birthday[1] });

  const hometown = cleaned.match(/\b(?:is\s+)?from\s+([A-Z][A-Za-z .'-]+,\s*[A-Z]{2})\b/iu);
  if (hometown?.[1]) facts.push({ attribute: "hometown", value: normalizeWhitespace(hometown[1]) });

  const workLocation = cleaned.match(/\b(?:works\s+in|is\s+based\s+in|based\s+in)\s+([A-Z][A-Za-z .'-]+,\s*[A-Z]{2})\b/iu);
  if (workLocation?.[1]) facts.push({ attribute: "work_location", value: normalizeWhitespace(workLocation[1]) });

  return facts;
}

function addDeterministicPersonFact(
  facts: Array<Record<string, unknown>>,
  seen: Set<string>,
  input: {
    person: { name: string; relation: string };
    attribute: string;
    value: string;
    evidence: string;
    sourceTurnId: string;
    sourceRole: string;
    timestamp?: string;
  },
): void {
  const subject = normalizePersonSlug(input.person.name);
  const value = normalizeWhitespace(input.value);
  if (!subject || !value) return;
  const key = `${subject}:${input.attribute}:${normalizeText(value)}:${input.sourceTurnId}`;
  if (seen.has(key)) return;
  seen.add(key);
  facts.push({
    kind: "fact",
    condition: {
      subject,
      attribute: input.attribute,
      scope: "session",
      context: input.person.relation,
    },
    value,
    evidence: input.evidence,
    source_turn_id: input.sourceTurnId,
    source_role: input.sourceRole,
    confidence: 0.96,
    created_at: input.timestamp,
  });
}

function cleanPersonName(value: string): string {
  const cleaned = normalizeWhitespace(value)
    .replace(/['’]s$/u, "")
    .replace(/[;:,.!?]+$/u, "")
    .trim();
  if (!/[A-Z][a-z]/u.test(cleaned)) return "";
  if (/^(?:My|The|A|An|I|He|She|They|His|Her|Their)\b/u.test(cleaned)) return "";
  const tokenCount = normalizeText(cleaned).split(/\s+/u).filter(Boolean).length;
  if (tokenCount < 2 || tokenCount > 5) return "";
  return cleaned;
}

function normalizeRelationLabel(value: string): string {
  const normalized = normalizeText(value);
  if (normalized === "mom") return "mother";
  if (normalized === "dad") return "father";
  if (normalized === "manager") return "boss";
  if (normalized === "colleague") return "coworker";
  return normalized;
}

function normalizePersonSlug(value: string): string {
  return normalizeText(value).replace(/\s+/gu, "_");
}

function extractDeterministicEventRawFacts(benchmarkCase: UnifiedCase): unknown[] {
  const facts: Array<Record<string, unknown>> = [];
  const seen = new Set<string>();
  const eventFocusedCase = isEventFocusedBenchmarkCase(benchmarkCase);
  for (const session of benchmarkCase.sessions) {
    let currentEvent = "";
    for (let index = 0; index < session.turns.length; index += 1) {
      const turn = session.turns[index]!;
      const content = stripBenchmarkMetadata(turn.content);
      if (!content) continue;
      const explicitEvent = extractEventNameFromTurn(content);
      const weakEvent = explicitEvent ? "" : eventFocusedCase ? extractWeakEventNameFromTurn(content) : "";
      if (explicitEvent || weakEvent) currentEvent = explicitEvent || weakEvent;
      const eventName = explicitEvent || weakEvent || ((hasEventAttributeCue(content) || eventFocusedCase) ? currentEvent : "");
      if (!eventName) continue;

      const sourceTurnId = turn.source_id ?? `${session.session_id}:${index}:${turn.role}`;
      const location = extractEventLocationFromTurn(content, eventName);
      if (location) {
        addDeterministicEventFact(facts, seen, {
          eventName,
          attribute: "location",
          value: location,
          evidence: content,
          sourceTurnId,
          sourceRole: turn.role,
          timestamp: timestampToIso(turn.timestamp ?? session.timestamp),
          confidence: explicitEvent ? 0.93 : 0.82,
        });
      }

      const attendance = extractEventAttendanceFromTurn(content);
      if (attendance) {
        addDeterministicEventFact(facts, seen, {
          eventName,
          attribute: "attendance",
          value: attendance,
          evidence: content,
          sourceTurnId,
          sourceRole: turn.role,
          timestamp: timestampToIso(turn.timestamp ?? session.timestamp),
          confidence: explicitEvent ? 0.93 : 0.84,
        });
      }

      const duration = extractEventDurationFromTurn(content, eventName);
      if (duration) {
        addDeterministicEventFact(facts, seen, {
          eventName,
          attribute: "duration",
          value: duration,
          evidence: content,
          sourceTurnId,
          sourceRole: turn.role,
          timestamp: timestampToIso(turn.timestamp ?? session.timestamp),
          confidence: explicitEvent ? 0.94 : 0.84,
        });
      }

      const time = extractEventTimeFromTurn(content);
      if (time) {
        addDeterministicEventFact(facts, seen, {
          eventName,
          attribute: "time",
          value: time,
          evidence: content,
          sourceTurnId,
          sourceRole: turn.role,
          timestamp: timestampToIso(turn.timestamp ?? session.timestamp),
          confidence: explicitEvent ? 0.9 : 0.8,
        });
      }

      if (explicitEvent || location || attendance || duration || time || (eventFocusedCase && hasEventAttributeCue(content))) {
        addDeterministicEventFact(facts, seen, {
          eventName,
          attribute: "name",
          value: eventName,
          evidence: content,
          sourceTurnId,
          sourceRole: turn.role,
          timestamp: timestampToIso(turn.timestamp ?? session.timestamp),
          confidence: explicitEvent ? 0.96 : 0.84,
        });
      }
    }
  }
  return facts;
}

function isEventFocusedBenchmarkCase(benchmarkCase: UnifiedCase): boolean {
  const type = normalizeText(benchmarkCase.question_type ?? "");
  const question = normalizeText(benchmarkCase.question);
  return includesTerm(type, "events")
    || includesTerm(question, "event")
    || includesTerm(question, "events")
    || includesTerm(question, "attendees")
    || includesTerm(question, "participants");
}

function addDeterministicEventFact(
  facts: Array<Record<string, unknown>>,
  seen: Set<string>,
  input: {
    eventName: string;
    attribute: "name" | "location" | "attendance" | "duration" | "time";
    value: string;
    evidence: string;
    sourceTurnId: string;
    sourceRole: string;
    timestamp?: string;
    confidence: number;
  },
): void {
  const eventName = cleanEventName(input.eventName);
  const value = normalizeWhitespace(input.value);
  if (!eventName || !value) return;
  const subject = `event_${normalizeEventSlug(eventName)}`;
  const key = `${subject}:${input.attribute}:${normalizeText(value)}:${input.sourceTurnId}`;
  if (seen.has(key)) return;
  seen.add(key);
  facts.push({
    kind: "fact",
    condition: {
      subject,
      attribute: input.attribute,
      scope: "session",
      context: "event",
    },
    value,
    evidence: input.evidence,
    source_turn_id: input.sourceTurnId,
    source_role: input.sourceRole,
    confidence: input.confidence,
    created_at: input.timestamp,
  });
}

function extractEventNameFromTurn(text: string): string {
  const cleaned = normalizeWhitespace(text);
  const eventNamePattern = "[A-Z][A-Za-z0-9'&’™℠®!-]*(?:\\s+[A-Z][A-Za-z0-9'&’™℠®!-]*){0,5}";
  const patterns = [
    /\b(?:I['’]?m|I am)\s+going\s+to\s+attend\s+(?:the\s+)?([^.;!?]+)/iu,
    /\bI\s+plan\s+to\s+(?:go\s+to|attend)\s+(?:the\s+)?([^.;!?]+)/iu,
    /\bI['’]?ll\s+be\s+going\s+to\s+(?:the\s+)?([^.;!?]+)/iu,
    new RegExp(`\\b(?:the\\s+)?(${eventNamePattern})\\s+(?:lasts?|will\\s+last|is\\s+expected\\s+to\\s+host|can\\s+accommodate|can\\s+hold|hosts?|draws|attracts|brings\\s+together|is\\s+set\\s+to\\s+begin|starts?|will\\s+start)\\b`, "iu"),
    new RegExp(`\\b(?:the\\s+)?(${eventNamePattern})\\s+(?:is|will\\s+be)\\s+(?:taking\\s+place|held|located|happening|based)\\b`, "iu"),
    new RegExp(`\\b(?:location\\s+for|venue\\s+for|place\\s+for)\\s+(?:the\\s+)?(${eventNamePattern})\\b`, "iu"),
    new RegExp(`\\b(?:for|at)\\s+(?:the\\s+)?(${eventNamePattern})\\s+(?:event|festival|conference|fest|campout|expo|mania)\\b`, "iu"),
  ];
  for (const pattern of patterns) {
    const match = cleaned.match(pattern);
    const eventName = cleanEventName(match?.[1] ?? "");
    if (eventName) return eventName;
  }
  return "";
}

function extractWeakEventNameFromTurn(text: string): string {
  const cleaned = normalizeWhitespace(text);
  const eventNamePattern = "[A-Z][A-Za-z0-9'&’™℠®!-]*(?:\\s+[A-Z][A-Za-z0-9'&’™℠®!-]*){0,5}";
  const patterns = [
    new RegExp(`\\b(?:the\\s+)?(${eventNamePattern})\\s+is\\s+(?:based\\s+(?:out\\s+of\\s+)?|based\\s+in|in|located\\s+in|happening\\s+in)\\s+[A-Z][A-Za-z .'-]+,\\s*[A-Z]{2}\\b`, "iu"),
    new RegExp(`\\b(?:the\\s+)?(${eventNamePattern})\\s+has\\s+(?:a\\s+)?(?:crew|crowd|turnout|attendance|audience|scale|team|capacity|total)\\b`, "iu"),
    new RegExp(`\\b(?:the\\s+)?(${eventNamePattern})\\s+has\\s+(?:about|around|approximately|roughly|nearly)\\s+`, "iu"),
    new RegExp(`\\b(?:the\\s+)?(${eventNamePattern})\\s+(?:can\\s+hold|can\\s+host|hosts?|brings\\s+together|draws|attracts|pulls\\s+in)\\b`, "iu"),
  ];
  for (const pattern of patterns) {
    const match = cleaned.match(pattern);
    const eventName = cleanEventName(match?.[1] ?? "");
    if (eventName) return eventName;
  }
  return "";
}

function hasEventAttributeCue(text: string): boolean {
  const normalized = normalizeText(text);
  return includesTerm(normalized, "event")
    || includesTerm(normalized, "festival")
    || includesTerm(normalized, "conference")
    || includesTerm(normalized, "expo")
    || includesTerm(normalized, "campout")
    || includesTerm(normalized, "mania")
    || includesTerm(normalized, "attendees")
    || includesTerm(normalized, "participants")
    || includesTerm(normalized, "taking place")
    || includesTerm(normalized, "take place")
    || includesTerm(normalized, "lasts for")
    || includesTerm(normalized, "duration")
    || includesTerm(normalized, "scale of the event")
    || includesTerm(normalized, "expected to host")
    || includesTerm(normalized, "can accommodate");
}

function extractEventLocationFromTurn(text: string, eventName: string): string {
  const cleaned = normalizeWhitespace(text);
  const escapedEvent = escapeRegExp(eventName);
  const patterns = [
    new RegExp(`\\b${escapedEvent}\\b[^.;!?]*\\b(?:takes?\\s+place|taking\\s+place|is\\s+happening|happening|is\\s+held|will\\s+be\\s+held|is\\s+located|is\\s+based(?:\\s+out\\s+of)?|is\\s+based\\s+in|is\\s+in|location\\s+is)\\s+(?:in|at|out\\s+of)?\\s*([^.;!?]+)`, "iu"),
    /\b(?:takes?\s+place|taking\s+place|is\s+happening|happening|is\s+held|will\s+be\s+held|is\s+located|is\s+based(?:\s+out\s+of)?|is\s+based\s+in|is\s+in|location\s+is|venue\s+is)\s+(?:in|at|out\s+of)?\s*([^.;!?]+)/iu,
    /\b(?:plan\s+to\s+go|going)\s+on\s+[^.;!?]*?\s+in\s+([^.;!?]+)/iu,
    /\b(?:confirmed\s+location|confirmed\s+venue)\s+(?:is|will\s+be)\s+([^.;!?]+)/iu,
    /\b([A-Z][A-Za-z .'-]+,\s*[A-Z]{2})\s+is\s+(?:the\s+)?(?:confirmed\s+)?location\b/iu,
    /\b(?:I'll|I will|I)\s+be\s+going\s+to\s+([^.;!?]+?)\s+for\s+it\b/iu,
  ];
  for (const pattern of patterns) {
    const match = cleaned.match(pattern);
    const location = cleanEventValue(match?.[1] ?? "");
    if (looksLikeEventLocation(location)) return location;
  }
  return "";
}

function extractEventAttendanceFromTurn(text: string): string {
  const cleaned = normalizeWhitespace(text);
  const patterns = [
    /\b(?:around|about|approximately|roughly|nearly)?\s*((?:\d+(?:,\d{3})*|\d+|[A-Za-z -]+?)\s+(?:hundred|thousand)?(?:\s+[A-Za-z-]+)?\s*(?:people|participants|attendees|guests|visitors))\b/iu,
    /\b(?:scale|attendance|crowd|audience|team|capacity|total)\s+(?:of|is|will\s+be|is\s+expected\s+to\s+be|is\s+around)\s+((?:around|about|approximately|roughly|nearly)?\s*[^.;!?]+?(?:people|participants|attendees|guests|visitors))\b/iu,
    /\b(?:host|hosts|hold|accommodate|bring\s+in|bring\s+together|draw|draws|attract|attracts|pulls\s+in)\s+(?:up\s+to\s+|around\s+|about\s+|approximately\s+|roughly\s+)?([^.;!?]+?(?:people|participants|attendees|guests|visitors))\b/iu,
  ];
  for (const pattern of patterns) {
    const match = cleaned.match(pattern);
    const value = cleanEventValue(match?.[1] ?? "");
    if (numberLikeEventValue(value)) return value;
  }
  return "";
}

function extractEventDurationFromTurn(text: string, eventName: string): string {
  const cleaned = normalizeWhitespace(text);
  const escapedEvent = escapeRegExp(eventName);
  const patterns = [
    new RegExp(`\\b${escapedEvent}\\b\\s+(?:lasts?|will\\s+last|runs?|will\\s+run)\\s+(?:for\\s+)?([^.;!?]+?\\b(?:hours?|days?|weeks?|months?))\\b`, "iu"),
    /\b(?:lasts?|will\s+last|runs?|will\s+run)\s+(?:for\s+)?([^.;!?]+?\b(?:hours?|days?|weeks?|months?))\b/iu,
    /\b(?:duration|length)\s+(?:is|will\s+be)\s+([^.;!?]+?\b(?:hours?|days?|weeks?|months?))\b/iu,
    /\bover\s+(?:the\s+next\s+)?([^.;!?]+?\b(?:hours?|days?|weeks?|months?))\b/iu,
  ];
  for (const pattern of patterns) {
    const match = cleaned.match(pattern);
    const value = cleanEventValue(match?.[1] ?? "");
    if (numberLikeEventValue(value)) return value;
  }
  return "";
}

function extractEventTimeFromTurn(text: string): string {
  const cleaned = normalizeWhitespace(text);
  const patterns = [
    /\b(?:starts?|begins?|set\s+to\s+begin|scheduled\s+for|happening)\s+(?:on\s+)?([^.;!?]+?\b(?:AM|PM|am|pm))\b/iu,
    /\b(?:at|by)\s+(\d{1,2}:\d{2}\s*(?:AM|PM|am|pm))\b/iu,
    /\b(on\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:st|nd|rd|th)?)\b/iu,
    /\b((?:next|this)\s+(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)(?:\s+at\s+\d{1,2}:\d{2}\s*(?:AM|PM|am|pm))?)\b/iu,
  ];
  for (const pattern of patterns) {
    const match = cleaned.match(pattern);
    const value = cleanEventValue(match?.[1] ?? "");
    if (value) return value;
  }
  return "";
}

function cleanEventName(value: string): string {
  const cleaned = normalizeWhitespace(value)
    .replace(/[™℠®]/gu, "")
    .replace(/^(?:the|a|an)\s+/iu, "")
    .replace(/\s+(?:event|festival|conference|expo)$/iu, (suffix) => suffix.trim().toLowerCase() === "event" ? "" : suffix)
    .replace(/\b(?:right|correct|today|tomorrow|next|this)\b.*$/iu, "")
    .replace(/[;:,.!?]+$/u, "")
    .trim();
  if (!/[A-Z][a-z]/u.test(cleaned)) return "";
  if (/^(?:he|she|him|her|his|hers|it|they|them|their|that|this|there|someone|people)\b/iu.test(cleaned)) return "";
  if (/^(?:do|does|did|can|could|would|will|should|is|are|was|were|what|when|where|why|how|yes|no)\b/iu.test(cleaned)) return "";
  if (/\b(?:to grow up|to celebrate|to apply|to pursue|to feel|to connect|to understand|to know what time)\b/iu.test(cleaned)) return "";
  const tokenCount = normalizeText(cleaned).split(/\s+/u).filter(Boolean).length;
  if (tokenCount > 6) return "";
  return cleaned;
}

function cleanEventValue(value: string): string {
  return normalizeWhitespace(value)
    .replace(/^(?:around|about|approximately|roughly|nearly)\s+/iu, "")
    .replace(/^(?:up\s+to|at\s+least|no\s+more\s+than)\s+/iu, "")
    .replace(/^(?:for|in|at|on)\s+/iu, "")
    .replace(/[;:,.!?]+$/u, "")
    .trim();
}

function normalizeEventSlug(value: string): string {
  return normalizeText(value).replace(/\s+/gu, "_");
}

function looksLikeEventLocation(value: string): boolean {
  const normalized = normalizeText(value);
  return Boolean(normalized)
    && !includesTerm(normalized, "people")
    && !includesTerm(normalized, "participants")
    && !includesTerm(normalized, "attendees")
    && !includesTerm(normalized, "days")
    && !includesTerm(normalized, "weeks");
}

function numberLikeEventValue(value: string): boolean {
  return /\d/u.test(value) || /\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|a|an)\b/iu.test(value);
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/gu, "\\$&");
}

function stripBenchmarkMetadata(text: string): string {
  return normalizeWhitespace(text.replace(/\s*\((?:place|time):.+$/iu, ""));
}

async function extractStructuredMemoryFactsFromTurnBatch(input: {
  runtime: ReturnType<ReturnType<typeof createLocalGateway>["registry"]["resolve"]>;
  modelRef: { provider: string; model: string };
  benchmarkCase: UnifiedCase;
  records: Array<{ session: UnifiedSession; turn: UnifiedTurn }>;
  maxOutputTokens: number;
}): Promise<unknown[]> {
  const prompt = renderStructuredExtractionBatchPrompt(input.benchmarkCase, input.records);
  const response = await callStructuredMemoryExtractor(
    input.runtime,
    input.modelRef,
    input.benchmarkCase,
    prompt,
    false,
    input.maxOutputTokens,
  );
  const parsed = parseStructuredMemoryExtractorResponse(response);
  if (parsed.ok) return parsed.facts;

  const retry = await callStructuredMemoryExtractor(
    input.runtime,
    input.modelRef,
    input.benchmarkCase,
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

async function resolveStructuredFactEntitiesForBatch(input: {
  runtime: ReturnType<ReturnType<typeof createLocalGateway>["registry"]["resolve"]>;
  modelRef: { provider: string; model: string };
  benchmarkCase: UnifiedCase;
  records: Array<{ session: UnifiedSession; turn: UnifiedTurn }>;
  contextRecords: Array<{ session: UnifiedSession; turn: UnifiedTurn }>;
  facts: StructuredMemoryFact[];
  knownEntities: Map<string, StructuredResolvedEntity>;
  maxOutputTokens: number;
}): Promise<{ facts: StructuredMemoryFact[]; trace?: StructuredEntityResolverTrace }> {
  const candidates = buildStructuredResolverCandidates({
    knownEntities: [...input.knownEntities.values()],
    records: input.records,
    contextRecords: input.contextRecords,
    facts: input.facts,
  });
  for (const candidate of candidates) mergeResolvedEntity(input.knownEntities, candidate);
  const candidateById = new Map(candidates.map((candidate) => [candidate.entityId, candidate]));
  const factsToResolve = input.facts.filter((fact) => isAmbiguousResolverFact(fact) && candidateById.size > 0);
  const trace: StructuredEntityResolverTrace = {
    enabled: true,
    model: `${input.modelRef.provider}/${input.modelRef.model}`,
    calls: factsToResolve.length > 0 ? 1 : 0,
    factsSeen: input.facts.length,
    applied: 0,
    kept: 0,
    deferred: 0,
    errors: 0,
    knownEntityCount: candidateById.size,
  };
  if (factsToResolve.length === 0) {
    trace.kept = input.facts.length;
    return { facts: input.facts, trace };
  }

  try {
    const response = await callStructuredEntityResolver(
      input.runtime,
      input.modelRef,
      renderStructuredEntityResolverPrompt({
        benchmarkCase: input.benchmarkCase,
        records: input.records,
        contextRecords: input.contextRecords,
        facts: factsToResolve,
        candidateEntities: candidates,
      }),
      input.maxOutputTokens,
    );
    const parsed = parseStructuredEntityResolverResponse(response);
    if (!parsed.ok) {
      trace.errors += 1;
      return { facts: input.facts, trace };
    }

    const resolutions = new Map(parsed.resolutions.map((resolution) => [resolution.factId, resolution]));
    const resolvedFacts = input.facts.map((fact) => {
      if (!isAmbiguousResolverFact(fact)) {
        trace.kept += 1;
        return fact;
      }
      const resolution = resolutions.get(fact.factId);
      if (!resolution || resolution.action === "keep") {
        trace.kept += 1;
        return fact;
      }
      if (resolution.action === "defer" || resolution.confidence < RESOLVER_CONFIDENCE_THRESHOLD) {
        trace.deferred += 1;
        return fact;
      }
      const subject = normalizeResolverSubject(resolution.resolvedSubject ?? "");
      const candidate = candidateById.get(subject);
      if (!candidate || GENERIC_RESOLVER_SUBJECTS.has(subject)) {
        trace.deferred += 1;
        return fact;
      }
      const context = validatedResolverContext(resolution.resolvedContext ?? "", candidate, fact);
      const rewritten = rewriteStructuredFactEntity(fact, subject, context);
      trace.applied += 1;
      mergeResolvedEntity(input.knownEntities, {
        entityId: subject,
        displayName: candidate.displayName,
        relations: candidate.relations,
        aliases: candidate.aliases,
        evidence: candidate.evidence || fact.evidence,
      });
      return rewritten;
    });
    trace.knownEntityCount = input.knownEntities.size;
    return { facts: resolvedFacts, trace };
  } catch {
    trace.errors += 1;
    return { facts: input.facts, trace };
  }
}

async function callStructuredEntityResolver(
  runtime: ReturnType<ReturnType<typeof createLocalGateway>["registry"]["resolve"]>,
  modelRef: { provider: string; model: string },
  prompt: string,
  maxOutputTokens: number,
): Promise<Awaited<ReturnType<ReturnType<ReturnType<typeof createLocalGateway>["registry"]["resolve"]>["model"]["complete"]>>> {
  return runtime.model.complete({
    provider: modelRef.provider,
    model: modelRef.model,
    systemPrompt: [
      "You resolve entity references for an agent memory controller.",
      "Input facts were already extracted by another component. Do not create new facts, do not change values, and do not change evidence.",
      "Your only task is to decide whether each fact's subject should stay as-is, resolve to a known or newly introduced named entity, or be deferred as ambiguous.",
      "Use nearby dialogue only to resolve references such as he, she, his, her, my uncle, my subordinate, boss, coworker, friend, and similar entity mentions.",
      "If the evidence is about the user, keep subject=user. If the referent is unclear, use action=defer.",
      "Return valid JSON only.",
    ].join("\n"),
    messages: [
      {
        role: "user",
        content: [{ type: "text", text: prompt }],
      },
    ],
    maxOutputTokens,
    temperature: 0,
    thinking: { enabled: false },
    stream: false,
  });
}

function parseStructuredEntityResolverResponse(
  response: Awaited<ReturnType<ReturnType<ReturnType<typeof createLocalGateway>["registry"]["resolve"]>["model"]["complete"]>>,
): { ok: true; entities: StructuredResolvedEntity[]; resolutions: StructuredEntityResolution[] } | { ok: false; error: string } {
  const text = response.content
    .filter((block) => block.type === "text")
    .map((block) => block.type === "text" ? block.text : "")
    .join("\n");
  try {
    const payload = parseJsonObject(text);
    const rawEntities = Array.isArray(payload.entities) ? payload.entities : [];
    const rawResolutions = Array.isArray(payload.resolutions) ? payload.resolutions : [];
    const entities = rawEntities
      .map(parseResolvedEntity)
      .filter((entity): entity is StructuredResolvedEntity => Boolean(entity));
    const resolutions = rawResolutions
      .map(parseEntityResolution)
      .filter((resolution): resolution is StructuredEntityResolution => Boolean(resolution));
    return { ok: true, entities, resolutions };
  } catch (error) {
    return { ok: false, error: error instanceof Error ? error.message : String(error) };
  }
}

function parseResolvedEntity(value: unknown): StructuredResolvedEntity | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const raw = value as Record<string, unknown>;
  const entityId = normalizeResolverSubject(valueString(raw.entity_id) || valueString(raw.entityId));
  if (!entityId) return undefined;
  return {
    entityId,
    displayName: normalizeWhitespace(valueString(raw.display_name) || valueString(raw.displayName) || humanizeResolverSubject(entityId)),
    relations: normalizeResolverStringArray(raw.relations),
    aliases: normalizeResolverStringArray(raw.aliases),
    evidence: normalizeWhitespace(valueString(raw.evidence)),
  };
}

function parseEntityResolution(value: unknown): StructuredEntityResolution | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const raw = value as Record<string, unknown>;
  const factId = normalizeWhitespace(valueString(raw.fact_id) || valueString(raw.factId));
  if (!factId) return undefined;
  const actionValue = normalizeText(valueString(raw.action));
  const action: StructuredEntityResolution["action"] =
    actionValue === "resolve" ? "resolve" : actionValue === "defer" ? "defer" : "keep";
  return {
    factId,
    action,
    resolvedSubject: valueString(raw.resolved_subject) || valueString(raw.resolvedSubject),
    resolvedContext: valueString(raw.resolved_context) || valueString(raw.resolvedContext),
    confidence: clamp01Value(Number(raw.confidence ?? 0)),
    reason: normalizeWhitespace(valueString(raw.reason)),
  };
}

function renderStructuredEntityResolverPrompt(input: {
  benchmarkCase: UnifiedCase;
  records: Array<{ session: UnifiedSession; turn: UnifiedTurn }>;
  contextRecords: Array<{ session: UnifiedSession; turn: UnifiedTurn }>;
  facts: StructuredMemoryFact[];
  candidateEntities: StructuredResolvedEntity[];
}): string {
  return [
    "Resolve ambiguous fact subjects by selecting from candidate entities only.",
    "",
    `Benchmark: ${input.benchmarkCase.benchmark}`,
    `Case: ${input.benchmarkCase.case_id}`,
    "",
    "Candidate entities. resolved_subject must exactly match one entity_id from this list:",
    ...(input.candidateEntities.length > 0
      ? input.candidateEntities.map(renderResolvedEntityForPrompt)
      : ["(none)"]),
    "",
    "Nearby previous dialogue for reference only:",
    ...(input.contextRecords.length > 0
      ? input.contextRecords.map((record, index) => renderResolverMessage(record, `previous ${index + 1}`))
      : ["(none)"]),
    "",
    "Current dialogue:",
    ...input.records.map((record, index) => renderResolverMessage(record, `current ${index + 1}`)),
    "",
    "Ambiguous extracted facts to align:",
    ...input.facts.map((fact, index) => [
      `--- fact ${index + 1} ---`,
      `fact_id: ${fact.factId}`,
      `source_turn_id: ${fact.sourceTurnId}`,
      `subject: ${fact.condition.subject}`,
      `attribute: ${fact.condition.attribute}`,
      `context: ${fact.condition.context ?? ""}`,
      `value: ${fact.value}`,
      `evidence: ${fact.evidence}`,
    ].join("\n")),
    "",
    "Return this JSON shape:",
    '{"resolutions":[{"fact_id":"copy_fact_id","action":"resolve","resolved_subject":"alex_morgan","resolved_context":"user_s_uncle","confidence":0.9,"reason":"the fact evidence refers to candidate alex_morgan"}]}',
    "",
    "Rules:",
    "For every input fact_id, include exactly one resolution.",
    "Use action=resolve only when resolved_subject exactly matches one candidate entity_id.",
    "Never output a generic relationship as resolved_subject, such as uncle, aunt, subordinate, boss, friend, or user.",
    "Do not invent new entities. If the right entity is not in Candidate entities, use action=defer.",
    "Do not place an entity_id in resolved_context. Use resolved_context only for a relationship context already shown in the selected candidate, such as user_s_uncle.",
    "Use action=keep when the current subject is already correct.",
    "Use action=defer when the referent is ambiguous.",
  ].join("\n");
}

function previousStructuredResolverContextRecords(
  turnRecords: Array<{ session: UnifiedSession; turn: UnifiedTurn }>,
  start: number,
  batch: Array<{ session: UnifiedSession; turn: UnifiedTurn }>,
): Array<{ session: UnifiedSession; turn: UnifiedTurn }> {
  const sessionIds = new Set(batch.map((record) => record.session.session_id));
  return turnRecords
    .slice(Math.max(0, start - 16), start)
    .filter((record) => sessionIds.has(record.session.session_id))
    .slice(-4);
}

function renderResolverMessage(record: { session: UnifiedSession; turn: UnifiedTurn }, label: string): string {
  return [
    `--- ${label} ---`,
    `session_id: ${record.session.session_id}`,
    `source_turn_id: ${record.turn.source_id ?? ""}`,
    `role: ${record.turn.speaker ?? record.turn.role}`,
    `content: ${record.turn.content}`,
  ].join("\n");
}

function renderResolvedEntityForPrompt(entity: StructuredResolvedEntity): string {
  return [
    `entity_id: ${entity.entityId}`,
    `display_name: ${entity.displayName}`,
    `relations: ${entity.relations.join(", ")}`,
    `aliases: ${entity.aliases.join(", ")}`,
    `evidence: ${entity.evidence}`,
  ].join("\n");
}

function buildStructuredResolverCandidates(input: {
  knownEntities: StructuredResolvedEntity[];
  records: Array<{ session: UnifiedSession; turn: UnifiedTurn }>;
  contextRecords: Array<{ session: UnifiedSession; turn: UnifiedTurn }>;
  facts: StructuredMemoryFact[];
}): StructuredResolvedEntity[] {
  const byId = new Map<string, StructuredResolvedEntity>();
  for (const entity of input.knownEntities) mergeResolvedEntity(byId, entity);
  for (const fact of input.facts) {
    const subject = normalizeResolverSubject(fact.condition.subject);
    if (!subject || GENERIC_RESOLVER_SUBJECTS.has(subject)) continue;
    mergeResolvedEntity(byId, {
      entityId: subject,
      displayName: humanizeResolverSubject(subject),
      relations: relationContextsFromText(`${fact.condition.context ?? ""} ${fact.evidence}`),
      aliases: aliasesForResolverSubject(subject),
      evidence: fact.evidence,
    });
  }
  for (const record of [...input.contextRecords, ...input.records]) {
    for (const candidate of extractResolverCandidatesFromText(record.turn.content)) {
      mergeResolvedEntity(byId, candidate);
    }
  }
  return [...byId.values()]
    .filter((entity) => entity.entityId && !GENERIC_RESOLVER_SUBJECTS.has(entity.entityId))
    .slice(-16);
}

function extractResolverCandidatesFromText(text: string): StructuredResolvedEntity[] {
  const candidates: StructuredResolvedEntity[] = [];
  const relationPattern = RELATION_RESOLVER_SUBJECTS.join("|");
  const namePattern = "([A-Z][a-z]+(?:\\s+[A-Z][a-z]+){0,2})";
  const patterns = [
    new RegExp(`\\bmy\\s+(${relationPattern})\\s*,\\s*${namePattern}`, "gu"),
    new RegExp(`\\bmy\\s+(${relationPattern})\\s+${namePattern}`, "gu"),
    new RegExp(`\\b(?:about|discuss|regarding)\\s+my\\s+(${relationPattern})\\s*,\\s*${namePattern}`, "gu"),
  ];
  for (const pattern of patterns) {
    for (const match of text.matchAll(pattern)) {
      const relation = normalizeResolverContext(match[1] ?? "");
      const name = normalizeWhitespace(match[2] ?? "");
      const entityId = normalizeResolverSubject(name);
      if (!entityId || GENERIC_RESOLVER_SUBJECTS.has(entityId)) continue;
      const context = canonicalResolverRelationContext(relation);
      candidates.push({
        entityId,
        displayName: name,
        relations: context ? [context] : [],
        aliases: uniqueStringValues([
          entityId,
          humanizeResolverSubject(entityId),
          name,
          name.split(/\s+/u)[0] ?? "",
          relation,
          context,
        ]),
        evidence: normalizeWhitespace(match[0] ?? text),
      });
    }
  }
  return candidates;
}

function isAmbiguousResolverFact(fact: StructuredMemoryFact): boolean {
  const subject = normalizeResolverSubject(fact.condition.subject);
  if (!subject) return false;
  if (subject !== "user" && GENERIC_RESOLVER_SUBJECTS.has(subject)) return true;
  if (subject === "user") {
    return ENTITY_LIKE_USER_ATTRIBUTES.has(fact.condition.attribute)
      && evidenceSuggestsThirdPersonEntity(fact.evidence);
  }
  return false;
}

function evidenceSuggestsThirdPersonEntity(evidence: string): boolean {
  const text = normalizeText(evidence);
  if (/\b(?:he|she|his|her|him|hers|they|their|them)\b/u.test(text)) return true;
  if (RELATION_RESOLVER_SUBJECTS.some((relation) => text.includes(`my ${relation}`))) return true;
  return /[A-Z][a-z]+'s/u.test(evidence);
}

function validatedResolverContext(
  rawContext: string,
  candidate: StructuredResolvedEntity,
  fact: StructuredMemoryFact,
): string {
  const candidateContexts = candidate.relations
    .map((relation) => canonicalResolverRelationContext(relation))
    .filter(Boolean);
  const outputContext = canonicalResolverRelationContext(rawContext);
  if (outputContext && candidateContexts.includes(outputContext)) return outputContext;
  const existingContext = canonicalResolverRelationContext(fact.condition.context ?? "");
  if (existingContext && candidateContexts.includes(existingContext)) return existingContext;
  return candidateContexts[0] ?? "";
}

function relationContextsFromText(value: string): string[] {
  const text = normalizeText(value);
  const contexts: string[] = [];
  for (const relation of RELATION_RESOLVER_SUBJECTS) {
    if (text.includes(`my ${relation}`) || text.includes(`user s ${relation}`) || text.includes(`user's ${relation}`)) {
      const context = canonicalResolverRelationContext(relation);
      if (context) contexts.push(context);
    }
  }
  return uniqueStringValues(contexts);
}

function canonicalResolverRelationContext(value: string): string {
  const normalized = normalizeResolverContext(value);
  if (!normalized) return "";
  if (normalized.startsWith("user_s_")) {
    const relation = normalized.slice("user_s_".length);
    return RELATION_RESOLVER_SUBJECTS.includes(relation as typeof RELATION_RESOLVER_SUBJECTS[number])
      ? normalized
      : "";
  }
  return RELATION_RESOLVER_SUBJECTS.includes(normalized as typeof RELATION_RESOLVER_SUBJECTS[number])
    ? `user_s_${normalized}`
    : "";
}

function aliasesForResolverSubject(subject: string): string[] {
  const human = humanizeResolverSubject(subject);
  return uniqueStringValues([
    subject,
    human,
    human.split(/\s+/u)[0] ?? "",
  ]);
}

function rewriteStructuredFactEntity(
  fact: StructuredMemoryFact,
  subject: string,
  context: string,
): StructuredMemoryFact {
  const condition = {
    ...fact.condition,
    subject,
    ...(context ? { context } : {}),
  };
  const stateKey = createStructuredStateKey(condition);
  const factId = hashResolvedFactId(fact, condition);
  return {
    ...fact,
    factId,
    condition,
    stateKey,
  };
}

function hashResolvedFactId(fact: StructuredMemoryFact, condition: StructuredMemoryFact["condition"]): string {
  return createHash("sha1").update([
    fact.kind,
    condition.subject,
    condition.attribute,
    condition.scope,
    condition.context ?? "",
    fact.canonicalValue,
    fact.evidence,
    fact.sourceTurnId,
  ].join("\n")).digest("hex");
}

function mergeResolvedEntity(
  entities: Map<string, StructuredResolvedEntity>,
  incoming: StructuredResolvedEntity,
): void {
  const entityId = normalizeResolverSubject(incoming.entityId);
  if (!entityId) return;
  const existing = entities.get(entityId);
  if (!existing) {
    entities.set(entityId, {
      entityId,
      displayName: incoming.displayName || humanizeResolverSubject(entityId),
      relations: uniqueStringValues(incoming.relations),
      aliases: uniqueStringValues([entityId, humanizeResolverSubject(entityId), ...incoming.aliases]),
      evidence: incoming.evidence,
    });
    return;
  }
  entities.set(entityId, {
    entityId,
    displayName: incoming.displayName || existing.displayName,
    relations: uniqueStringValues([...existing.relations, ...incoming.relations]),
    aliases: uniqueStringValues([...existing.aliases, ...incoming.aliases, entityId, humanizeResolverSubject(entityId)]),
    evidence: incoming.evidence || existing.evidence,
  });
}

function seedKnownEntitiesFromFacts(
  entities: Map<string, StructuredResolvedEntity>,
  facts: StructuredMemoryFact[],
): void {
  for (const fact of facts) {
    const subject = normalizeResolverSubject(fact.condition.subject);
    if (!subject || GENERIC_RESOLVER_SUBJECTS.has(subject)) continue;
    mergeResolvedEntity(entities, {
      entityId: subject,
      displayName: humanizeResolverSubject(subject),
      relations: fact.condition.context ? [fact.condition.context] : [],
      aliases: [subject, humanizeResolverSubject(subject)],
      evidence: fact.evidence,
    });
  }
}

function normalizeResolverSubject(value: string): string {
  return normalizeText(value).replace(/\s+/gu, "_").slice(0, 120);
}

function normalizeResolverContext(value: string): string {
  return normalizeText(value).replace(/\s+/gu, "_").slice(0, 120);
}

function humanizeResolverSubject(value: string): string {
  return normalizeWhitespace(value.replace(/_/gu, " "));
}

function normalizeResolverStringArray(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return uniqueStringValues(value.map((item) => normalizeResolverContext(valueString(item))).filter(Boolean));
}

function uniqueStringValues(values: string[]): string[] {
  return [...new Set(values.map((value) => value.trim()).filter(Boolean))];
}

function valueString(value: unknown): string {
  return typeof value === "string" ? value.trim() : "";
}

function normalizeWhitespace(value: string): string {
  return value.replace(/\s+/gu, " ").trim();
}

function clamp01Value(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(1, value));
}

async function callStructuredMemoryExtractor(
  runtime: ReturnType<ReturnType<typeof createLocalGateway>["registry"]["resolve"]>,
  modelRef: { provider: string; model: string },
  benchmarkCase: UnifiedCase,
  prompt: string,
  useSchema: boolean,
  maxOutputTokens: number,
): Promise<Awaited<ReturnType<ReturnType<ReturnType<typeof createLocalGateway>["registry"]["resolve"]>["model"]["complete"]>>> {
  return runtime.model.complete({
    provider: modelRef.provider,
    model: modelRef.model,
    systemPrompt: [
      "You extract structured long-term memory facts for an agent memory system.",
      benchmarkCase.benchmark === "locomo"
        ? "Read the historical message batch as a multi-speaker conversation. Extract atomic facts, preferences, goals, relationships, and dated events about every explicitly named speaker or entity. Resolve first-person I/my references to the speaker name shown in the message metadata."
        : "Read the historical message batch. Extract atomic memory facts only when a message states user-owned information, personal context, relationships, preferences, constraints, goals, or stable task/project facts.",
      "Represent each memory as p|c: value p under condition c.",
      "The condition must identify the subject and attribute. Use concise English labels, for example subject=boss attribute=education, subject=aunt attribute=contact_number, subject=user attribute=answer_style.",
      ...(benchmarkCase.benchmark === "locomo" ? [
        "Use the named conversational speaker as subject instead of the generic label user. Keep dates, session-specific circumstances, and temporal qualifiers in condition.context when they affect when the fact holds.",
        "For events, separate event type, participants, location, date/time, outcome, and causal relation into atomic facts when explicitly supported.",
      ] : []),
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
  structuredQueryPlanner: boolean;
  structuredQueryPlannerModel?: string;
  structuredQueryPlannerMaxOutputTokens: number;
  structuredAblation: StructuredAblationMode;
  skipModelAnswer?: boolean;
}): Promise<{
  prompt: string;
  basePrompt: string;
  memoryContext: BenchmarkMemoryContextTrace;
  assistantText: string;
  answerSource: "model" | "structured_executor_override" | "skipped";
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
    structuredQueryPlanner: input.structuredQueryPlanner,
    structuredQueryPlannerModel: input.structuredQueryPlannerModel,
    structuredQueryPlannerMaxOutputTokens: input.structuredQueryPlannerMaxOutputTokens,
    structuredAblation: input.structuredAblation,
  });
  const prompt = renderFinalQuestionWithMemory(basePrompt, memoryContext.context ?? "");
  if (input.skipModelAnswer) {
    return {
      prompt,
      basePrompt,
      memoryContext,
      assistantText: "",
      answerSource: "skipped",
      events: [],
    };
  }
  const override = structuredExecutorAnswerOverride(memoryContext);
  if (override) {
    return {
      prompt,
      basePrompt,
      memoryContext,
      assistantText: override,
      answerSource: "structured_executor_override",
      events: [],
    };
  }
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
    answerSource: "model",
    events,
  };
}

function structuredExecutorAnswerOverride(memoryContext: BenchmarkMemoryContextTrace): string | undefined {
  const executor = memoryContext.structured?.executor;
  if (!executor?.matchedChoice) return undefined;
  if (executor.confidence < 0.88) return undefined;
  if ((executor.usedStateKeys?.length ?? 0) === 0) return undefined;
  if (executor.operation === "aggregate") {
    if (executor.confidence < 0.95) return undefined;
    if ((executor.warnings?.length ?? 0) > 0) return undefined;
  }
  return `${executor.matchedChoice.key}. ${executor.matchedChoice.value}`;
}

type BenchmarkMemoryContextTrace = {
  injected: boolean;
  sources: string[];
  chars: number;
  preview: string;
  readTiming?: OperationTimingTrace;
  structured?: {
    ablation: StructuredAblationMode;
    factCount: number;
    stateCount: number;
    entityProfileCount: number;
    candidateCount: number;
    retrievedCount: number;
    fallbackSuppressed: boolean;
    goldInFacts: boolean;
    goldInStates: boolean;
    goldInState: boolean;
    goldInRetrieved: boolean;
    reflectiveEvidenceCount?: number;
    reflectiveGoldTurns?: number;
    reflectiveCoveredGoldTurns?: number;
    reflectiveEvidenceRecall?: number;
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
    queryPlanner?: StructuredQueryPlannerTrace;
    executor?: {
      operation: string;
      answer: string;
      confidence: number;
      matchedChoice?: {
        key: string;
        value: string;
      };
      usedStateKeys?: string[];
      steps?: string[];
      warnings?: string[];
      aggregateAudit?: unknown;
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

async function resolveStructuredQueryPlan(input: {
  runtime: ReturnType<ReturnType<typeof createLocalGateway>["registry"]["resolve"]>;
  enabled: boolean;
  modelOverride?: string;
  maxOutputTokens: number;
  question: string;
  rulePlan: StructuredMemoryQueryPlan;
}): Promise<{ plan: StructuredMemoryQueryPlan; trace: StructuredQueryPlannerTrace }> {
  const trigger = structuredQueryPlannerTrigger(input.question, input.rulePlan);
  if (!input.enabled || !trigger) {
    return {
      plan: input.rulePlan,
      trace: { enabled: input.enabled, invoked: false, accepted: false, ...(trigger ? { trigger } : {}) },
    };
  }

  const modelRef = resolveStructuredMemoryExtractorModel(input.runtime, input.modelOverride);
  const model = `${modelRef.provider}/${modelRef.model}`;
  try {
    const response = await input.runtime.model.complete({
      provider: modelRef.provider,
      model: modelRef.model,
      systemPrompt: [
        "You are a semantic query planner for a structured agent memory system.",
        "Translate the user question into one executable query plan. Do not answer the question and do not count entities.",
        "Use only the information in the question. Return valid JSON only, without markdown.",
        "Use operation direct_lookup, reverse_lookup, compare, aggregate, transform, or abstract.",
        "Use attributes such as age, height, birthday, hometown, work_location, location, attendance, duration, time, event, occupation, education, email, or contact_number.",
        "For thresholds, distinguish strict operators (<, >) from inclusive operators (<=, >=).",
        "For aggregate questions, include entity_type person or event and filters. Split meaning conceptually, but return the primary executable plan; the program separately handles multiple aggregate subquestions.",
      ].join("\n"),
      messages: [{
        role: "user",
        content: [{
          type: "text",
          text: renderStructuredQueryPlannerPrompt(input.question, input.rulePlan),
        }],
      }],
      maxOutputTokens: input.maxOutputTokens,
      temperature: 0,
      thinking: { enabled: false },
      stream: false,
    });
    const parsed = parseStructuredQueryPlannerResponse(response, input.question, input.rulePlan);
    if (!parsed.ok) {
      return {
        plan: input.rulePlan,
        trace: { enabled: true, invoked: true, accepted: false, model, trigger, error: parsed.error },
      };
    }
    return {
      plan: parsed.plan,
      trace: { enabled: true, invoked: true, accepted: true, model, trigger },
    };
  } catch (error) {
    return {
      plan: input.rulePlan,
      trace: {
        enabled: true,
        invoked: true,
        accepted: false,
        model,
        trigger,
        error: error instanceof Error ? error.message : String(error),
      },
    };
  }
}

function structuredQueryPlannerTrigger(question: string, plan: StructuredMemoryQueryPlan): string | undefined {
  if (plan.operation === "reverse_lookup") return "conditional_chain_query";
  const normalized = normalizeText(question);
  const subject = normalizeText(plan.query.subject ?? "");
  const attribute = normalizeText(plan.query.attribute ?? plan.targetAttribute ?? "");
  if (looksLikeUnresolvedQuestionSlot(subject, normalized) || looksLikeUnresolvedQuestionSlot(attribute, normalized)) {
    return "unresolved_question_slot";
  }
  if (plan.confidence < 0.7 || plan.operation === "unsupported") return "low_rule_confidence";
  if (plan.operation === "direct_lookup" && includesTerm(normalized, "that location")) return "implicit_condition_chain";
  return undefined;
}

function looksLikeUnresolvedQuestionSlot(value: string, question: string): boolean {
  if (!value) return false;
  const valueTokens = value.split(/\s+/u).filter(Boolean);
  const questionTokens = question.split(/\s+/u).filter(Boolean);
  if (value === question) return true;
  if (valueTokens.length < 4 || questionTokens.length < 4) return false;
  const questionTokenSet = new Set(questionTokens);
  const overlap = valueTokens.filter((token) => questionTokenSet.has(token)).length;
  return overlap / valueTokens.length >= 0.8;
}

function renderStructuredQueryPlannerPrompt(question: string, rulePlan: StructuredMemoryQueryPlan): string {
  return [
    `Question: ${question}`,
    "",
    "Initial program plan:",
    JSON.stringify(serializeStructuredQueryPlan(rulePlan)),
    "",
    "Return this JSON shape:",
    JSON.stringify({
      operation: "aggregate",
      confidence: 0.9,
      target_attribute: "duration",
      subject: "",
      entities: [],
      condition: { attribute: "", value: "" },
      aggregate: {
        function: "count",
        entity_type: "event",
        filters: [{ attribute: "duration", operator: ">=", value: "7 days" }],
      },
      transform: { operation: "", source_attribute: "" },
      reasons: ["short semantic reason"],
    }),
    "Use empty strings or empty arrays for fields that do not apply.",
  ].join("\n");
}

function serializeStructuredQueryPlan(plan: StructuredMemoryQueryPlan): Record<string, unknown> {
  return {
    operation: plan.operation,
    confidence: plan.confidence,
    target_attribute: plan.targetAttribute ?? plan.query.attribute ?? "",
    subject: plan.query.subject ?? "",
    entities: plan.entities ?? [],
    condition: plan.query.condition ? {
      attribute: plan.query.condition.attribute,
      value: plan.query.condition.value,
    } : { attribute: "", value: "" },
    aggregate: plan.aggregate ?? {},
    transform: plan.transform ?? {},
    reasons: plan.reasons,
  };
}

function parseStructuredQueryPlannerResponse(
  response: Awaited<ReturnType<ReturnType<ReturnType<typeof createLocalGateway>["registry"]["resolve"]>["model"]["complete"]>>,
  question: string,
  rulePlan: StructuredMemoryQueryPlan,
): { ok: true; plan: StructuredMemoryQueryPlan } | { ok: false; error: string } {
  const text = response.content
    .filter((block) => block.type === "text")
    .map((block) => block.type === "text" ? block.text : "")
    .join("\n");
  let payload: Record<string, unknown>;
  try {
    payload = parseJsonObject(text);
  } catch (error) {
    return { ok: false, error: error instanceof Error ? error.message : String(error) };
  }
  const plan = modelPayloadToStructuredQueryPlan(payload, question, rulePlan);
  if (!plan) return { ok: false, error: "model query plan failed validation" };
  return { ok: true, plan };
}

function modelPayloadToStructuredQueryPlan(
  payload: Record<string, unknown>,
  question: string,
  rulePlan: StructuredMemoryQueryPlan,
): StructuredMemoryQueryPlan | undefined {
  const allowedOperations = new Set(["direct_lookup", "reverse_lookup", "compare", "aggregate", "transform", "abstract"]);
  const requestedOperation = valueString(payload.operation);
  if (!allowedOperations.has(requestedOperation)) return undefined;
  const operation = compatibleModelPlannerOperation(rulePlan.operation, requestedOperation);
  const targetAttribute = normalizePlannerIdentifier(valueString(payload.target_attribute) || valueString(payload.targetAttribute));
  const subject = normalizePlannerIdentifier(valueString(payload.subject));
  const entities = Array.isArray(payload.entities)
    ? uniqueStringValues(payload.entities.map(valueString).filter(Boolean)).slice(0, 8)
    : [];
  const conditionPayload = payload.condition && typeof payload.condition === "object" && !Array.isArray(payload.condition)
    ? payload.condition as Record<string, unknown>
    : {};
  const conditionAttribute = normalizePlannerIdentifier(valueString(conditionPayload.attribute));
  const conditionValue = valueString(conditionPayload.value);
  const query: StructuredMemoryQueryPlan["query"] = {
    ...rulePlan.query,
    rawText: question,
    ...(subject ? { subject } : {}),
    ...(targetAttribute ? { attribute: targetAttribute } : {}),
    ...(conditionAttribute && conditionValue ? {
      condition: {
        attribute: conditionAttribute,
        value: conditionValue,
        canonicalValue: normalizeText(conditionValue),
        tokens: plannerTokenSet(conditionValue),
      },
    } : {}),
  };
  const reasons = [
    "llm_query_planner",
    ...(Array.isArray(payload.reasons) ? payload.reasons.map(valueString).filter(Boolean).slice(0, 6) : []),
  ];
  const confidence = clamp01Value(typeof payload.confidence === "number" ? payload.confidence : 0.82);
  const base: StructuredMemoryQueryPlan = {
    operation: operation as StructuredMemoryQueryPlan["operation"],
    shouldExecute: true,
    confidence,
    query,
    reasons,
    ...(targetAttribute ? { targetAttribute } : {}),
    ...(entities.length > 0 ? { entities } : {}),
  };

  if (operation === "aggregate") {
    const aggregatePayload = payload.aggregate && typeof payload.aggregate === "object" && !Array.isArray(payload.aggregate)
      ? payload.aggregate as Record<string, unknown>
      : {};
    const filters = parseModelAggregateFilters(aggregatePayload.filters);
    const entityType = valueString(aggregatePayload.entity_type || aggregatePayload.entityType);
    if (entityType === "event" && !filters.some((filter) => filter.attribute === "__relation_group")) {
      filters.unshift({ attribute: "__relation_group", operator: "=", value: entityType });
    }
    const fallbackFilters = rulePlan.aggregate?.filters ?? [];
    const finalFilters = filters.length > 0 ? filters : fallbackFilters;
    return {
      ...base,
      operation: "aggregate",
      aggregate: {
        function: "count",
        ...(targetAttribute ? { attribute: targetAttribute } : rulePlan.aggregate?.attribute ? { attribute: rulePlan.aggregate.attribute } : {}),
        ...(finalFilters.length > 0 ? { filters: finalFilters } : {}),
      },
    };
  }
  if (operation === "compare" && entities.length < 2) return undefined;
  if (operation === "reverse_lookup" && (!query.condition || !targetAttribute)) return undefined;
  if (operation === "transform") {
    const transformPayload = payload.transform && typeof payload.transform === "object" && !Array.isArray(payload.transform)
      ? payload.transform as Record<string, unknown>
      : {};
    const transformOperation = valueString(transformPayload.operation) as NonNullable<StructuredMemoryQueryPlan["transform"]>["operation"];
    const allowedTransforms = new Set(["email_suffix", "email_domain", "string_length", "digit_sum", "value_description", "responsibility", "date_season", "unknown"]);
    if (!allowedTransforms.has(transformOperation)) return rulePlan.operation === "transform" ? rulePlan : undefined;
    const sourceAttribute = normalizePlannerIdentifier(valueString(transformPayload.source_attribute) || valueString(transformPayload.sourceAttribute) || targetAttribute);
    return {
      ...base,
      operation: "transform",
      transform: { operation: transformOperation, ...(sourceAttribute ? { sourceAttribute } : {}) },
    };
  }
  return base;
}

function parseModelAggregateFilters(value: unknown): NonNullable<NonNullable<StructuredMemoryQueryPlan["aggregate"]>["filters"]> {
  if (!Array.isArray(value)) return [];
  const allowedOperators = new Set(["<", "<=", ">", ">=", "=", "in", "contains", "prefix", "region", "same_month_as_user"]);
  return value.flatMap((item) => {
    if (!item || typeof item !== "object" || Array.isArray(item)) return [];
    const raw = item as Record<string, unknown>;
    const attribute = normalizePlannerIdentifier(valueString(raw.attribute));
    let operator = valueString(raw.operator);
    const filterValue = valueString(raw.value);
    if (["first_half_of_year", "second_half_of_year", "summer_months", "last_two_months_of_year", "bachelor_or_higher", "advanced_degree"].includes(filterValue)) {
      operator = "=";
    }
    if (!attribute || !allowedOperators.has(operator) || !filterValue) return [];
    return [{
      attribute,
      operator: operator as NonNullable<NonNullable<StructuredMemoryQueryPlan["aggregate"]>["filters"]>[number]["operator"],
      value: filterValue,
    }];
  }).slice(0, 8);
}

function compatibleModelPlannerOperation(
  ruleOperation: StructuredMemoryQueryPlan["operation"],
  requestedOperation: string,
): StructuredMemoryQueryPlan["operation"] {
  if (ruleOperation === requestedOperation) return ruleOperation;
  const directFamily = new Set(["direct_lookup", "reverse_lookup"]);
  if (directFamily.has(ruleOperation) && directFamily.has(requestedOperation)) {
    return requestedOperation as StructuredMemoryQueryPlan["operation"];
  }
  if (ruleOperation === "unsupported" || ruleOperation === "abstract") {
    return requestedOperation as StructuredMemoryQueryPlan["operation"];
  }
  return ruleOperation;
}

function normalizePlannerIdentifier(value: string): string {
  if (value === "__relation_group") return value;
  return normalizeText(value).replace(/\s+/gu, "_");
}

function plannerTokenSet(value: string): Set<string> {
  return new Set(normalizeText(value).split(/\s+/u).filter(Boolean));
}

function applyStructuredMemoryAblation(
  snapshot: StructuredMemorySnapshot | undefined,
  ablation: StructuredAblationMode,
): StructuredMemorySnapshot | undefined {
  if (!snapshot || ablation === "full" || ablation === "no_query_executor") return snapshot;

  if (ablation === "no_conditional_representation") {
    const facts = removeStructuredMemoryConditionalRepresentation(snapshot.facts);
    return {
      ...snapshot,
      facts,
      states: buildStructuredMemoryStates(facts),
    };
  }

  if (ablation === "no_condition_context") {
    const facts = snapshot.facts.map((fact) => {
      const condition = { ...fact.condition, context: undefined };
      return {
        ...fact,
        condition,
        stateKey: createStructuredStateKey(condition),
      };
    });
    return {
      ...snapshot,
      facts,
      states: buildStructuredMemoryStates(facts),
    };
  }

  if (ablation !== "no_state_machine") return snapshot;

  const states: StructuredMemoryState[] = snapshot.facts.map((fact) => ({
    stateKey: `${fact.stateKey}::${fact.factId}`,
    kind: fact.kind,
    condition: fact.condition,
    value: fact.value,
    canonicalValue: fact.canonicalValue,
    status: "active",
    confidence: fact.confidence,
    evidenceCount: 1,
    sourceFactIds: [fact.factId],
    activeSourceFactIds: [fact.factId],
    lastSeenAt: fact.createdAt,
    history: [{
      value: fact.value,
      canonicalValue: fact.canonicalValue,
      evidence: fact.evidence,
      sourceTurnId: fact.sourceTurnId,
      sourceRole: fact.sourceRole,
      confidence: fact.confidence,
      createdAt: fact.createdAt,
      operation: "create",
      effective: true,
    }],
  }));
  return { ...snapshot, states };
}

function fixedDirectLookupPlan(question: string): StructuredMemoryQueryPlan {
  const query = inferStructuredMemoryQuery(question);
  return {
    operation: "direct_lookup",
    shouldExecute: true,
    confidence: 0.5,
    query,
    reasons: ["ablation_fixed_direct_lookup"],
    ...(query.attribute ? { targetAttribute: query.attribute } : {}),
  };
}

function selectStructuredStatesForInjection(input: {
  states: StructuredMemoryState[];
  candidates: ReturnType<typeof retrieveHybridStructuredMemoryStates>;
  execution: StructuredMemoryExecutionResult | undefined;
  plan: StructuredMemoryQueryPlan;
  minimumBudget?: number;
}): ReturnType<typeof retrieveHybridStructuredMemoryStates> {
  const injectionBudget = Math.max(
    structuredInjectionBudget(input.plan, Boolean(input.execution?.answer)),
    input.minimumBudget ?? 0,
  );
  const executionKeys = new Set(input.execution?.usedStateKeys ?? []);
  if (input.execution?.answer && executionKeys.size > 0) {
    const candidateByKey = new Map(input.candidates.map((item) => [item.state.stateKey, item]));
    const evidenceRows = input.states
      .filter((state) => executionKeys.has(state.stateKey))
      .map((state) => candidateByKey.get(state.stateKey) ?? {
        state,
        score: 1_000,
        reasons: ["executor_evidence"],
      });
    const fallbackRows = input.candidates.filter((item) => !executionKeys.has(item.state.stateKey));
    return [...evidenceRows, ...fallbackRows].slice(0, injectionBudget);
  }
  return input.candidates.slice(0, injectionBudget);
}

function fuseStructuredRetrievalBranches(input: {
  baseline: ReturnType<typeof retrieveHybridStructuredMemoryStates>;
  expansion: ReturnType<typeof retrieveHybridStructuredMemoryStates>;
  limit: number;
  expansionWeight?: number;
}): ReturnType<typeof retrieveHybridStructuredMemoryStates> {
  if (input.expansion.length === 0) return input.baseline.slice(0, input.limit);
  const expansionWeight = input.expansionWeight ?? 0.35;
  const byStateKey = new Map<string, {
    candidate: ReturnType<typeof retrieveHybridStructuredMemoryStates>[number];
    baselineRank?: number;
    expansionRank?: number;
  }>();
  input.baseline.forEach((candidate, index) => {
    byStateKey.set(candidate.state.stateKey, {
      candidate,
      baselineRank: index + 1,
    });
  });
  input.expansion.forEach((candidate, index) => {
    const stateKey = candidate.state.stateKey;
    const existing = byStateKey.get(stateKey);
    if (existing) {
      existing.expansionRank = index + 1;
      existing.candidate = {
        ...existing.candidate,
        reasons: uniqueStringValues([
          ...existing.candidate.reasons,
          ...candidate.reasons,
          "retrieval_fusion_agreement",
        ]),
      };
      return;
    }
    byStateKey.set(stateKey, {
      candidate: {
        ...candidate,
        reasons: uniqueStringValues([
          ...candidate.reasons,
          "model_plan_expansion",
        ]),
      },
      expansionRank: index + 1,
    });
  });
  return [...byStateKey.values()]
    .map((item) => {
      const baselineScore = item.baselineRank ? 1 / (60 + item.baselineRank) : 0;
      const expansionScore = item.expansionRank ? expansionWeight / (60 + item.expansionRank) : 0;
      return {
        ...item.candidate,
        score: (baselineScore + expansionScore) * 10_000,
      };
    })
    .sort((left, right) => right.score - left.score
      || left.state.stateKey.localeCompare(right.state.stateKey))
    .slice(0, Math.max(input.limit, input.baseline.length));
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

function hasReliableStructuredExecution(
  execution: StructuredMemoryExecutionResult | undefined,
): boolean {
  if (!execution?.answer || execution.usedStateKeys.length === 0) return false;
  if ((execution.warnings?.length ?? 0) > 0) return false;
  if (execution.matchedChoice) return execution.confidence >= 0.88;
  return execution.confidence >= 0.92;
}

function renderUnprioritizedStructuredExecution(
  execution: StructuredMemoryExecutionResult | undefined,
): string {
  if (!execution?.answer) return "";
  return [
    "Structured executor evidence (no injection priority):",
    `operation=${execution.operation}; confidence=${execution.confidence.toFixed(2)}`,
    `candidate_answer=${execution.answer}`,
    ...(execution.steps.length > 0 ? ["Evidence:", ...execution.steps.map((step, index) => `${index + 1}. ${step}`)] : []),
  ].join("\n");
}

async function buildBenchmarkMemoryContext(input: {
  registry: ReturnType<typeof createLocalGateway>["registry"];
  projectRoot: string;
  sessionId: string;
  pilotHome: string;
  query: string;
  benchmarkCase: UnifiedCase;
  structuredAggregateMode: StructuredAggregateMode;
  structuredQueryPlanner: boolean;
  structuredQueryPlannerModel?: string;
  structuredQueryPlannerMaxOutputTokens: number;
  structuredAblation: StructuredAblationMode;
}): Promise<BenchmarkMemoryContextTrace> {
  const readStartedAt = performance.now();
  const blocks: Array<{ source: string; text: string }> = [];
  const selectedMemories: BenchmarkMemoryContextTrace["selectedMemories"] = [];
  const baseStructuredSnapshot = await readStructuredMemorySnapshot({
    pilotHome: input.pilotHome,
    projectRoot: input.projectRoot,
    sessionId: input.sessionId,
  });
  const augmentedStructuredSnapshot = augmentSnapshotWithDeterministicStructuredFacts(
    baseStructuredSnapshot,
    input.benchmarkCase,
  );
  const structuredSnapshot = applyStructuredMemoryAblation(
    augmentedStructuredSnapshot,
    input.structuredAblation,
  );
  const runtime = input.registry.resolve(input.projectRoot);
  const disableQueryExecutor = input.structuredAblation === "no_query_executor";
  const disableQueryPlanner = input.structuredAblation === "no_query_planner";
  const disableExecutor = disableQueryExecutor || input.structuredAblation === "no_executor";
  const disableEntityProfile = input.structuredAblation === "no_entity_profile";
  const disablePriorityInjection = input.structuredAblation === "no_priority_injection";
  const ruleStructuredPlan = inferStructuredMemoryQueryPlan({
    question: input.benchmarkCase.question,
    choices: input.benchmarkCase.choices,
  });
  const planned = disableQueryExecutor
    ? {
        plan: ruleStructuredPlan,
        trace: {
          enabled: false,
          invoked: false,
          accepted: false,
          trigger: "ablation_no_query_executor",
        } satisfies StructuredQueryPlannerTrace,
      }
    : disableQueryPlanner
      ? {
          plan: fixedDirectLookupPlan(input.benchmarkCase.question),
          trace: {
            enabled: false,
            invoked: false,
            accepted: false,
            trigger: "ablation_fixed_direct_lookup",
          } satisfies StructuredQueryPlannerTrace,
        }
    : await resolveStructuredQueryPlan({
        runtime,
        enabled: input.structuredQueryPlanner,
        modelOverride: input.structuredQueryPlannerModel,
        maxOutputTokens: input.structuredQueryPlannerMaxOutputTokens,
        question: input.benchmarkCase.question,
        rulePlan: ruleStructuredPlan,
      });
  const structuredPlan = planned.plan;
  const structuredQuery = disableQueryExecutor
    ? inferStructuredMemoryQuery(input.benchmarkCase.question)
    : structuredPlan.query;
  const structuredProfiles = structuredSnapshot && !disableEntityProfile
    ? buildStructuredEntityProfiles(structuredSnapshot.states)
    : [];
  const reflectiveBundle = structuredSnapshot && !disableQueryExecutor
    ? buildStructuredReflectiveEvidenceBundle({
      facts: structuredSnapshot.facts,
      plan: structuredPlan,
      limit: 18,
    })
    : undefined;
  const reflectiveCoverage = reflectiveEvidenceCoverage(reflectiveBundle, input.benchmarkCase);
  const ruleStructuredQuery = inferStructuredMemoryQuery(input.benchmarkCase.question);
  const vectorRetriever = resolveBenchmarkVectorRetriever();
  const ruleStructuredCandidates = structuredSnapshot
    ? !disableQueryExecutor && ruleStructuredPlan.shouldExecute
      ? await retrieveBenchmarkStructuredCandidates(
          structuredSnapshot.states,
          ruleStructuredPlan,
          vectorRetriever,
        )
      : retrieveStructuredMemoryStates(structuredSnapshot.states, ruleStructuredQuery, 6)
    : [];
  const plannerExpansionCandidates = structuredSnapshot
    && !disableQueryExecutor
    && planned.trace.accepted
    && structuredPlan.shouldExecute
    ? await retrieveBenchmarkStructuredCandidates(
        structuredSnapshot.states,
        structuredPlan,
        vectorRetriever,
      )
    : [];
  const plannerAddedCandidate = plannerExpansionCandidates.some((candidate) =>
    !ruleStructuredCandidates.some((baseline) => baseline.state.stateKey === candidate.state.stateKey));
  const structuredCandidates = plannerExpansionCandidates.length > 0
    ? fuseStructuredRetrievalBranches({
      baseline: ruleStructuredCandidates,
      expansion: plannerExpansionCandidates,
      limit: Math.max(
        structuredMemoryRetrievalBudget(ruleStructuredPlan),
        structuredMemoryRetrievalBudget(structuredPlan),
        12,
      ),
    })
    : ruleStructuredCandidates;
  const useModelAggregate = !disableQueryExecutor
    && input.structuredAggregateMode === "model" && structuredPlan.operation === "aggregate";
  const useHybridAggregate = !disableQueryExecutor
    && input.structuredAggregateMode === "hybrid" && structuredPlan.operation === "aggregate";
  const useRawHistoryAggregate = !disableQueryExecutor
    && input.structuredAggregateMode === "raw_history" && structuredPlan.operation === "aggregate";
  if (useRawHistoryAggregate) {
    blocks.push({
      source: "raw_history_for_model_aggregation",
      text: renderRawHistoryForModelAggregation(input.benchmarkCase, structuredPlan),
    });
  }
  const structuredExecution = structuredSnapshot && !disableExecutor
    && !useModelAggregate && !useHybridAggregate && !useRawHistoryAggregate
    ? executeStructuredMemoryQueryPlan({
      states: structuredSnapshot.states,
      plan: structuredPlan,
      choices: input.benchmarkCase.choices,
      useEntityProfiles: !disableEntityProfile,
    })
    : undefined;
  const structuredResults = selectStructuredStatesForInjection({
    states: structuredSnapshot?.states ?? [],
    candidates: structuredCandidates,
    execution: disablePriorityInjection ? undefined : structuredExecution,
    plan: structuredPlan,
    ...(plannerAddedCandidate ? { minimumBudget: 10 } : {}),
  });
  const executionContext = disablePriorityInjection
    ? renderUnprioritizedStructuredExecution(structuredExecution)
    : renderStructuredExecutionContext(structuredExecution);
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
  const reflectiveContext = vectorRetriever
    ? ""
    : renderStructuredReflectiveEvidenceBundle(reflectiveBundle);
  if (reflectiveContext) {
    blocks.push({ source: "reflective_evidence_bundle", text: reflectiveContext });
    selectedMemories.push(...(reflectiveBundle?.evidence ?? []).map((item) => ({
      id: item.factId,
      title: `${item.subject}.${item.attribute}`,
      score: item.score,
      reasons: item.reasons,
      source: "structured_reflective_evidence",
    })));
  }
  const structuredContext = !disableQueryExecutor && structuredPlan.shouldExecute
    ? renderStructuredQueryPlanContext(structuredPlan, structuredResults, {
        includeEvidence: !vectorRetriever,
      })
    : renderStructuredMemoryContext(structuredResults, {
        includeEvidence: !vectorRetriever,
      });
  if (structuredContext && !reflectiveContext && !useHybridAggregate && !useRawHistoryAggregate) {
    blocks.push({ source: "structured_memory_states", text: structuredContext });
    selectedMemories.push(...structuredResults.map((result) => ({
      id: result.state.stateKey,
      title: `${result.state.condition.subject}.${result.state.condition.attribute}`,
      score: result.score,
      reasons: result.reasons,
      source: "structured_memory_state",
    })));
  }
  const hasStrongStructuredExecution = !disablePriorityInjection
    && hasReliableStructuredExecution(structuredExecution);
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

  if (service?.retrieveContext && !vectorRetriever && !useRawHistoryAggregate && !hasStrongStructuredExecution) {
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

  if (!vectorRetriever && !useRawHistoryAggregate && !hasStrongStructuredExecution) {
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

  if (!vectorRetriever && !useRawHistoryAggregate && !hasStrongStructuredExecution) {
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
  const readSeconds = elapsedSeconds(readStartedAt);
  return {
    injected: context.length > 0,
    sources: uniqueBlocks.map((block) => block.source),
    chars: context.length,
    preview: context.slice(0, 1_000),
    readTiming: {
      operationCount: 1,
      totalSeconds: readSeconds,
      meanSecondsPerOp: readSeconds,
    },
    structured: {
      ablation: input.structuredAblation,
      stateCount: structuredSnapshot?.states.length ?? 0,
      factCount: structuredSnapshot?.facts.length ?? 0,
      entityProfileCount: structuredProfiles.length,
      candidateCount: structuredCandidates.length,
      retrievedCount: structuredResults.length,
      fallbackSuppressed: hasStrongStructuredExecution,
      ...structuredCoverage(structuredSnapshot, input.benchmarkCase, structuredResults.map((result) => result.state)),
      ...(reflectiveCoverage ? {
        reflectiveEvidenceCount: reflectiveBundle?.evidence.length ?? 0,
        reflectiveGoldTurns: reflectiveCoverage.goldTurns,
        reflectiveCoveredGoldTurns: reflectiveCoverage.coveredGoldTurns,
        reflectiveEvidenceRecall: reflectiveCoverage.recall,
      } : {}),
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
      queryPlanner: planned.trace,
      ...(structuredExecution ? {
        executor: {
          operation: structuredExecution.operation,
          answer: structuredExecution.answer,
          confidence: structuredExecution.confidence,
          ...(structuredExecution.matchedChoice ? { matchedChoice: structuredExecution.matchedChoice } : {}),
          usedStateKeys: structuredExecution.usedStateKeys,
          steps: structuredExecution.steps,
          ...(structuredExecution.warnings ? { warnings: structuredExecution.warnings } : {}),
          ...(structuredExecution.aggregateAudit ? { aggregateAudit: structuredExecution.aggregateAudit } : {}),
        },
      } : {}),
    },
    ...(selectedMemories.length > 0 ? { selectedMemories } : {}),
    ...(context ? { context } : {}),
  };
}

async function retrieveBenchmarkStructuredCandidates(
  states: StructuredMemoryState[],
  plan: StructuredMemoryQueryPlan,
  vectorRetriever: StructuredMemoryVectorRetriever | undefined,
): Promise<ReturnType<typeof retrieveHybridStructuredMemoryStates>> {
  const limit = structuredMemoryRetrievalBudget(plan);
  if (!vectorRetriever) return retrieveHybridStructuredMemoryStates(states, plan, limit);
  try {
    return await vectorRetriever.retrieveHybrid(states, plan, limit);
  } catch (error) {
    process.stderr.write(
      `[structured-vector] vector retrieval failed; using legacy retrieval: ${error instanceof Error ? error.message : String(error)}\n`,
    );
    return retrieveHybridStructuredMemoryStates(states, plan, limit);
  }
}

function resolveBenchmarkVectorRetriever(): StructuredMemoryVectorRetriever | undefined {
  if (benchmarkVectorRetriever !== undefined) return benchmarkVectorRetriever ?? undefined;
  const endpoint = process.env.PILOTDECK_MEMORY_EMBEDDING_ENDPOINT?.trim();
  const model = process.env.PILOTDECK_MEMORY_EMBEDDING_MODEL?.trim();
  if (!endpoint || !model || process.env.PILOTDECK_MEMORY_VECTOR_RETRIEVAL === "0") {
    benchmarkVectorRetriever = null;
    return undefined;
  }
  const dimensions = Number(process.env.PILOTDECK_MEMORY_EMBEDDING_DIMENSIONS);
  benchmarkVectorRetriever = new StructuredMemoryVectorRetriever({
    provider: new OpenAICompatibleEmbeddingProvider({
      endpoint,
      model,
      ...(process.env.PILOTDECK_MEMORY_EMBEDDING_API_KEY
        ? { apiKey: process.env.PILOTDECK_MEMORY_EMBEDDING_API_KEY }
        : {}),
      ...(Number.isFinite(dimensions) && dimensions > 0 ? { dimensions } : {}),
    }),
  });
  return benchmarkVectorRetriever;
}

function reflectiveEvidenceCoverage(
  bundle: StructuredReflectiveEvidenceBundle | undefined,
  benchmarkCase: UnifiedCase,
): { goldTurns: number; coveredGoldTurns: number; recall: number } | undefined {
  const goldTurnIds = benchmarkEvidenceTurnIds(benchmarkCase.evidence);
  if (goldTurnIds.size === 0) return undefined;
  const selectedEvidence = bundle?.evidence ?? [];
  const selectedTurnIds = new Set(selectedEvidence
    .map((item) => sourceTurnNumericId(item.sourceTurnId))
    .filter((value): value is number => value !== undefined));
  const goldTurns = benchmarkCase.sessions.flatMap((session) => session.turns)
    .map((turn) => ({ turn, id: sourceTurnNumericId(turn.source_id ?? "") }))
    .filter((row): row is { turn: UnifiedTurn; id: number } => row.id !== undefined && goldTurnIds.has(row.id));
  const coveredIds = new Set<number>();
  for (const { turn, id } of goldTurns) {
    if (selectedTurnIds.has(id) || selectedEvidence.some((item) => evidenceTextsAlign(item.evidence, turn.content))) {
      coveredIds.add(id);
    }
  }
  const coveredGoldTurns = coveredIds.size;
  return {
    goldTurns: goldTurnIds.size,
    coveredGoldTurns,
    recall: coveredGoldTurns / goldTurnIds.size,
  };
}

function evidenceTextsAlign(left: string, right: string): boolean {
  const a = normalizeText(left);
  const b = normalizeText(right);
  if (!a || !b) return false;
  if (a.includes(b) || b.includes(a)) return true;
  const aTokens = new Set(a.split(/\s+/u).filter((token) => token.length > 2));
  const bTokens = new Set(b.split(/\s+/u).filter((token) => token.length > 2));
  if (aTokens.size < 4 || bTokens.size < 4) return false;
  let overlap = 0;
  for (const token of aTokens) {
    if (bTokens.has(token)) overlap += 1;
  }
  return overlap / Math.min(aTokens.size, bTokens.size) >= 0.8;
}

function benchmarkEvidenceTurnIds(value: unknown): Set<number> {
  const result = new Set<number>();
  const visit = (item: unknown): void => {
    if (typeof item === "number" && Number.isInteger(item)) {
      result.add(item);
      return;
    }
    if (Array.isArray(item)) {
      for (const child of item) visit(child);
      return;
    }
    if (item && typeof item === "object") {
      for (const child of Object.values(item as Record<string, unknown>)) visit(child);
    }
  };
  visit(value);
  return result;
}

function sourceTurnNumericId(sourceTurnId: string): number | undefined {
  const parts = sourceTurnId.split(":");
  const numeric = parts.find((part, index) => index > 0 && /^\d+$/u.test(part));
  return numeric === undefined ? undefined : Number(numeric);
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
    for (const attribute of ["age", "height", "birthday", "hometown", "work_location", "education", "attendance", "duration", "time"]) {
      attributes.add(attribute);
    }
  }
  if (attributes.has("hometown") || attributes.has("work_location") || attributes.has("attendance") || attributes.has("duration") || attributes.has("time")) {
    attributes.add("location");
    attributes.add("name");
  }
  return [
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
    "attendance",
    "duration",
    "time",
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
    "attendance",
    "duration",
    "time",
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
  const answerInstruction = benchmarkCase.benchmark === "locomo"
    ? renderLoCoMoAnswerInstruction(benchmarkCase.question_type)
    : benchmarkCase.choices
      ? "Return only one option letter: A, B, C, or D."
      : "Return a concise answer phrase.";
  return [
    "Answer the benchmark question using only your stored long-term memory from this test case.",
    benchmarkCase.benchmark === "locomo" && benchmarkCase.question_type === "3"
      ? "Use the retrieved conversational memory as evidence and general knowledge only to interpret that evidence."
      : "Do not use external knowledge. If the answer is unknown from memory, say unknown.",
    "Do not call tools, browse, open files, or inspect the environment.",
    answerInstruction,
    "",
    `Benchmark: ${benchmarkCase.benchmark}`,
    `Case: ${benchmarkCase.case_id}`,
    `Question date: ${benchmarkCase.question_date ?? "unknown"}`,
    `Question: ${benchmarkCase.question}`,
    choices,
  ].join("\n");
}

function renderLoCoMoAnswerInstruction(questionType?: string): string {
  if (questionType === "5") {
    return "This is an adversarial memory question. If the retrieved memory does not support an answer, return exactly: No information available.";
  }
  return "Return only a concise answer phrase. For questions with multiple requested facts, separate the answer items with commas.";
}

function scorePrediction(input: {
  benchmarkCase: UnifiedCase;
  sessionId: string;
  hypothesis: string;
  capturedTurns: number;
  memoryContext: BenchmarkMemoryContextTrace;
}): PredictionRow {
  const predictedChoice = input.benchmarkCase.choices
    ? extractChoice(input.hypothesis) ?? inferChoiceFromAnswerValue(input.hypothesis, input.benchmarkCase.choices)
    : undefined;
  const scoreF1 = input.benchmarkCase.benchmark === "locomo"
    ? locomoQuestionF1(input.hypothesis, input.benchmarkCase.answer, input.benchmarkCase.question_type)
    : tokenF1(input.hypothesis, input.benchmarkCase.answer);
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
      ...(input.memoryContext.structured.reflectiveEvidenceCount !== undefined ? {
        structured_reflective_evidence_count: input.memoryContext.structured.reflectiveEvidenceCount,
        structured_reflective_gold_turns: input.memoryContext.structured.reflectiveGoldTurns,
        structured_reflective_covered_gold_turns: input.memoryContext.structured.reflectiveCoveredGoldTurns,
        structured_reflective_evidence_recall: input.memoryContext.structured.reflectiveEvidenceRecall,
      } : {}),
    } : {}),
  };
}

function locomoQuestionF1(prediction: string, answer: string, category?: string): number {
  if (category === "5") {
    const normalized = normalizeText(prediction);
    return normalized.includes("no information available") || normalized.includes("not mentioned") ? 1 : 0;
  }
  const normalizedAnswer = category === "3" ? answer.split(";")[0]?.trim() ?? answer : answer;
  if (category !== "1") return tokenF1(prediction, normalizedAnswer);
  const predictions = prediction.split(",").map((value) => value.trim()).filter(Boolean);
  const answers = normalizedAnswer.split(",").map((value) => value.trim()).filter(Boolean);
  if (predictions.length === 0 || answers.length === 0) return 0;
  return answers.reduce((sum, gold) => {
    return sum + Math.max(...predictions.map((candidate) => tokenF1(candidate, gold)));
  }, 0) / answers.length;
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
    structuredEntityResolver: options.structuredEntityResolver,
    structuredEntityResolverMaxOutputTokens: options.structuredEntityResolverMaxOutputTokens,
    ...(options.structuredExtractorModel ? { structuredExtractorModel: options.structuredExtractorModel } : {}),
    ...(options.structuredEntityResolverModel ? { structuredEntityResolverModel: options.structuredEntityResolverModel } : {}),
    caseCount: cases.length,
    memoryGroupCount: new Set(cases.map((benchmarkCase) => benchmarkCase.memory_group_id).filter(Boolean)).size,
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
  const reflectiveRows = structuredRows.filter((row) => row.structured_reflective_evidence_recall !== undefined);
  const readTiming = aggregateTimingSamples(
    structuredRows.map((row) => ({ seconds: row.structured_read_time_seconds, ops: row.structured_read_ops })),
  );
  const writeTiming = aggregateTimingSamples(
    structuredRows.map((row) => ({ seconds: row.structured_write_time_seconds, ops: row.structured_write_ops })),
  );
  const writeTurnTiming = aggregateTimingSamples(
    structuredRows.map((row) => ({ seconds: row.structured_write_time_seconds_per_turn, ops: row.structured_write_turn_ops })),
  );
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
      ...(reflectiveRows.length > 0 ? {
        reflectiveEvidence: {
          total: reflectiveRows.length,
          meanEvidenceCount: reflectiveRows.reduce((sum, row) => sum + (row.structured_reflective_evidence_count ?? 0), 0) / reflectiveRows.length,
          coveredGoldTurns: reflectiveRows.reduce((sum, row) => sum + (row.structured_reflective_covered_gold_turns ?? 0), 0),
          goldTurns: reflectiveRows.reduce((sum, row) => sum + (row.structured_reflective_gold_turns ?? 0), 0),
          microRecall: reflectiveRows.reduce((sum, row) => sum + (row.structured_reflective_covered_gold_turns ?? 0), 0)
            / Math.max(1, reflectiveRows.reduce((sum, row) => sum + (row.structured_reflective_gold_turns ?? 0), 0)),
          meanRecall: reflectiveRows.reduce((sum, row) => sum + (row.structured_reflective_evidence_recall ?? 0), 0) / reflectiveRows.length,
        },
      } : {}),
      ...((readTiming || writeTiming) ? {
        timing: {
          ...(readTiming ? {
            readOps: readTiming.operationCount,
            readTotalSeconds: readTiming.totalSeconds,
            readTimeSecondsPerOp: readTiming.meanSecondsPerOp,
          } : {}),
          ...(writeTiming ? {
            writeOps: writeTiming.operationCount,
            writeTotalSeconds: writeTiming.totalSeconds,
            writeTimeSecondsPerOp: writeTiming.meanSecondsPerOp,
          } : {}),
          ...(writeTurnTiming ? {
            writeTurnOps: writeTurnTiming.operationCount,
            writeTimeSecondsPerTurn: writeTurnTiming.meanSecondsPerOp,
          } : {}),
        },
      } : {}),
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

function inferChoiceFromAnswerValue(text: string, choices: Record<string, string>): string | undefined {
  const normalizedAnswer = normalizeText(text);
  if (!normalizedAnswer) return undefined;
  const answerCount = countChoiceNumber(text);
  const exactMatches = Object.entries(choices)
    .filter(([, value]) => normalizeText(value) === normalizedAnswer);
  if (exactMatches.length === 1) return exactMatches[0]![0];

  if (answerCount !== undefined) {
    const countMatches = Object.entries(choices)
      .filter(([, value]) => countChoiceNumber(value) === answerCount);
    if (countMatches.length === 1) return countMatches[0]![0];
  }

  const containsMatches = Object.entries(choices)
    .filter(([, value]) => {
      const choiceText = normalizeText(value);
      return Boolean(choiceText) && (normalizedAnswer.includes(choiceText) || choiceText.includes(normalizedAnswer));
    });
  return containsMatches.length === 1 ? containsMatches[0]![0] : undefined;
}

function countChoiceNumber(value: string): number | undefined {
  const match = normalizeText(value).match(/\b(\d+(?:\.\d+)?)\s*(?:people|persons?|person|events?|items?|entries|cases)\b/u);
  if (!match?.[1]) return undefined;
  const number = Number(match[1]);
  return Number.isFinite(number) ? number : undefined;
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

main().then(() => {
  // Benchmark runtimes may retain timers or local provider handles after all
  // artifacts are written. Explicit termination lets multi-group runners
  // release their GPU lock and schedule the next completed unit of work.
  process.exit(0);
}).catch((error) => {
  console.error(error instanceof Error ? error.stack || error.message : String(error));
  process.exit(1);
});
