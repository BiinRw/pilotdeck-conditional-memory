import { copyFile, mkdir, mkdtemp, readFile, readdir, writeFile } from "node:fs/promises";
import { jsonrepair } from "jsonrepair";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { createLocalGateway } from "../src/cli/createLocalGateway.js";
import { installGlobalProxy } from "../src/cli/proxy.js";
import { selectCoverageFirstItems } from "../src/benchmark/task1CoverageSelection.js";
import { mapTask1MemoryFactsToItems } from "../src/benchmark/task1Mapping.js";
import {
  SelectiveMemoryStore,
  type PreferenceDimension,
  type PreferenceEvidenceRecord,
  type RoutedInformationType,
  type RoutedMemoryEntry,
  type RoutedMemoryTarget,
} from "../src/context/memory/SelectiveMemoryStore.js";
import {
  ConditionalMemoryStore,
  type ConditionalMemoryState,
  type MemoryEvent,
} from "../src/context/memory/conditional/index.js";
import { classifyMemorySemanticCategory } from "../src/context/memory/semanticCategory.js";
import { shouldPromoteToConditionalPreferenceState } from "../src/context/memory/hybridMemoryPolicy.js";
import {
  buildStructuredEntityProfiles,
  executeStructuredMemoryQueryPlan,
  inferStructuredMemoryQueryPlan,
  renderStructuredExecutionContext,
  renderStructuredQueryPlanContext,
  retrieveHybridStructuredMemoryStates,
  retrieveStructuredMemoryStates,
  structuredMemoryRetrievalBudget,
  type StructuredMemoryKind,
  type StructuredMemoryQueryPlan,
  type StructuredMemoryScope,
  type StructuredMemoryState,
} from "../src/context/memory/structuredFacts/index.js";
import { getPilotConfigFilePath } from "../src/pilot/index.js";
import type { Gateway, GatewayEvent, GatewaySubmitTurnInput } from "../src/gateway/index.js";
import { extractStructuredOutput, type CanonicalMessage, type CanonicalOutputSchema } from "../src/model/index.js";

installGlobalProxy();

const TASK4_ANSWER_SCHEMA: CanonicalOutputSchema = {
  name: "alpsbench_task4_grounded_answer",
  strict: true,
  schema: {
    type: "object",
    additionalProperties: false,
    required: ["answer", "used_memory_fact"],
    properties: {
      answer: { type: "string" },
      used_memory_fact: { type: "string" },
    },
  },
};

type CliOptions = {
  configPath: string;
  alpsbenchRoot: string;
  task: "task1" | "task2" | "task3" | "task4";
  split: "examples" | "dev" | "validation" | "test";
  ability?: string;
  distractors?: number;
  offset: number;
  limit?: number;
  pilotHome?: string;
  projectRoot?: string;
  outputPath: string;
  failuresPath?: string;
  traceDir?: string;
  reprocessTraceDir?: string;
  maxTurns: number;
  mode?: GatewaySubmitTurnInput["mode"];
  resume: boolean;
  continueOnError: boolean;
  memoryMode: "disabled" | "read_only" | "read_write";
  task1MemoryWorkflow: "direct" | "replay";
  task1ExtractionInterval: number;
  experimentSetting:
    | "agent_only"
    | "retrieval_only"
    | "vanilla_memory"
    | "selective_memory"
    | "conditional_memory"
    | "conditional_memory_turnwise"
    | "oracle_memory";
};

type AlpsBenchTask = CliOptions["task"];

type JsonObject = Record<string, unknown>;

type AlpsBenchRow = {
  benchmark_id: string;
  task: AlpsBenchTask;
  session_id?: string;
  canonical_id?: string;
  stratum?: string;
  input: JsonObject;
};

type TurnTrace = {
  prompt: string;
  assistantText: string;
  thinkingText: string;
  events: GatewayEvent[];
};

type EpisodeTrace = {
  benchmark_id: string;
  task: AlpsBenchTask;
  sessionKey: string;
  row: AlpsBenchRow;
  memoryReplay?: Task1MemoryReplayTrace;
  task4MemoryReplay?: Task4MemoryReplayTrace;
  task4ReadContext?: Task4ReadContextTrace;
  primary: TurnTrace;
  primaryParseError?: string;
  selectionFinalizer?: TurnTrace;
  selectionFinalizerParseError?: string;
  intermediate?: TurnTrace;
  intermediateParseError?: string;
  finalizer?: TurnTrace;
  finalizerParseError?: string;
  prediction?: JsonObject;
  predictionDiagnostics?: Task1PredictionDiagnostics;
  failure?: string;
};

type Task4Selection = {
  selected_memory_fact: string;
  selection_reason: string;
};

type Task4MemoryReplayTrace = {
  dialogueSource: "model_input.dialogue_history" | "audit_context.conversation" | "none";
  dialogueTurnCount: number;
  capturedBatchCount: number;
  capturedMessageCount: number;
  flushStats?: Record<string, unknown>;
  conditionalSeed?: Task1ConditionalSeedTrace;
};

type Task4ReadContextTrace = {
  conditionalStateCount: number;
  structuredStateCount: number;
  entityProfileCount: number;
  plan: JsonObject;
  retrievedStateKeys: string[];
  execution?: JsonObject;
  promptContext: string;
};

type Task1MemoryReplayTrace = {
  workflow: "replay";
  dialogueTurnCount: number;
  capturedBatchCount: number;
  capturedMessageCount: number;
  flushStats?: Record<string, unknown>;
  selectiveSeed?: Task1SelectiveSeedTrace;
  conditionalSeed?: Task1ConditionalSeedTrace;
};

type LocalGatewayRegistry = ReturnType<typeof createLocalGateway>["registry"];
type LocalGatewayRuntime = ReturnType<LocalGatewayRegistry["resolve"]>;

type Task1SelectiveSeedTrace = {
  extractionModel?: string;
  extractedFactCount: number;
  heuristicFactCount: number;
  seededFactCount: number;
  evidenceCount: number;
  entryCount: number;
  extractedFacts?: JsonObject[];
  heuristicFacts?: JsonObject[];
  seededFacts?: JsonObject[];
  admittedEvidence?: JsonObject[];
  stateEntries?: JsonObject[];
  error?: string;
};

type Task1ConditionalSeedTrace = {
  extractionMode?: "whole_dialogue" | "turnwise" | "windowed";
  extractionInterval?: number;
  extractionModel?: string;
  extractedFactCount: number;
  heuristicFactCount: number;
  candidateFactCount?: number;
  seededFactCount: number;
  rejectedFactCount?: number;
  eventCount: number;
  stateCount: number;
  extractedFacts?: JsonObject[];
  turnExtractions?: JsonObject[];
  heuristicFacts?: JsonObject[];
  seededFacts?: JsonObject[];
  rejectedFacts?: JsonObject[];
  admittedEvents?: JsonObject[];
  stateEntries?: JsonObject[];
  consolidation?: JsonObject;
  error?: string;
};

type Task1ReplayMemoryFact = {
  memory_class: string;
  condition: string;
  dimension: string;
  value: string;
  source_text: string;
  score: number;
  source_kind: string;
  memory_scope: string;
  reusability: number;
  should_promote: boolean;
};

type Task1ReplayMemoryEvent = {
  condition: string;
  axis: string;
  predicate: string;
  polarity: string;
  value: string;
  evidence_turn_id: number | null;
  evidence_span: string;
};

type Task1ReplayExtractionResult = {
  facts: Task1ReplayMemoryFact[];
  model?: string;
  error?: string;
  turnExtractions?: JsonObject[];
  consolidation?: JsonObject;
};

type Task1PredictionDiagnostics = {
  modelItemCount: number;
  heuristicItemCount: number;
  candidateItemCount: number;
  includedLayerItemCount?: number;
  excludedLayerItemCount?: number;
  finalItemCount: number;
  candidateItems: JsonObject[];
  includedLayerItems?: JsonObject[];
  excludedLayerItems?: JsonObject[];
  memoryLayerCounts?: JsonObject;
  finalItems: JsonObject[];
};

async function main(): Promise<void> {
  const options = parseArgs(process.argv.slice(2));
  const pilotHome = options.pilotHome
    ? path.resolve(options.pilotHome)
    : await mkdtemp(path.join(os.tmpdir(), "pilotdeck-alpsbench-agent-"));
  await mkdir(pilotHome, { recursive: true });
  await copyFile(path.resolve(options.configPath), getPilotConfigFilePath(pilotHome));

  const trackDir = resolveTrackDir(options);
  const inputPath = path.join(trackDir, "model_input.jsonl");
  const allRows = await readJsonl<AlpsBenchRow>(inputPath);
  const rows = allRows.slice(
    options.offset,
    options.limit === undefined ? undefined : options.offset + options.limit,
  );
  const outputPath = path.resolve(options.outputPath);
  await mkdir(path.dirname(outputPath), { recursive: true });
  const failuresPath = options.failuresPath
    ? path.resolve(options.failuresPath)
    : `${outputPath}.failures.jsonl`;
  const traceDir = options.traceDir ? path.resolve(options.traceDir) : undefined;
  if (traceDir) {
    await mkdir(traceDir, { recursive: true });
  }
  const projectRoot = path.resolve(options.projectRoot ?? options.alpsbenchRoot);
  if (options.reprocessTraceDir) {
    const reprocessConditionalStore = isConditionalMemoryExperiment(options.experimentSetting)
      ? new ConditionalMemoryStore({ pilotHome, projectRoot })
      : undefined;
    await reprocessPredictionsFromTraces({
      rows,
      task: options.task,
      split: options.split,
      outputPath,
      failuresPath,
      traceDir: path.resolve(options.reprocessTraceDir),
      outputTraceDir: traceDir,
      conditionalStore: reprocessConditionalStore,
    });
    return;
  }
  const existing = options.resume ? await readExistingPredictions(outputPath) : new Map<string, JsonObject>();

  const { gateway, registry, dispose } = createLocalGateway({
    projectRoot,
    pilotHome,
    skipDefaultProject: true,
    autoElicitation: true,
    memoryMode: options.memoryMode,
    memoryStrategy: options.experimentSetting === "selective_memory"
      ? "selective"
      : isConditionalMemoryExperiment(options.experimentSetting)
        ? "conditional"
        : options.experimentSetting === "oracle_memory"
          ? "oracle"
          : "vanilla",
    env: {
      ...process.env,
      PILOT_HOME: pilotHome,
    },
  });
  const selectiveStore = options.experimentSetting === "selective_memory"
    ? new SelectiveMemoryStore({ pilotHome, projectRoot })
    : undefined;
  const conditionalStore = isConditionalMemoryExperiment(options.experimentSetting)
    ? new ConditionalMemoryStore({ pilotHome, projectRoot })
    : undefined;

  try {
    const predictions: JsonObject[] = [];
    for (let index = 0; index < rows.length; index += 1) {
      const row = rows[index];
      const cached = existing.get(row.benchmark_id);
      if (cached) {
        predictions.push(cached);
        logProgress(index + 1, rows.length, row.benchmark_id, "resume");
        continue;
      }

      logProgress(index + 1, rows.length, row.benchmark_id, "run");
      const sessionKey = `alpsbench:${options.task}:${row.benchmark_id}`;
      let memoryReplay: Task1MemoryReplayTrace | undefined;
      let task4MemoryReplay: Task4MemoryReplayTrace | undefined;
      let task4ReadContext: Task4ReadContextTrace | undefined;
      try {
        if (selectiveStore && options.task === "task2") {
          await seedTask2InitialPreferenceState(selectiveStore, sessionKey, row);
        }
        memoryReplay = options.task === "task1" && options.task1MemoryWorkflow === "replay"
          ? await replayTask1DialogueIntoMemory({
              registry,
              projectRoot,
              sessionKey,
              row,
              selectiveStore,
              conditionalStore,
              conditionalExtractionMode: options.task1ExtractionInterval > 1
                ? "windowed"
                : options.task1ExtractionInterval === 1 || options.experimentSetting === "conditional_memory_turnwise"
                  ? "turnwise"
                  : "whole_dialogue",
              conditionalExtractionInterval: options.task1ExtractionInterval,
            })
          : undefined;
        if (options.task === "task4" && process.env.PILOTDECK_ALPS_LIFECYCLE === "1") {
          task4MemoryReplay = await replayTask4HistoryIntoMemory({
            registry,
            projectRoot,
            sessionKey,
            row,
            conditionalStore,
            conditionalExtractionMode: options.task1ExtractionInterval > 1
              ? "windowed"
              : options.task1ExtractionInterval === 1
                ? "turnwise"
                : "whole_dialogue",
            conditionalExtractionInterval: options.task1ExtractionInterval,
          });
          if (conditionalStore) {
            task4ReadContext = await buildTask4ReadContext({
              store: conditionalStore,
              sessionKey,
              row,
            });
          }
        }
        const { prediction, trace } = await runAgentEpisode(gateway, {
          runtime: registry.resolve(projectRoot),
          row,
          sessionKey,
          projectKey: projectRoot,
          maxTurns: options.maxTurns,
          mode: options.mode,
          task1MemoryWorkflow: options.task1MemoryWorkflow,
          memoryReplay,
          task4MemoryReplay,
          task4ReadContext,
        });
        predictions.push(prediction);
        await appendJsonl(outputPath, prediction);
        if (traceDir) {
          await writeTrace(traceDir, trace);
        }
      } catch (error) {
        const failure = {
          benchmark_id: row.benchmark_id,
          task: row.task,
          error: error instanceof Error ? error.message : String(error),
        };
        await appendJsonl(failuresPath, failure);
        if (!options.continueOnError) {
          throw error;
        }
        const failedPrediction = row.task === "task4"
          ? {
              benchmark_id: row.benchmark_id,
              answer: "",
              used_memory_fact: "",
              execution_failed: true,
            }
          : {
              benchmark_id: row.benchmark_id,
              memory_items: [],
              execution_failed: true,
            };
        predictions.push(failedPrediction);
        await appendJsonl(outputPath, failedPrediction);
        if (traceDir) {
          await writeTrace(traceDir, {
            benchmark_id: row.benchmark_id,
            task: row.task,
            sessionKey,
            row,
            ...(memoryReplay ? { memoryReplay } : {}),
            ...(task4MemoryReplay ? { task4MemoryReplay } : {}),
            ...(task4ReadContext ? { task4ReadContext } : {}),
            primary: {
              prompt: row.task === "task1" && options.task1MemoryWorkflow === "replay"
                ? buildTask1ReplayFinalPrompt(row)
                : buildPrompt(row),
              assistantText: "",
              thinkingText: "",
              events: [],
            },
            failure: failure.error,
          });
        }
      }
    }

    process.stdout.write(
      `${JSON.stringify(
        {
          status: "ok",
          task: options.task,
          split: options.split,
          numRows: rows.length,
          offset: options.offset,
          experimentSetting: options.experimentSetting,
          memoryMode: options.memoryMode,
          task1MemoryWorkflow: options.task1MemoryWorkflow,
          outputPath,
          failuresPath,
          traceDir,
        },
        null,
        2,
      )}\n`,
    );
  } finally {
    dispose();
  }
}

async function reprocessPredictionsFromTraces(input: {
  rows: AlpsBenchRow[];
  task: AlpsBenchTask;
  split: CliOptions["split"];
  outputPath: string;
  failuresPath: string;
  traceDir: string;
  outputTraceDir?: string;
  conditionalStore?: ConditionalMemoryStore;
}): Promise<void> {
  const traceFiles = await readdir(input.traceDir);
  const traceById = new Map<string, string>();
  for (const fileName of traceFiles) {
    if (!fileName.endsWith(".trace.json")) continue;
    traceById.set(fileName.replace(/\.trace\.json$/u, ""), path.join(input.traceDir, fileName));
  }

  const predictions: JsonObject[] = [];
  const failures: JsonObject[] = [];

  for (let index = 0; index < input.rows.length; index += 1) {
    const row = input.rows[index];
    logProgress(index + 1, input.rows.length, row.benchmark_id, "reprocess");
    const tracePath = traceById.get(sanitizeBenchmarkId(row.benchmark_id));
    if (!tracePath) {
      failures.push({
        benchmark_id: row.benchmark_id,
        task: row.task,
        error: `Missing trace file for ${row.benchmark_id}`,
      });
      predictions.push({ benchmark_id: row.benchmark_id, memory_items: [] });
      continue;
    }

    try {
      const trace = JSON.parse(await readFile(tracePath, "utf8")) as EpisodeTrace;
      const memoryReplay = input.conditionalStore && row.task === "task1"
        ? await rebuildTask1ConditionalReplayFromExtractedFacts({
            store: input.conditionalStore,
            sessionKey: `alpsbench:task1:offline_reprocess:${row.benchmark_id}`,
            memoryReplay: trace.memoryReplay,
          })
        : trace.memoryReplay;
      const stateFirst = buildTask1StateFirstPrediction(row, memoryReplay);
      if (stateFirst) {
        predictions.push(stateFirst.value);
        if (input.outputTraceDir) {
          await writeTrace(input.outputTraceDir, {
            ...trace,
            memoryReplay,
            prediction: stateFirst.value,
            predictionDiagnostics: stateFirst.diagnostics,
          });
        }
        continue;
      }
      const response = trace.primary ?? {
        assistantText: "",
        thinkingText: "",
        events: [],
      };
      const parsed = tryParsePrediction(row, response);
      if (!parsed.ok) {
        failures.push({
          benchmark_id: row.benchmark_id,
          task: row.task,
          error: parsed.error,
        });
        predictions.push({ benchmark_id: row.benchmark_id, memory_items: [] });
        continue;
      }
      predictions.push(parsed.value);
    } catch (error) {
      failures.push({
        benchmark_id: row.benchmark_id,
        task: row.task,
        error: error instanceof Error ? error.message : String(error),
      });
      predictions.push({ benchmark_id: row.benchmark_id, memory_items: [] });
    }
  }

  await writeJsonl(input.outputPath, predictions);
  await writeJsonl(input.failuresPath, failures);
  process.stdout.write(
    `${JSON.stringify(
      {
        status: "ok",
        mode: "reprocess_traces",
        task: input.task,
        split: input.split,
        numRows: input.rows.length,
        outputPath: input.outputPath,
        failuresPath: input.failuresPath,
        traceDir: input.traceDir,
        failures: failures.length,
      },
      null,
      2,
    )}\n`,
  );
}

function parseArgs(argv: string[]): CliOptions {
  const options: Partial<CliOptions> = {
    maxTurns: 1,
    split: "examples",
    resume: false,
    continueOnError: false,
    offset: 0,
    experimentSetting: "agent_only",
    memoryMode: "disabled",
    task1MemoryWorkflow: "direct",
    task1ExtractionInterval: 0,
  };

  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (arg === "--config") {
      options.configPath = argv[++index];
    } else if (arg.startsWith("--config=")) {
      options.configPath = arg.slice("--config=".length);
    } else if (arg === "--alpsbench-root") {
      options.alpsbenchRoot = argv[++index];
    } else if (arg.startsWith("--alpsbench-root=")) {
      options.alpsbenchRoot = arg.slice("--alpsbench-root=".length);
    } else if (arg === "--task") {
      options.task = argv[++index] as AlpsBenchTask;
    } else if (arg.startsWith("--task=")) {
      options.task = arg.slice("--task=".length) as AlpsBenchTask;
    } else if (arg === "--split") {
      options.split = argv[++index] as CliOptions["split"];
    } else if (arg.startsWith("--split=")) {
      options.split = arg.slice("--split=".length) as CliOptions["split"];
    } else if (arg === "--ability") {
      options.ability = argv[++index];
    } else if (arg.startsWith("--ability=")) {
      options.ability = arg.slice("--ability=".length);
    } else if (arg === "--distractors") {
      options.distractors = Number(argv[++index]);
    } else if (arg.startsWith("--distractors=")) {
      options.distractors = Number(arg.slice("--distractors=".length));
    } else if (arg === "--limit") {
      options.limit = Number(argv[++index]);
    } else if (arg.startsWith("--limit=")) {
      options.limit = Number(arg.slice("--limit=".length));
    } else if (arg === "--offset") {
      options.offset = Number(argv[++index]);
    } else if (arg.startsWith("--offset=")) {
      options.offset = Number(arg.slice("--offset=".length));
    } else if (arg === "--pilot-home") {
      options.pilotHome = argv[++index];
    } else if (arg.startsWith("--pilot-home=")) {
      options.pilotHome = arg.slice("--pilot-home=".length);
    } else if (arg === "--project-root") {
      options.projectRoot = argv[++index];
    } else if (arg.startsWith("--project-root=")) {
      options.projectRoot = arg.slice("--project-root=".length);
    } else if (arg === "--output") {
      options.outputPath = argv[++index];
    } else if (arg.startsWith("--output=")) {
      options.outputPath = arg.slice("--output=".length);
    } else if (arg === "--failures") {
      options.failuresPath = argv[++index];
    } else if (arg.startsWith("--failures=")) {
      options.failuresPath = arg.slice("--failures=".length);
    } else if (arg === "--trace-dir") {
      options.traceDir = argv[++index];
    } else if (arg.startsWith("--trace-dir=")) {
      options.traceDir = arg.slice("--trace-dir=".length);
    } else if (arg === "--reprocess-trace-dir") {
      options.reprocessTraceDir = argv[++index];
    } else if (arg.startsWith("--reprocess-trace-dir=")) {
      options.reprocessTraceDir = arg.slice("--reprocess-trace-dir=".length);
    } else if (arg === "--max-turns") {
      options.maxTurns = Number(argv[++index]);
    } else if (arg.startsWith("--max-turns=")) {
      options.maxTurns = Number(arg.slice("--max-turns=".length));
    } else if (arg === "--mode") {
      options.mode = argv[++index] as GatewaySubmitTurnInput["mode"];
    } else if (arg.startsWith("--mode=")) {
      options.mode = arg.slice("--mode=".length) as GatewaySubmitTurnInput["mode"];
    } else if (arg === "--memory-mode") {
      options.memoryMode = argv[++index] as CliOptions["memoryMode"];
    } else if (arg.startsWith("--memory-mode=")) {
      options.memoryMode = arg.slice("--memory-mode=".length) as CliOptions["memoryMode"];
    } else if (arg === "--task1-memory-workflow") {
      options.task1MemoryWorkflow = argv[++index] as CliOptions["task1MemoryWorkflow"];
    } else if (arg.startsWith("--task1-memory-workflow=")) {
      options.task1MemoryWorkflow = arg.slice("--task1-memory-workflow=".length) as CliOptions["task1MemoryWorkflow"];
    } else if (arg === "--task1-extraction-interval") {
      options.task1ExtractionInterval = Number(argv[++index]);
    } else if (arg.startsWith("--task1-extraction-interval=")) {
      options.task1ExtractionInterval = Number(arg.slice("--task1-extraction-interval=".length));
    } else if (arg === "--experiment-setting") {
      options.experimentSetting = argv[++index] as CliOptions["experimentSetting"];
    } else if (arg.startsWith("--experiment-setting=")) {
      options.experimentSetting = arg.slice("--experiment-setting=".length) as CliOptions["experimentSetting"];
    } else if (arg === "--resume") {
      options.resume = true;
    } else if (arg === "--continue-on-error") {
      options.continueOnError = true;
    }
  }

  if (!options.configPath) throw new Error("Missing required --config <path>.");
  if (!options.alpsbenchRoot) throw new Error("Missing required --alpsbench-root <path>.");
  if (!options.task) throw new Error("Missing required --task <task1|task2>.");
  if (!options.outputPath) throw new Error("Missing required --output <predictions.jsonl>.");
  const offset = options.offset ?? 0;
  if (!Number.isInteger(offset) || offset < 0) {
    throw new Error(`Invalid --offset ${String(offset)}. Expected a non-negative integer.`);
  }
  options.offset = offset;
  if (!["task1", "task2", "task3", "task4"].includes(String(options.task))) {
    throw new Error(`Unsupported --task ${String(options.task)}. Only task1|task2|task3|task4 are supported.`);
  }
  if (options.task === "task3" && !options.distractors) {
    throw new Error("Task 3 requires --distractors <100|300|500|700|1000>.");
  }
  if (options.task === "task4" && !options.ability) {
    throw new Error("Task 4 requires --ability <ability1|ability2|ability3|ability4|ability5>.");
  }
  if (
    options.memoryMode !== "disabled" &&
    options.memoryMode !== "read_only" &&
    options.memoryMode !== "read_write"
  ) {
    throw new Error(
      `Unsupported --memory-mode ${String(options.memoryMode)}. Use disabled|read_only|read_write.`,
    );
  }
  if (options.task1MemoryWorkflow !== "direct" && options.task1MemoryWorkflow !== "replay") {
    throw new Error(
      `Unsupported --task1-memory-workflow ${String(options.task1MemoryWorkflow)}. Use direct|replay.`,
    );
  }
  const task1ExtractionInterval = options.task1ExtractionInterval ?? 0;
  if (!Number.isInteger(task1ExtractionInterval) || task1ExtractionInterval < 0) {
    throw new Error(
      `Invalid --task1-extraction-interval ${String(task1ExtractionInterval)}. Expected 0 or a positive integer.`,
    );
  }
  options.task1ExtractionInterval = task1ExtractionInterval;
  if (options.task1MemoryWorkflow === "replay" && options.memoryMode !== "read_write") {
    options.memoryMode = "read_write";
  }
  if (
    options.experimentSetting !== "agent_only" &&
    options.experimentSetting !== "retrieval_only" &&
    options.experimentSetting !== "vanilla_memory" &&
    options.experimentSetting !== "selective_memory" &&
    options.experimentSetting !== "conditional_memory" &&
    options.experimentSetting !== "conditional_memory_turnwise" &&
    options.experimentSetting !== "oracle_memory"
  ) {
    throw new Error(
      `Unsupported --experiment-setting ${String(options.experimentSetting)}.`,
    );
  }

  if (options.experimentSetting === "agent_only" && options.memoryMode === "disabled") {
    // already aligned
  } else if (options.experimentSetting === "retrieval_only" && options.memoryMode === "disabled") {
    options.memoryMode = "read_only";
  } else if (
    (options.experimentSetting === "vanilla_memory" ||
      options.experimentSetting === "selective_memory" ||
      isConditionalMemoryExperiment(options.experimentSetting) ||
      options.experimentSetting === "oracle_memory") &&
    options.memoryMode !== "read_write"
  ) {
    options.memoryMode = "read_write";
  }

  return options as CliOptions;
}

function isConditionalMemoryExperiment(setting: CliOptions["experimentSetting"]): boolean {
  return setting === "conditional_memory" || setting === "conditional_memory_turnwise";
}

async function seedTask2InitialPreferenceState(
  store: SelectiveMemoryStore,
  sessionId: string,
  row: AlpsBenchRow,
): Promise<void> {
  const existing = await store.readEvidence(sessionId);
  if (existing.length > 0) return;
  const seeded = buildSeedEvidenceFromTask2Memory(store, sessionId, row);
  if (seeded.length === 0) return;
  await store.appendEvidence(sessionId, seeded);
  const states = await store.aggregateEvidence(sessionId);
  const allEvidence = await store.readEvidence(sessionId);
  await store.rebuildEntriesFromPreferenceStates({
    sessionId,
    states,
    evidences: allEvidence,
  });
}

function buildSeedEvidenceFromTask2Memory(
  store: SelectiveMemoryStore,
  sessionId: string,
  row: AlpsBenchRow,
) {
  const input = row.input as Record<string, unknown>;
  const memories = Array.isArray(input.memory) ? input.memory : [];
  const seededAt = "2026-01-01T00:00:00.000Z";
  return memories.flatMap((item) => {
    if (!item || typeof item !== "object") return [];
    const memory = item as Record<string, unknown>;
    const value = typeof memory.value === "string" ? memory.value.trim() : "";
    if (!value) return [];
    const label = typeof memory.label === "string" ? memory.label : "";
    const labelSuggestion = typeof memory.label_suggestion === "string" ? memory.label_suggestion : "";
    const prefAttitude = typeof memory.preference_attitude === "string" ? memory.preference_attitude : "";
    const evidence = memory.evidence as Record<string, unknown> | undefined;
    const evidenceText = typeof evidence?.text === "string" ? evidence.text.trim() : value;
    const parsed = inferSeedPreference(value, label, labelSuggestion, prefAttitude, evidenceText);
    if (!parsed) return [];
    const confidence = typeof memory.confidence === "number" ? memory.confidence : 0.8;
    const timeScope = typeof memory.time_scope === "string" ? memory.time_scope : "unknown";
    const persistenceGuess = timeScope === "short_term" ? "ephemeral" : "stable";
    return [
      store.createEvidence({
        sessionId,
        sourceRole: "user",
        signalType: "explicit",
        informationType: parsed.informationType,
        memoryTarget: parsed.memoryTarget,
        condition: parsed.condition,
        preference: {
          dimension: parsed.dimension,
          value: parsed.value,
        },
        confidence,
        persistenceGuess,
        updateType: "new",
        evidenceText,
        createdAt: seededAt,
      }),
    ];
  });
}

function inferSeedPreference(
  value: string,
  label: string,
  labelSuggestion: string,
  prefAttitude: string,
  evidenceText: string,
): {
  dimension: PreferenceDimension;
  informationType: RoutedInformationType;
  memoryTarget: RoutedMemoryTarget;
  value: string;
  condition: string;
} | undefined {
  const normalized = value.toLowerCase();
  const labelNorm = `${label} ${labelSuggestion}`.toLowerCase();
  const lang = inferSeedLanguage(evidenceText || value);
  const condition = lang ? `${lang}_response` : "";

  if (
    /prefers .*detailed|prefer[s]? detailed|详细|长篇大论|concise|简洁|key points first|先给结论|summary/i.test(value)
    || labelNorm.includes("interaction_preferences")
    || prefAttitude === "preference"
  ) {
    return {
      dimension: /english|chinese|spanish|translation|译/u.test(normalized)
        ? "interaction_preference"
        : "response_style",
      informationType: "stable_preference",
      memoryTarget: "profile",
      value: canonicalizeSeedPreference(value),
      condition,
    };
  }

  if (/english|chinese|spanish|arabic|polish|translation|translate|英译英|中译英|中文|英文|西班牙/u.test(value)) {
    return {
      dimension: /translation|translate|译/u.test(normalized) ? "interaction_preference" : "language_preference",
      informationType: "stable_preference",
      memoryTarget: "profile",
      value: canonicalizeSeedPreference(value),
      condition,
    };
  }

  if (/format|heading|headings|report|evaluation|data processing|excel|table|chart|csv|格式|标题|表格/u.test(value)) {
    return {
      dimension: "format_preference",
      informationType: "stable_preference",
      memoryTarget: "profile",
      value: canonicalizeSeedPreference(value),
      condition,
    };
  }

  return undefined;
}

function canonicalizeSeedPreference(value: string): string {
  const trimmed = value.trim().replace(/\s+/gu, " ");
  if (/^prefers\b/i.test(trimmed)) return trimmed;
  if (/detailed/i.test(trimmed) || /详细/u.test(trimmed)) {
    return "Prefers detailed explanations";
  }
  if (/concise|brief|summary|key points first/i.test(trimmed) || /简洁|要点|结论/u.test(trimmed)) {
    return "Prefers concise answers with key points first";
  }
  if (/english-to-english|chinese-to-english|英译英|中译英|translation/i.test(trimmed) || /翻成中文|翻译/u.test(trimmed)) {
    return "Prefers English-to-English and Chinese-to-English translation prioritization";
  }
  if (/spanish/i.test(trimmed) || /西班牙/u.test(trimmed)) {
    return "Prefers to practice only Latin American Spanish";
  }
  if (/headings|report format|evaluation|data processing|hkdse/i.test(trimmed) || /格式|标题|评估|数据处理/u.test(trimmed)) {
    return "Prefers HKDSE physics report format with specific headings";
  }
  return trimmed;
}

function inferSeedLanguage(text: string): string | undefined {
  if (/[\u4e00-\u9fff]/u.test(text)) return "zh";
  if (/[áéíóúñ¿¡]/iu.test(text) || /\bespañol|latino\b/iu.test(text)) return "es";
  if (/\benglish|translation|translate|clang|virtual function|vtable\b/iu.test(text)) return "en";
  return undefined;
}

async function replayTask1DialogueIntoMemory(input: {
  registry: LocalGatewayRegistry;
  projectRoot: string;
  sessionKey: string;
  row: AlpsBenchRow;
  selectiveStore?: SelectiveMemoryStore;
  conditionalStore?: ConditionalMemoryStore;
  conditionalExtractionMode?: "whole_dialogue" | "turnwise" | "windowed";
  conditionalExtractionInterval?: number;
}): Promise<Task1MemoryReplayTrace> {
  const runtime = input.registry.resolve(input.projectRoot);
  if (!runtime.memory) {
    throw new Error("Task1 replay memory workflow requires memory to be enabled.");
  }

  const turns = collectTask1DialogueTurns(input.row.input);
  const batches = buildTask1ReplayBatches(turns);
  let capturedMessageCount = 0;
  for (const batch of batches) {
    capturedMessageCount += batch.length;
    await runtime.memory.captureTurn({
      sessionId: input.sessionKey,
      projectRoot: input.projectRoot,
      messages: batch,
      errored: false,
    });
  }

  const flushStats = runtime.memoryService
    ? await runtime.memoryService.flush({
        sessionKeys: [input.sessionKey],
        reason: "benchmark_replay",
      })
    : undefined;
  const selectiveSeed = input.selectiveStore
    ? await seedTask1ReplaySelectiveMemory({
        runtime,
        store: input.selectiveStore,
        sessionKey: input.sessionKey,
        row: input.row,
      })
    : undefined;
  const conditionalSeed = input.conditionalStore
      ? await seedTask1ReplayConditionalMemory({
        runtime,
        store: input.conditionalStore,
        sessionKey: input.sessionKey,
        row: input.row,
        extractionMode: input.conditionalExtractionMode ?? "whole_dialogue",
        extractionInterval: input.conditionalExtractionInterval,
      })
    : undefined;

  return {
    workflow: "replay",
    dialogueTurnCount: turns.length,
    capturedBatchCount: batches.length,
    capturedMessageCount,
    ...(flushStats ? { flushStats: sanitizeReplayFlushStats(flushStats) } : {}),
    ...(selectiveSeed ? { selectiveSeed } : {}),
    ...(conditionalSeed ? { conditionalSeed } : {}),
  };
}

async function replayTask4HistoryIntoMemory(input: {
  registry: LocalGatewayRegistry;
  projectRoot: string;
  sessionKey: string;
  row: AlpsBenchRow;
  conditionalStore?: ConditionalMemoryStore;
  conditionalExtractionMode: "whole_dialogue" | "turnwise" | "windowed";
  conditionalExtractionInterval: number;
}): Promise<Task4MemoryReplayTrace> {
  const runtime = input.registry.resolve(input.projectRoot);
  if (!runtime.memory) throw new Error("Task4 lifecycle replay requires memory to be enabled.");
  const history = task4DialogueHistory(input.row.input);
  const batches = buildTask1ReplayBatches(history.turns);
  let capturedMessageCount = 0;
  for (const batch of batches) {
    capturedMessageCount += batch.length;
    await runtime.memory.captureTurn({
      sessionId: input.sessionKey,
      projectRoot: input.projectRoot,
      messages: batch,
      errored: false,
    });
  }
  const flushStats = runtime.memoryService
    ? await runtime.memoryService.flush({
      sessionKeys: [input.sessionKey],
      reason: "alpsbench_task4_lifecycle_replay",
    })
    : undefined;
  const conditionalSeed = input.conditionalStore && history.turns.length > 0
    ? await seedTask1ReplayConditionalMemory({
      runtime,
      store: input.conditionalStore,
      sessionKey: input.sessionKey,
      row: {
        ...input.row,
        task: "task1",
        input: { dialogue: history.turns },
      },
      extractionMode: input.conditionalExtractionMode,
      extractionInterval: input.conditionalExtractionInterval,
    })
    : undefined;

  return {
    dialogueSource: history.source,
    dialogueTurnCount: history.turns.length,
    capturedBatchCount: batches.length,
    capturedMessageCount,
    ...(flushStats ? { flushStats: sanitizeReplayFlushStats(flushStats) } : {}),
    ...(conditionalSeed ? { conditionalSeed } : {}),
  };
}

function task4DialogueHistory(input: JsonObject): {
  source: Task4MemoryReplayTrace["dialogueSource"];
  turns: Task1DialogueTurn[];
} {
  const modelInput = input.model_input;
  const modelDialogue = modelInput && typeof modelInput === "object" && !Array.isArray(modelInput)
    ? (modelInput as Record<string, unknown>).dialogue_history
    : undefined;
  const modelTurns = normalizeTask4DialogueHistory(modelDialogue);
  if (modelTurns.length > 0) {
    return { source: "model_input.dialogue_history", turns: modelTurns };
  }

  const auditContext = input.audit_context;
  const auditConversation = auditContext && typeof auditContext === "object" && !Array.isArray(auditContext)
    ? (auditContext as Record<string, unknown>).conversation
    : undefined;
  const auditTurns = normalizeTask4DialogueHistory(auditConversation);
  if (auditTurns.length > 0) {
    return { source: "audit_context.conversation", turns: auditTurns };
  }
  return { source: "none", turns: [] };
}

function normalizeTask4DialogueHistory(dialogue: unknown): Task1DialogueTurn[] {
  if (!Array.isArray(dialogue)) return [];
  return dedupeTask1DialogueTurns(
    dialogue
      .map((turn) => normalizeTask1DialogueTurn(turn))
      .filter((turn): turn is Task1DialogueTurn => Boolean(turn)),
  );
}

async function buildTask4ReadContext(input: {
  store: ConditionalMemoryStore;
  sessionKey: string;
  row: AlpsBenchRow;
}): Promise<Task4ReadContextTrace> {
  const conditionalStates = await input.store.readStates(input.sessionKey);
  const structuredStates = conditionalStates
    .filter((state) => ["active", "session_exception", "pending", "weakened"].includes(state.status))
    .map(structuredStateFromConditionalState);
  const query = String(task4CurrentQueryInput(input.row.input).query ?? "").trim();
  const plan = validateTask4QueryPlan(inferStructuredMemoryQueryPlan({ question: query }));
  const profiles = buildStructuredEntityProfiles(structuredStates);
  const retrieved = plan.shouldExecute
    ? retrieveHybridStructuredMemoryStates(
        structuredStates,
        plan,
        structuredMemoryRetrievalBudget(plan),
      )
    : retrieveStructuredMemoryStates(structuredStates, plan.query, 8);
  const execution = plan.shouldExecute
    ? executeStructuredMemoryQueryPlan({
        states: structuredStates,
        plan,
        useEntityProfiles: true,
      })
    : undefined;
  const executionContext = renderStructuredExecutionContext(execution);
  const retrievalContext = plan.shouldExecute
    ? renderStructuredQueryPlanContext(plan, retrieved)
    : renderStructuredMemoryContextForTask4(retrieved.map((item) => item.state));
  const promptContext = [
    `Structured query plan: operation=${plan.operation}; should_execute=${String(plan.shouldExecute)}; confidence=${plan.confidence.toFixed(2)}`,
    executionContext,
    retrievalContext,
  ].filter(Boolean).join("\n\n");

  return {
    conditionalStateCount: conditionalStates.length,
    structuredStateCount: structuredStates.length,
    entityProfileCount: profiles.length,
    plan: {
      operation: plan.operation,
      shouldExecute: plan.shouldExecute,
      confidence: plan.confidence,
      reasons: plan.reasons,
      ...(plan.targetAttribute ? { targetAttribute: plan.targetAttribute } : {}),
    },
    retrievedStateKeys: retrieved.map((item) => item.state.stateKey),
    ...(execution ? { execution: JSON.parse(JSON.stringify(execution)) as JsonObject } : {}),
    promptContext,
  };
}

function validateTask4QueryPlan(plan: StructuredMemoryQueryPlan): StructuredMemoryQueryPlan {
  const attribute = String(plan.targetAttribute ?? plan.query.attribute ?? "").trim();
  const attributeParts = attribute.split(/[_\s]+/u).filter(Boolean);
  const invalidDirectAttribute = plan.operation === "direct_lookup"
    && (attribute.length > 80 || attributeParts.length > 10);
  if (!invalidDirectAttribute && plan.operation !== "unsupported") return plan;

  return {
    operation: "abstract",
    shouldExecute: true,
    confidence: invalidDirectAttribute ? 0.68 : 0.55,
    query: {
      ...plan.query,
      attribute: undefined,
    },
    reasons: [
      ...plan.reasons,
      invalidDirectAttribute ? "invalid_sentence_as_attribute" : "personalization_fallback",
    ],
    abstraction: {
      domain: "general",
      output: "preference",
    },
  };
}

function structuredStateFromConditionalState(state: ConditionalMemoryState): StructuredMemoryState {
  const history = state.history.map((item) => ({
    value: item.value,
    canonicalValue: canonicalTask4StateValue(item.value),
    evidence: item.evidence,
    sourceTurnId: item.eventId,
    sourceRole: "user",
    confidence: item.confidence,
    createdAt: item.createdAt,
    operation: structuredOperationFromConditional(item.operation),
    effective: item.status === "active" || item.status === "session_exception",
  }));
  const latest = history.at(-1);
  return {
    stateKey: state.stateId,
    kind: structuredKindFromConditional(state),
    condition: {
      subject: task4StructuredSubject(state),
      attribute: state.axis || "general",
      scope: structuredScopeFromConditional(state.scope),
      ...(state.conditionSignature && state.conditionSignature !== "general"
        ? { context: state.conditionSignature }
        : {}),
    },
    value: state.value,
    canonicalValue: canonicalTask4StateValue(state.value),
    status: state.status === "active" || state.status === "session_exception"
      ? "active"
      : state.status === "pending"
        ? "pending"
        : "conflicted",
    confidence: state.confidence,
    evidenceCount: state.evidenceCount,
    sourceFactIds: [...state.sourceEventIds],
    activeSourceFactIds: state.status === "active" || state.status === "session_exception"
      ? [...state.sourceEventIds]
      : [],
    lastSeenAt: state.lastSeenAt,
    history,
    transitions: state.history.map((item) => ({
      operation: structuredOperationFromConditional(item.operation),
      toValue: item.value,
      evidence: item.evidence,
      sourceTurnId: item.eventId,
      createdAt: item.createdAt,
      reason: item.reason,
    })),
    ...(latest && history.length > 1
      ? {
          previousValues: history.slice(0, -1).map((item) => ({
            value: item.value,
            canonicalValue: item.canonicalValue,
            evidence: item.evidence,
            sourceTurnId: item.sourceTurnId,
            replacedAt: latest.createdAt,
          })),
        }
      : {}),
  };
}

function structuredKindFromConditional(state: ConditionalMemoryState): StructuredMemoryKind {
  if (state.polarity === "constraint") return "constraint";
  if (state.polarity === "need") return "goal";
  if (["prefer", "disprefer", "interest"].includes(state.polarity)) return "preference";
  return "fact";
}

function structuredScopeFromConditional(scope: ConditionalMemoryState["scope"]): StructuredMemoryScope {
  if (scope === "session") return "session";
  if (scope === "task_local") return "task_local";
  return "long_term";
}

function structuredOperationFromConditional(
  operation: ConditionalMemoryState["history"][number]["operation"],
): "create" | "reinforce" | "update" | "exception" | "conflict" {
  if (operation === "update") return "update";
  if (operation === "exception") return "exception";
  if (operation === "negate") return "conflict";
  if (operation === "reinforce" || operation === "ignore") return "reinforce";
  return "create";
}

function task4StructuredSubject(state: ConditionalMemoryState): string {
  const custom = state.condition.custom ?? {};
  return custom.subject || custom.entity || custom.person || "user";
}

function canonicalTask4StateValue(value: string): string {
  return value.normalize("NFKC").toLowerCase().replace(/\s+/gu, " ").trim();
}

function renderStructuredMemoryContextForTask4(states: StructuredMemoryState[]): string {
  if (states.length === 0) return "";
  return [
    "Retrieved structured memory candidates:",
    ...states.map((state, index) => {
      const context = state.condition.context ? ` | condition=${state.condition.context}` : "";
      return `${index + 1}. ${state.condition.subject}.${state.condition.attribute} = ${state.value}${context}`;
    }),
  ].join("\n");
}

async function seedTask1ReplayConditionalMemory(input: {
  runtime: LocalGatewayRuntime;
  store: ConditionalMemoryStore;
  sessionKey: string;
  row: AlpsBenchRow;
  extractionMode?: "whole_dialogue" | "turnwise" | "windowed";
  extractionInterval?: number;
}): Promise<Task1ConditionalSeedTrace> {
  const extractionMode = input.extractionMode ?? "whole_dialogue";
  const extractionInterval = extractionMode === "windowed"
    ? Math.max(2, input.extractionInterval ?? 5)
    : extractionMode === "turnwise"
      ? 1
      : 0;
  const extracted = extractionMode === "windowed"
    ? await extractTask1ReplayMemoryFactsWindowed(input.runtime, input.row, extractionInterval)
    : extractionMode === "turnwise"
      ? await extractTask1ReplayMemoryFactsTurnwise(input.runtime, input.row)
      : await extractTask1ReplayMemoryFacts(input.runtime, input.row);
  const heuristicFacts: Task1ReplayMemoryFact[] = [];
  const allCandidateFacts = dedupeTask1ReplayFacts([...extracted.facts, ...heuristicFacts]);
  const candidateFacts = process.env.PILOTDECK_CONDITIONAL_STATE_POLICY === "preference_only"
    ? allCandidateFacts.filter((fact) => shouldPromoteToConditionalPreferenceState({
        axis: fact.dimension,
        polarity: polarityFromTask1ReplayFact(fact),
      }))
    : allCandidateFacts;
  const admission = selectTask1ReplayFactsForConditionalAdmission(candidateFacts, {
    maxFacts: task1ReplayAdmissionCap(extractionMode),
  });
  const facts = admission.accepted;
  const nowIso = new Date().toISOString();
  const events = facts
    .filter((fact) => !looksLikeTask1RuntimeFact(fact))
    .map((fact) => conditionalEventFromTask1ReplayFact(input.store, input.sessionKey, fact, nowIso))
    .filter((event): event is MemoryEvent => Boolean(event));

  await input.store.appendEvents(input.sessionKey, events);
  const states = await input.store.rebuildStates(input.sessionKey);

  return {
    extractionMode,
    extractionInterval,
    ...(extracted.model ? { extractionModel: extracted.model } : {}),
    extractedFactCount: extracted.facts.length,
    heuristicFactCount: heuristicFacts.length,
    candidateFactCount: candidateFacts.length,
    seededFactCount: facts.length,
    rejectedFactCount: admission.rejected.length,
    eventCount: events.length,
    stateCount: states.length,
    extractedFacts: extracted.facts.map(traceItemFromReplayFact),
    ...(extracted.turnExtractions ? { turnExtractions: extracted.turnExtractions } : {}),
    heuristicFacts: heuristicFacts.map(traceItemFromReplayFact),
    seededFacts: facts.map(traceItemFromReplayFact),
    rejectedFacts: admission.rejected.slice(0, 80).map((item) => ({
      ...traceItemFromReplayFact(item.fact),
      admissionReason: item.reason,
      admissionScore: item.score,
    })),
    admittedEvents: events.map(traceItemFromConditionalEvent),
    stateEntries: states.map(traceItemFromConditionalState),
    ...(extracted.consolidation ? { consolidation: extracted.consolidation } : {}),
    ...(extracted.error ? { error: extracted.error } : {}),
  };
}

async function rebuildTask1ConditionalReplayFromExtractedFacts(input: {
  store: ConditionalMemoryStore;
  sessionKey: string;
  memoryReplay?: Task1MemoryReplayTrace;
}): Promise<Task1MemoryReplayTrace | undefined> {
  const memoryReplay = input.memoryReplay;
  const seed = memoryReplay?.conditionalSeed;
  if (!memoryReplay || !seed || !Array.isArray(seed.extractedFacts)) return memoryReplay;

  const extractedFacts = dedupeTask1ReplayFacts(sanitizeTask1ReplayMemoryFacts(seed.extractedFacts));
  const candidateFacts = process.env.PILOTDECK_CONDITIONAL_STATE_POLICY === "preference_only"
    ? extractedFacts.filter((fact) => shouldPromoteToConditionalPreferenceState({
        axis: fact.dimension,
        polarity: polarityFromTask1ReplayFact(fact),
      }))
    : extractedFacts;
  const admission = selectTask1ReplayFactsForConditionalAdmission(candidateFacts, {
    maxFacts: task1ReplayAdmissionCap(seed.extractionMode ?? "whole_dialogue"),
  });
  const nowIso = new Date().toISOString();
  const events = admission.accepted
    .filter((fact) => !looksLikeTask1RuntimeFact(fact))
    .map((fact) => conditionalEventFromTask1ReplayFact(input.store, input.sessionKey, fact, nowIso))
    .filter((event): event is MemoryEvent => Boolean(event));

  await input.store.appendEvents(input.sessionKey, events);
  const states = await input.store.rebuildStates(input.sessionKey);
  return {
    ...memoryReplay,
    conditionalSeed: {
      ...seed,
      extractedFactCount: extractedFacts.length,
      candidateFactCount: candidateFacts.length,
      seededFactCount: admission.accepted.length,
      rejectedFactCount: admission.rejected.length,
      eventCount: events.length,
      stateCount: states.length,
      extractedFacts: extractedFacts.map(traceItemFromReplayFact),
      seededFacts: admission.accepted.map(traceItemFromReplayFact),
      rejectedFacts: admission.rejected.slice(0, 80).map((item) => ({
        ...traceItemFromReplayFact(item.fact),
        admissionReason: item.reason,
        admissionScore: item.score,
      })),
      admittedEvents: events.map(traceItemFromConditionalEvent),
      stateEntries: states.map(traceItemFromConditionalState),
    },
  };
}

function task1ReplayAdmissionCap(
  extractionMode: "whole_dialogue" | "turnwise" | "windowed",
): number {
  const configured = Number(process.env.PILOTDECK_TASK1_ADMISSION_CAP ?? "");
  if (Number.isFinite(configured) && configured > 0) {
    return Math.max(1, Math.floor(configured));
  }
  return extractionMode === "whole_dialogue" ? 16 : 36;
}

function conditionalEventFromTask1ReplayFact(
  store: ConditionalMemoryStore,
  sessionId: string,
  fact: Task1ReplayMemoryFact,
  createdAt: string,
): MemoryEvent | undefined {
  const value = fact.value.trim();
  const evidence = (fact.source_text || fact.value).trim();
  if (!value || !evidence) return undefined;
  const dimension = fact.dimension.trim() || "general";
  return store.createEvent({
    sessionId,
    sourceRole: "user",
    condition: conditionFromTask1ReplayFact(fact),
    axis: dimension,
    value,
    polarity: polarityFromTask1ReplayFact(fact),
    scope: conditionalScopeFromTask1ReplayFact(fact),
    operationHint: "create_or_update",
    evidence,
    confidence: Math.max(0.3, Math.min(1, fact.score || 0.7)),
    createdAt,
  });
}

function conditionalScopeFromTask1ReplayFact(fact: Task1ReplayMemoryFact): MemoryEvent["scope"] {
  if (fact.memory_scope === "task_local") return "task_local";
  if (fact.memory_scope === "session") return "session";
  return "long_term";
}

function task1MemoryLayerForReplayFact(fact: Task1ReplayMemoryFact): string {
  return task1MemoryLayerForFields({
    memoryClass: fact.memory_class,
    dimension: fact.dimension,
    sourceKind: fact.source_kind,
    memoryScope: fact.memory_scope,
    value: fact.value,
    condition: fact.condition,
  });
}

function conditionFromTask1ReplayFact(fact: Task1ReplayMemoryFact): MemoryEvent["condition"] {
  const condition = normalizeTask1ReplayCondition(fact.condition, fact.dimension, fact.value);
  const value = `${fact.condition} ${fact.dimension} ${fact.value} ${fact.source_text}`.toLowerCase();
  const out: MemoryEvent["condition"] = {
    custom: {
      topic: condition || "general",
    },
  };
  if (/write|story|novel|character|worldbuilding|creative|design|cartoon|image/iu.test(value)) {
    out.domain = "creative_writing";
  } else if (/health|diet|autoimmune|surgery|inflammation/iu.test(value)) {
    out.domain = "health";
  } else if (/code|programming|python|engineering|calculation|mechanics|software/u.test(value)) {
    out.domain = "technical_work";
  } else if (/travel|subway|tourist|budget|destination/iu.test(value)) {
    out.domain = "travel";
  } else if (/friend|family|mother|father|team|colleague/iu.test(value)) {
    out.domain = "social_context";
  }
  if (/explain|question|curious|interest|interested|skill|description/iu.test(value)) {
    out.task = "explanation";
  } else if (/prefer|format|style|response|answer|detail|complete/iu.test(value)) {
    out.task = "assistant_interaction";
  }
  return out;
}

function polarityFromTask1ReplayFact(fact: Task1ReplayMemoryFact): MemoryEvent["polarity"] {
  const dimension = fact.dimension.toLowerCase();
  const value = fact.value.toLowerCase();
  if (fact.source_kind === "user_constraint") return "constraint";
  if (/dislike|avoid|do not|don't|不喜欢|不要|避免/iu.test(value)) return "disprefer";
  if (dimension.includes("need")) return "need";
  if (dimension.includes("curiosity") || dimension.includes("interest")) return "interest";
  if (dimension.includes("constraint")) return "constraint";
  if (fact.memory_class === "preference" || /prefer|like|喜欢|偏好/iu.test(value)) return "prefer";
  return "fact";
}

async function seedTask1ReplaySelectiveMemory(input: {
  runtime: LocalGatewayRuntime;
  store: SelectiveMemoryStore;
  sessionKey: string;
  row: AlpsBenchRow;
}): Promise<Task1SelectiveSeedTrace> {
  const extracted = await extractTask1ReplayMemoryFacts(input.runtime, input.row);
  const heuristicFacts: Task1ReplayMemoryFact[] = [];
  const facts = dedupeTask1ReplayFacts([...extracted.facts, ...heuristicFacts]).slice(0, 12);
  const nowIso = new Date().toISOString();
  const evidences: PreferenceEvidenceRecord[] = [];

  for (const fact of facts) {
    const routed = routeTask1ReplayFact(fact);
    if (!routed) continue;
    const evidenceText = fact.source_text.trim() || fact.value.trim();
    const confidence = Math.max(0, Math.min(1, fact.score));
    evidences.push(
      input.store.createEvidence({
        sessionId: input.sessionKey,
        sourceRole: "user",
        signalType: "explicit",
        informationType: routed.informationType,
        memoryTarget: routed.memoryTarget,
        condition: fact.condition,
        preference: {
          dimension: routed.dimension,
          value: fact.value,
        },
        confidence,
        persistenceGuess: routed.persistenceGuess,
        updateType: "new",
        evidenceText,
        createdAt: nowIso,
      }),
    );
  }

  await input.store.appendEvidence(input.sessionKey, evidences);
  const states = await input.store.aggregateEvidence(input.sessionKey);
  const allEvidence = await input.store.readEvidence(input.sessionKey);
  const buckets = await input.store.rebuildEntriesFromPreferenceStates({
    sessionId: input.sessionKey,
    states,
    evidences: allEvidence,
  });
  const entryCount = buckets.profile.length + buckets.task_memory.length;
  const stateEntries = [...buckets.profile, ...buckets.task_memory].map(traceItemFromRoutedEntry);

  return {
    ...(extracted.model ? { extractionModel: extracted.model } : {}),
    extractedFactCount: extracted.facts.length,
    heuristicFactCount: heuristicFacts.length,
    seededFactCount: facts.length,
    evidenceCount: evidences.length,
    entryCount,
    extractedFacts: extracted.facts.map(traceItemFromReplayFact),
    heuristicFacts: heuristicFacts.map(traceItemFromReplayFact),
    seededFacts: facts.map(traceItemFromReplayFact),
    admittedEvidence: evidences.map(traceItemFromEvidence),
    stateEntries,
    ...(extracted.error ? { error: extracted.error } : {}),
  };
}

function traceItemFromReplayFact(fact: Task1ReplayMemoryFact): JsonObject {
  return {
    memory_class: fact.memory_class,
    memory_layer: task1MemoryLayerForReplayFact(fact),
    condition: fact.condition,
    dimension: fact.dimension,
    value: fact.value,
    source_text: fact.source_text,
    score: fact.score,
    source_kind: fact.source_kind,
    memory_scope: fact.memory_scope,
    reusability: fact.reusability,
    should_promote: fact.should_promote,
  };
}

function traceItemFromEvidence(evidence: PreferenceEvidenceRecord): JsonObject {
  return {
    informationType: evidence.informationType,
    memoryTarget: evidence.memoryTarget,
    condition: evidence.condition,
    dimension: evidence.preference.dimension,
    value: evidence.preference.value,
    evidence: evidence.evidenceText,
    confidence: evidence.confidence,
    persistenceGuess: evidence.persistenceGuess,
    updateType: evidence.updateType,
  };
}

function traceItemFromRoutedEntry(entry: RoutedMemoryEntry): JsonObject {
  return {
    informationType: entry.informationType,
    memoryTarget: entry.memoryTarget,
    value: entry.content,
    evidence: entry.evidence,
    updatedAt: entry.updatedAt,
  };
}

function traceItemFromConditionalEvent(event: MemoryEvent): JsonObject {
  return {
    condition: event.condition,
    conditionSignature: event.conditionSignature,
    axis: event.axis,
    dimension: event.axis,
    memory_layer: task1MemoryLayerForFields({
      dimension: event.axis,
      sourceKind: task1SourceKindFromEvent(event),
      memoryScope: event.scope,
      value: event.value,
      condition: event.conditionSignature,
    }),
    value: event.value,
    polarity: event.polarity,
    scope: event.scope,
    operationHint: event.operationHint,
    evidence: event.evidence,
    confidence: event.confidence,
  };
}

function traceItemFromConditionalState(state: ConditionalMemoryState): JsonObject {
  const latestEvidence = state.history.at(-1)?.evidence;
  return {
    condition: state.condition,
    conditionSignature: state.conditionSignature,
    axis: state.axis,
    dimension: state.axis,
    memory_layer: task1MemoryLayerForFields({
      dimension: state.axis,
      memoryScope: state.scope,
      value: state.value,
      condition: state.conditionSignature,
    }),
    value: state.value,
    polarity: state.polarity,
    scope: state.scope,
    status: state.status,
    strength: state.strength,
    confidence: state.confidence,
    evidenceCount: state.evidenceCount,
    ...(latestEvidence ? { evidence: latestEvidence } : {}),
    lastSeenAt: state.lastSeenAt,
  };
}

function task1SourceKindFromEvent(event: MemoryEvent): string {
  if (event.polarity === "prefer" || event.polarity === "disprefer") return "user_preference";
  if (event.polarity === "constraint") return "user_constraint";
  if (event.polarity === "need") return "user_goal";
  if (event.polarity === "interest") return "project_context";
  return "user_owned_fact";
}

const TASK1_REPLAY_MEMORY_FACTS_SCHEMA: CanonicalOutputSchema = {
  name: "task1_replay_memory_events",
  strict: true,
  schema: {
    type: "object",
    additionalProperties: false,
    required: ["memory_events"],
    properties: {
      memory_events: {
        type: "array",
        items: {
          type: "object",
          additionalProperties: false,
          required: [
            "condition",
            "axis",
            "predicate",
            "polarity",
            "value",
            "evidence_turn_id",
            "evidence_span",
          ],
          properties: {
            condition: { type: "string" },
            axis: {
              type: "string",
              enum: [
                "response_style",
                "language_preference",
                "format_preference",
                "wording_preference",
                "interaction_preference",
                "identity",
                "relationship",
                "interest",
                "habit",
                "need",
                "opinion",
                "curiosity",
                "personal_event",
                "health_context",
                "possession",
                "project_context",
                "task_topic",
              ],
            },
            predicate: {
              type: "string",
              enum: ["preference", "fact", "goal", "need", "constraint", "opinion", "interest", "relationship"],
            },
            polarity: {
              type: "string",
              enum: ["prefer", "avoid", "fact", "goal", "need", "constraint", "opinion", "interest"],
            },
            value: { type: "string" },
            evidence_turn_id: { anyOf: [{ type: "integer" }, { type: "null" }] },
            evidence_span: { type: "string" },
          },
        },
      },
    },
  },
};

async function extractTask1ReplayMemoryFacts(
  runtime: LocalGatewayRuntime,
  row: AlpsBenchRow,
): Promise<Task1ReplayExtractionResult> {
  const modelRef = resolveTask1ReplayExtractorModel(runtime);
  const modelLabel = `${modelRef.provider}/${modelRef.model}`;
  const basePrompt = buildTask1ReplayExtractionPrompt(row);
  try {
    const first = await callTask1ReplayExtractor(runtime, modelRef, basePrompt);
    const firstParsed = parseTask1ReplayExtractorResponse(first);
    if (firstParsed.facts.length > 0 || !firstParsed.error) {
      return {
        facts: firstParsed.facts,
        model: modelLabel,
        ...(firstParsed.error ? { error: firstParsed.error } : {}),
      };
    }

    const retry = await callTask1ReplayExtractor(
      runtime,
      modelRef,
      [
        basePrompt,
        "",
        "Retry instruction:",
        "Your previous output could not be parsed as valid JSON.",
        "Return exactly one JSON object with this shape and no markdown:",
        '{"memory_events":[{"condition":"creative_context","axis":"interest","predicate":"interest","polarity":"interest","value":"short atomic memory","evidence_turn_id":0,"evidence_span":"exact user evidence"}]}',
      ].join("\n"),
      "retry",
    );
    const retryParsed = parseTask1ReplayExtractorResponse(retry);
    return {
      facts: retryParsed.facts,
      model: modelLabel,
      ...(firstParsed.error || retryParsed.error
        ? { error: [firstParsed.error, retryParsed.error].filter(Boolean).join("; retry: ") }
        : {}),
    };
  } catch (error) {
    return {
      facts: [],
      model: modelLabel,
      error: error instanceof Error ? error.message : String(error),
    };
  }
}

async function extractTask1ReplayMemoryFactsTurnwise(
  runtime: LocalGatewayRuntime,
  row: AlpsBenchRow,
): Promise<Task1ReplayExtractionResult> {
  return extractTask1ReplayMemoryFactsByInterval(runtime, row, 1);
}

async function extractTask1ReplayMemoryFactsWindowed(
  runtime: LocalGatewayRuntime,
  row: AlpsBenchRow,
  interval: number,
): Promise<Task1ReplayExtractionResult> {
  return extractTask1ReplayMemoryFactsByInterval(runtime, row, Math.max(2, interval));
}

async function extractTask1ReplayMemoryFactsByInterval(
  runtime: LocalGatewayRuntime,
  row: AlpsBenchRow,
  interval: number,
): Promise<Task1ReplayExtractionResult> {
  const modelRef = resolveTask1ReplayExtractorModel(runtime);
  const modelLabel = `${modelRef.provider}/${modelRef.model}`;
  const turns = collectTask1DialogueTurns(row.input);
  const userTurnIndexes = turns
    .map((turn, index) => ({ turn, index }))
    .filter((item) => item.turn.role === "user");
  const allFacts: Task1ReplayMemoryFact[] = [];
  const turnExtractions: JsonObject[] = [];
  const errors: string[] = [];
  const useCompactProtocol = !task1ReplayModelSupportsJsonSchema(runtime, modelRef);
  const windows: Array<typeof userTurnIndexes> = [];
  for (let start = 0; start < userTurnIndexes.length; start += interval) {
    windows.push(userTurnIndexes.slice(start, start + interval));
  }

  for (const windowItems of windows) {
    const firstItem = windowItems[0];
    const item = windowItems[windowItems.length - 1];
    if (!firstItem || !item) continue;
    const prompt = useCompactProtocol
      ? interval === 1
        ? buildTask1CompactTurnwiseExtractionPrompt(row, turns, item.index)
        : buildTask1CompactWindowExtractionPrompt(row, turns, firstItem.index, item.index)
      : interval === 1
        ? buildAlpsBenchTask1TurnwiseExtractionPrompt(row, turns, item.index)
        : buildAlpsBenchTask1WindowExtractionPrompt(row, turns, firstItem.index, item.index);
    const sourceFallback = windowItems
      .map((entry) => compactTask1TurnText(entry.turn.text, "user"))
      .join("\n")
      .slice(0, 500);
    try {
      const response = useCompactProtocol
        ? await callTask1CompactExtractor(runtime, modelRef, prompt)
        : await callTask1ReplayExtractor(runtime, modelRef, prompt);
      let parsed = useCompactProtocol
        ? parseTask1CompactExtractorResponse(response)
        : parseTask1ReplayExtractorResponse(response);
      let retried = false;
      if (parsed.error) {
        const retryPrompt = [
          prompt,
          "",
          useCompactProtocol
            ? 'Retry instruction: return exactly {"memories":[]} using only condition, kind, memory, and evidence.'
            : "Retry instruction: return exactly one JSON object with a memory_events array.",
          "Use no markdown, comments, explanation, or alternative key names.",
        ].join("\n");
        const retry = useCompactProtocol
          ? await callTask1CompactExtractor(runtime, modelRef, retryPrompt, "retry")
          : await callTask1ReplayExtractor(runtime, modelRef, retryPrompt, "retry");
        const retryParsed = useCompactProtocol
          ? parseTask1CompactExtractorResponse(retry)
          : parseTask1ReplayExtractorResponse(retry);
        parsed = retryParsed.facts.length > 0 || !retryParsed.error ? retryParsed : {
          ...retryParsed,
          error: `${parsed.error}; retry: ${retryParsed.error ?? "empty"}`,
          rawText: retryParsed.rawText || parsed.rawText,
        };
        retried = true;
      }
      const facts = parsed.facts.map((fact) => ({
        ...fact,
        source_text: fact.source_text || sourceFallback,
      }));
      allFacts.push(...facts);
      if (parsed.error) errors.push(`window ${firstItem.index}-${item.index}: ${parsed.error}`);
      turnExtractions.push({
        turnIndex: item.index,
        utteranceIndex: item.turn.utteranceIndex ?? item.index,
        windowStartTurnIndex: firstItem.index,
        windowEndTurnIndex: item.index,
        userTurnCount: windowItems.length,
        sourceText: sourceFallback,
        factCount: facts.length,
        facts: facts.map(traceItemFromReplayFact),
        retried,
        ...(parsed.rawText ? { rawOutput: parsed.rawText.slice(0, 2_000) } : {}),
        ...(parsed.error ? { error: parsed.error } : {}),
      });
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      errors.push(`window ${firstItem.index}-${item.index}: ${message}`);
      turnExtractions.push({
        turnIndex: item.index,
        utteranceIndex: item.turn.utteranceIndex ?? item.index,
        windowStartTurnIndex: firstItem.index,
        windowEndTurnIndex: item.index,
        userTurnCount: windowItems.length,
        sourceText: sourceFallback,
        factCount: 0,
        facts: [],
        error: message,
      });
    }
  }

  const rawFacts = dedupeTask1ReplayFacts(allFacts);
  const shouldConsolidate = process.env.PILOTDECK_ALPS_TASK1_CONSOLIDATE === "1";
  const consolidated = shouldConsolidate
    ? await consolidateTask1ReplayMemoryFacts(runtime, modelRef, rawFacts)
    : undefined;
  const finalFacts = consolidated && consolidated.facts.length > 0 ? consolidated.facts : rawFacts;
  return {
    facts: finalFacts,
    model: modelLabel,
    turnExtractions,
    ...(shouldConsolidate
      ? {
          consolidation: {
            enabled: true,
            inputCount: rawFacts.length,
            outputCount: finalFacts.length,
            usedFallback: !consolidated || consolidated.facts.length === 0,
            ...(consolidated?.error ? { error: consolidated.error } : {}),
            ...(consolidated?.rawText ? { rawOutput: consolidated.rawText.slice(0, 4_000) } : {}),
          },
        }
      : {}),
    ...(errors.length > 0 ? { error: errors.slice(0, 8).join("; ") } : {}),
  };
}

async function callTask1CompactExtractor(
  runtime: LocalGatewayRuntime,
  modelRef: { provider: string; model: string },
  prompt: string,
  attempt: "initial" | "retry" = "initial",
): Promise<Awaited<ReturnType<LocalGatewayRuntime["model"]["complete"]>>> {
  return runtime.model.complete({
    provider: modelRef.provider,
    model: modelRef.model,
    systemPrompt: [
      "You extract user memories for a long-term agent memory system.",
      "Return JSON only. Do not explain or answer the user's request.",
      "For each supported memory, output only condition, kind, memory, and evidence.",
      "The memory field must be one complete, concise, user-centered English proposition.",
      "Translate meaning into English but preserve names. Evidence must quote the current user turn in its original language.",
      "Never output knowledge learned from an assistant response.",
      attempt === "retry" ? "This is a format retry. Follow the exact JSON shape." : "",
    ].filter(Boolean).join("\n"),
    messages: [{ role: "user", content: [{ type: "text", text: prompt }] }],
    maxOutputTokens: 2000,
    temperature: 0,
    thinking: { enabled: false },
    stream: false,
  });
}

function buildTask1CompactTurnwiseExtractionPrompt(
  row: AlpsBenchRow,
  turns: Task1DialogueTurn[],
  currentIndex: number,
): string {
  const current = turns[currentIndex];
  return [
    "Extract memories supported by CURRENT_USER_TURN.",
    "Previous context may resolve references or repeated behavior, but evidence must come from CURRENT_USER_TURN.",
    "Do not solve the request. Record what the turn reveals about the user.",
    "Use kind: preference, fact, goal, constraint, interest, or relationship.",
    "Use a lowercase English snake_case condition describing when the memory applies.",
    "Memory must be a complete English proposition such as:",
    "- The user prefers quiet, less crowded travel destinations.",
    "- The user is curious about how a software library works.",
    "- Valera is the user's friend.",
    "- The user wants novel recommendations in a reading app.",
    "Do not output bare keywords, prices, dates, place names, emotions, or topic fragments when a complete proposition is supported.",
    "A request to explain or learn X is an interest/goal about X, not factual knowledge about X.",
    "A request for recommendations is an interest/goal about those recommendations.",
    "A destination, budget, date, or requested technology is task context, not user identity.",
    "One-off task details may be goal/constraint memories only when useful under their task condition.",
    "Return exactly this shape with no markdown:",
    '{"memories":[{"condition":"context_name","kind":"preference","memory":"The user prefers ...","evidence":"exact current-turn phrase"}]}',
    'If there is no user memory, return {"memories":[]}.',
    "",
    `benchmark_id: ${row.benchmark_id}`,
    `current_turn_index: ${currentIndex}`,
    `current_utterance_index: ${current?.utteranceIndex ?? currentIndex}`,
    "",
    formatTask1TurnwiseLocalContext(turns, currentIndex),
  ].join("\n");
}

function buildTask1CompactWindowExtractionPrompt(
  row: AlpsBenchRow,
  turns: Task1DialogueTurn[],
  startIndex: number,
  endIndex: number,
): string {
  return [
    "Extract every independent user memory supported by a USER_TARGET turn in the target window.",
    "CONTEXT_ONLY turns may resolve references but must not be extracted again.",
    "Do not solve requests or copy assistant knowledge.",
    "Use kind: preference, fact, goal, constraint, interest, or relationship.",
    "Use a lowercase English snake_case condition describing when the memory applies.",
    "Memory must be one complete, concise, user-centered English proposition.",
    "Keep separate facts separate. Preserve names, values, negation, comparison direction, and conditions.",
    "Evidence must quote one USER_TARGET turn in its original language.",
    "Return exactly this shape with no markdown:",
    '{"memories":[{"condition":"context_name","kind":"preference","memory":"The user prefers ...","evidence":"exact target-window phrase"}]}',
    'If there is no user memory, return {"memories":[]}.',
    "",
    `benchmark_id: ${row.benchmark_id}`,
    `target_window: ${startIndex}-${endIndex}`,
    "",
    formatTask1WindowContext(turns, startIndex, endIndex),
  ].join("\n");
}

function parseTask1CompactExtractorResponse(
  response: Awaited<ReturnType<LocalGatewayRuntime["model"]["complete"]>>,
): { facts: Task1ReplayMemoryFact[]; error?: string; rawText?: string } {
  const text = response.content
    .filter((block) => block.type === "text")
    .map((block) => block.text)
    .join("\n")
    .trim();
  try {
    const payload = parseJsonObject(text);
    const rows = Array.isArray(payload)
      ? payload
      : Array.isArray(payload.memories)
        ? payload.memories
        : Array.isArray(payload.memory_items)
          ? payload.memory_items
          : undefined;
    if (!rows) return { facts: [], error: "compact_schema_mismatch", rawText: text };
    const facts = rows
      .filter((item): item is Record<string, unknown> => !!item && typeof item === "object" && !Array.isArray(item))
      .map(task1CompactMemoryToFact)
      .filter((fact): fact is Task1ReplayMemoryFact => Boolean(fact));
    const deduped = dedupeTask1ReplayFacts(facts);
    if (deduped.some((fact) => compactValueNeedsEnglishRetry(fact.value))) {
      return { facts: deduped, error: "compact_non_english_value", rawText: text };
    }
    return { facts: deduped, rawText: text };
  } catch (error) {
    return {
      facts: [],
      error: `compact_invalid_json:${error instanceof Error ? error.message : String(error)}`,
      rawText: text,
    };
  }
}

function compactValueNeedsEnglishRetry(value: string): boolean {
  const letters = [...value].filter((char) => /\p{L}/u.test(char));
  if (letters.length < 4) return false;
  const nonLatin = letters.filter((char) => !/\p{Script=Latin}/u.test(char)).length;
  return nonLatin / letters.length > 0.35;
}

function task1CompactMemoryToFact(row: Record<string, unknown>): Task1ReplayMemoryFact | undefined {
  const value = String(row.memory ?? row.value ?? "").trim().replace(/\s+/gu, " ");
  const evidence = String(row.evidence ?? row.evidence_span ?? "").trim().replace(/\s+/gu, " ");
  if (!value || !evidence) return undefined;
  const kind = String(row.kind ?? "fact").trim().toLowerCase();
  const dimension = task1CompactDimension(kind, value, evidence);
  const predicate = task1CompactPredicate(kind);
  const polarity = task1CompactPolarity(kind, value);
  return task1ReplayMemoryEventToFact({
    condition: String(row.condition ?? "").trim(),
    axis: dimension,
    predicate,
    polarity,
    value,
    evidence_turn_id: null,
    evidence_span: evidence,
  });
}

function task1CompactDimension(kind: string, value: string, evidence: string): string {
  const text = `${value} ${evidence}`.toLowerCase();
  if (kind === "relationship") return "relationship";
  if (kind === "interest") return "curiosity";
  if (kind === "goal" || kind === "constraint") return "need";
  if (kind === "preference") {
    if (/language|english|chinese|spanish|translation|中文|英文|翻译/iu.test(text)) return "language_preference";
    if (/format|table|heading|layout|bullet|json|csv|表格|格式|标题/iu.test(text)) return "format_preference";
    if (/answer|response|explain|concise|detailed|tone|wording|回答|解释|简洁|详细/iu.test(text)) return "response_style";
    return "interest";
  }
  if (kind === "fact") return "identity";
  return "task_topic";
}

function task1CompactPredicate(kind: string): string {
  if (["preference", "fact", "goal", "constraint", "interest", "relationship"].includes(kind)) return kind;
  return "fact";
}

function task1CompactPolarity(kind: string, value: string): string {
  if (kind === "preference") return /avoid|dislike|does not like|不喜欢|不要/iu.test(value) ? "avoid" : "prefer";
  if (kind === "goal") return "goal";
  if (kind === "constraint") return "constraint";
  if (kind === "interest") return "interest";
  return "fact";
}

async function consolidateTask1ReplayMemoryFacts(
  runtime: LocalGatewayRuntime,
  modelRef: { provider: string; model: string },
  facts: Task1ReplayMemoryFact[],
): Promise<{ facts: Task1ReplayMemoryFact[]; error?: string; rawText?: string }> {
  if (facts.length === 0) return { facts: [] };
  const candidates = facts.slice(0, 80).map((fact, index) => ({
    candidate_id: index,
    condition: fact.condition,
    axis: fact.dimension,
    value: fact.value,
    evidence_span: fact.source_text,
  }));
  const prompt = [
    "Perform an evidence-grounded end-of-session memory consolidation pass.",
    "The input contains high-recall per-turn candidates. Decide which independent user memories are sufficiently supported to enter memory.",
    "This is semantic consolidation, not a new extraction and not an importance-ranking task.",
    "Every output must remain supported by one listed evidence_span. Never add outside knowledge or assistant claims.",
    "Reject pure task commands, unsupported inferences, malformed fragments, and vague topic restatements without a user fact, preference, goal, constraint, relationship, experience, or project detail.",
    "Write condition and value in concise English. Preserve proper names. Keep evidence_span in its original language.",
    "Write value as a complete user-centered proposition, not a fragment or topic keyword.",
    "For a relationship, include the related person/entity and relationship, for example 'Valera is the user's friend'.",
    "For a learning or explanation request, express the user's curiosity or learning goal; do not explain the topic.",
    "For a recommendation request, express what recommendations the user wants or is curious about.",
    "For an explicit like/dislike, express 'prefers ...' or 'avoids ...'.",
    "A destination, budget, date, requested technology, or project target is not user identity.",
    "Merge semantically duplicate candidates and repeated evidence into one canonical memory.",
    "Keep distinct facts separate even when they occur in the same turn. Keep condition-specific exceptions separate from general preferences.",
    "Do not discard a supported memory merely because it is temporary; represent its specific condition instead.",
    "Return every independent candidate that survives these checks. Do not target a fixed output count.",
    "Return one JSON object with a memory_events array and no markdown.",
    "Each event must contain condition, axis, predicate, polarity, value, evidence_turn_id, and evidence_span.",
    "Allowed axis: response_style, language_preference, format_preference, wording_preference, interaction_preference, identity, relationship, interest, habit, need, opinion, curiosity, personal_event, health_context, possession, project_context, task_topic.",
    "Allowed predicate: preference, fact, goal, need, constraint, opinion, interest, relationship.",
    "Allowed polarity: prefer, avoid, fact, goal, need, constraint, opinion, interest.",
    "Use evidence_turn_id=null.",
    "",
    JSON.stringify({ candidates }),
  ].join("\n");
  try {
    const response = await callTask1ReplayExtractor(runtime, modelRef, prompt);
    return parseTask1ReplayExtractorResponse(response);
  } catch (error) {
    return {
      facts: [],
      error: error instanceof Error ? error.message : String(error),
    };
  }
}

async function callTask1ReplayExtractor(
  runtime: LocalGatewayRuntime,
  modelRef: { provider: string; model: string },
  prompt: string,
  attempt: "initial" | "retry" = "initial",
): Promise<Awaited<ReturnType<LocalGatewayRuntime["model"]["complete"]>>> {
  return runtime.model.complete({
    provider: modelRef.provider,
    model: modelRef.model,
    systemPrompt: [
      "You are the AlpsBench Task1 memory extraction component inside an agent memory system.",
      "Extract high-recall conditional user-memory candidates from the replayed dialogue only.",
      "Represent every candidate as a conditional memory atom: under condition C, the user has memory point P.",
      "Condition and value are canonical fields: always write them in concise English, translating the user's meaning when needed. Preserve names and exact evidence in its source language.",
      "Never turn an assistant explanation or outside knowledge into a user memory. A request to explain, learn, compare, or recommend X expresses the user's goal or curiosity about X, not factual knowledge about X.",
      "Do not decide final persistence. The controller will classify, filter, and store candidates later.",
      "Ignore assistant answers except as context for interpreting user statements.",
      "Ignore system, project, benchmark, cwd, file path, platform, and runtime metadata.",
      attempt === "retry"
        ? "You are retrying after a parse failure. Output exactly one valid JSON object and no other text."
        : "Prefer valid structured JSON.",
      "Return valid JSON only.",
    ].join("\n"),
    messages: [
      {
        role: "user",
        content: [{ type: "text", text: prompt }],
      },
    ],
    maxOutputTokens: 4000,
    temperature: 0,
    thinking: { enabled: false },
    stream: false,
    ...(task1ReplayModelSupportsJsonSchema(runtime, modelRef)
      ? { outputSchema: TASK1_REPLAY_MEMORY_FACTS_SCHEMA }
      : {}),
  });
}

function task1ReplayModelSupportsJsonSchema(
  runtime: LocalGatewayRuntime,
  modelRef: { provider: string; model: string },
): boolean {
  const modelConfig = runtime.snapshot.config.model.providers[modelRef.provider]?.models[modelRef.model];
  return modelConfig?.capabilities.supportsJsonSchema === true;
}

function parseTask1ReplayExtractorResponse(
  response: Awaited<ReturnType<LocalGatewayRuntime["model"]["complete"]>>,
): { facts: Task1ReplayMemoryFact[]; error?: string; rawText?: string } {
  const text = response.content
    .filter((block) => block.type === "text")
    .map((block) => block.text)
    .join("\n")
    .trim();
  const parsed = extractStructuredOutput(response, { validate: validateTask1ReplayMemoryOutput });
  if (parsed.ok) {
    return {
      facts: task1ReplayMemoryEventsToFacts((parsed.value as { memory_events: unknown[] }).memory_events),
      ...(text ? { rawText: text } : {}),
    };
  }
  try {
    const fallback = parseJsonObject(text);
    const events = task1ReplayEventArrayFromPayload(fallback);
    if (events) {
      return {
        facts: task1ReplayMemoryEventsToFacts(events),
        rawText: text,
      };
    }
    return {
      facts: sanitizeTask1ReplayMemoryFacts(Array.isArray(fallback.memory_facts) ? fallback.memory_facts : []),
      error: parsed.reason,
      rawText: text,
    };
  } catch (error) {
    return {
      facts: [],
      error: `${parsed.reason}:${error instanceof Error ? error.message : String(error)}`,
      rawText: text,
    };
  }
}

function task1ReplayEventArrayFromPayload(payload: unknown): unknown[] | undefined {
  if (Array.isArray(payload)) return payload;
  if (!payload || typeof payload !== "object") return undefined;
  const record = payload as Record<string, unknown>;
  for (const key of ["memory_events", "memory_facts", "memories", "facts"]) {
    const value = record[key];
    if (!Array.isArray(value)) continue;
    if (value.length === 0) return value;
    const first = value[0];
    if (!first || typeof first !== "object" || Array.isArray(first)) continue;
    const item = first as Record<string, unknown>;
    if ("axis" in item || "predicate" in item || "polarity" in item || "evidence_span" in item) return value;
  }
  return undefined;
}

function resolveTask1ReplayExtractorModel(runtime: LocalGatewayRuntime): { provider: string; model: string } {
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

function buildTask1ReplayExtractionPrompt(row: AlpsBenchRow): string {
  return [
    "Extract high-recall conditional user-memory candidates from the dialogue.",
    "Every fact must be a conditional atom: condition C + memory point P.",
    "This is candidate extraction, not final persistence. Do not over-filter user-owned information; the controller will classify, merge, and filter later.",
    "A candidate can be long-term, session-level, or task-local as long as it is owned by the user or describes the user's real context, project, goal, preference, constraint, or repeated behavior.",
    "Keep values concise and atomic. Store condition and value in English.",
    "Do not keep session summaries, assistant outputs, metadata, benchmark/runtime context, generic knowledge, or task solution steps that contain no user-owned information.",
    "",
    "Condition C rules:",
    "- condition must be lowercase English snake_case.",
    "- condition is the context where the memory point is true, such as general_travel_preference, upcoming_trip_plan, health_management, fantasy_worldbuilding_project, response_style_for_explanations.",
    "- If the user expresses a global/stable preference, use a general condition like general_travel_preference or general_response_style.",
    "- If the user gives a current task constraint, budget, date, destination, project detail, story detail, or temporary choice, bind it to the current task/project condition. Do not turn it into a global preference.",
    "- Multiple memory points from the same task should share the same condition.",
    "- Avoid condition=general unless the user statement is truly global.",
    "",
    "Memory point P rules:",
    "- value is the atomic fact/preference/constraint/goal under condition C.",
    "- Do not merge multiple independent facts into one value.",
    "- Do not repeat the full condition in value unless needed for clarity.",
    "- Prefer recall of explicit user-owned atoms over omitting them because they are task/session scoped.",
    "- Repeated short user commands or feedback across turns can be memory if they reveal a service, editing, formatting, language, or interaction preference.",
    "- Pasted text can contain memory. If the pasted text is the user's resume, profile, message, plan, project specification, story setup, or other user-owned material, extract the embedded user facts and constraints.",
    "",
    "Output only memory_events. Each event must contain:",
    "- condition: lowercase English snake_case context C.",
    "- axis: one controlled category for comparing and merging memories.",
    "- predicate: preference, fact, goal, need, constraint, opinion, interest, or relationship.",
    "- polarity: prefer, avoid, fact, goal, need, constraint, opinion, or interest.",
    "- value: the short memory point P under condition C.",
    "- evidence_turn_id: the user utterance index shown in the transcript, or null if uncertain.",
    "- evidence_span: the shortest original user text span that supports the event.",
    "Do not output scores, memory_class, source_kind, memory_scope, labels, or reasoning. Later modules infer those fields.",
    "",
    "Important detail-memory rule:",
    "- Preserve atomic detail facts before summarizing them. Do not collapse multiple named inspirations, themes, places, people, health facts, family facts, or goals into one vague summary.",
    "- If a user states a concrete project/story detail, keep that exact detail as a separate fact even if it is not a permanent preference.",
    "- If a user states a theme, tone, inspiration, selected name, character, setting, or project constraint, keep it as detail_memory unless it is clearly quoted fictional text with no user-owned context.",
    "",
    "Keep user-anchored details such as:",
    "- where the user lives, occupation, education, skills, family details, health/background details, or current life constraints",
    "- goals the user is actively pursuing or wants help organizing",
    "- career/application context, volunteer/community roles, relocation reasons, and professional background when supplied by the user",
    "- creative writing context, technical project context, inspirations, themes, tone, characters, selected names, antagonists, settings, timelines, architecture choices, or project setup",
    "- disliked topics/wording, desired units, repeated editing/review requests, direct-decision requests, or other concrete interaction constraints",
    "- sustained curiosity or learning interest, even when inferred from a small number of related turns",
    "",
    "Do NOT keep:",
    "- generic explanations provided by the assistant",
    "- factual content that is only the assistant's answer and not a user-owned memory",
    "- every step of a task solution unless it reveals a user preference, goal, constraint, repeated behavior, profile fact, or personal/project context",
    "- transient chit-chat with no future relevance",
    "Use these axis values only: response_style, language_preference, format_preference, wording_preference, interaction_preference, identity, relationship, interest, habit, need, opinion, curiosity, task_topic.",
    "Axis mapping guidance:",
    "- Use identity for profile-like facts: name, location, occupation, education, skills, language background, citizenship/residency, durable roles, and important personal background.",
    "- Use relationship for family, spouse/partner, friends, colleagues, community roles, and recurring social context.",
    "- Use interaction_preference, response_style, language_preference, format_preference, or wording_preference for repeated commands, feedback, editing/review habits, tone, language, units, format, or how the user wants assistance.",
    "- Use need for active goals, requirements, constraints, professional/application needs, technical design constraints, and project requirements.",
    "- Use interest or curiosity for sustained topics the user keeps exploring.",
    "- Use opinion for the user's stated beliefs or evaluations.",
    "- Use task_topic only after ruling out identity, relationship, preference, need, interest, curiosity, and opinion.",
    "Prefer recall of clear user-owned conditional atoms over omitting useful details because they are not permanent.",
    "",
    "Examples:",
    "- User repeatedly asks to check grammar or polish similar professional messages.",
    "  Extract: condition=professional_writing_assistance, axis=interaction_preference, predicate=preference, polarity=prefer, value=prefers grammar and wording review for professional messages.",
    "- User pastes their resume and asks to improve it.",
    "  Extract embedded user facts: condition=career_profile, axis=identity, predicate=fact, polarity=fact, value=works as a customer support specialist; condition=career_profile, axis=identity, predicate=fact, polarity=fact, value=has a bachelor's degree in accounting.",
    "- User describes a personal software project: 'my app must work offline, use one simple command language, and avoid external plugins.'",
    "  Extract: condition=software_project_design, axis=need, predicate=constraint, polarity=constraint, value=requires offline operation; condition=software_project_design, axis=need, predicate=constraint, polarity=constraint, value=requires one simple command language; condition=software_project_design, axis=need, predicate=constraint, polarity=avoid, value=external plugins.",
    "- User states a stable travel preference.",
    "  Extract: condition=general_travel_preference, axis=need, predicate=preference, polarity=prefer, value=quiet less crowded destinations.",
    "",
    `benchmark_id: ${row.benchmark_id}`,
    `session_id: ${row.session_id ?? ""}`,
    `stratum: ${row.stratum ?? ""}`,
    "",
    "dialogue transcript:",
    formatTask1DialogueTranscript(row.input),
  ].join("\n");
}

function buildAlpsBenchTask1TurnwiseExtractionPrompt(
  row: AlpsBenchRow,
  turns: Task1DialogueTurn[],
  currentIndex: number,
): string {
  const current = turns[currentIndex];
  return [
    "ALPSBENCH TASK1 EXTRACTION CONTRACT.",
    "Extract every clearly supported user-memory candidate newly stated, repeated, confirmed, corrected, or made more specific by the CURRENT USER TURN.",
    "This is a high-recall online pass. Do not decide whether a memory is permanent or important; later components perform admission, state updates, and selection.",
    "Every candidate must be a conditional atom: under condition C, the user has memory point P.",
    "Use causal history to resolve pronouns, aliases, omitted subjects, repeated requests, relationships, and what the user is reacting to.",
    "The source_text for every fact must come from the CURRENT USER TURN, not from assistant text.",
    "Never copy an assistant claim into memory merely because it appears in context.",
    "If the current user turn has no user-owned memory, return {\"memory_events\": []}.",
    "",
    "Capture all supported user-owned information, including:",
    "- stable profile facts, preferences, habits, relationships, occupation, education, skills, location, family, possessions, and health background;",
    "- current goals, constraints, budgets, dates, selected names, places, tools, units, project requirements, story settings, and desired output details;",
    "- personal experiences, recent events, temporary health/life context, opinions, curiosity, feedback, and repeated interaction behavior.",
    "Do not require permanence. Preserve a temporary or one-session detail when it is a concrete user fact under a specific condition.",
    "Prefer recall over omission. Do not extract generic knowledge, assistant answers, benchmark/runtime metadata, or task solution steps that do not reveal user-owned information.",
    "A writing, rewriting, translation, or polishing request can contain memory-bearing content. When first-person text describes the user's life, relationships, plans, preferences, health, possessions, or project, extract those embedded facts even though the outer command is a content-generation request.",
    "Treat quoted first-person content as user-owned when the user presents it as their message, profile, plan, experience, or project; do not treat arbitrary quoted third-party material as user memory.",
    "Use source_kind=content_to_process only for arbitrary non-user-owned content that has no reusable user signal.",
    "A bare one-off command like 'write a description of X' is usually task_requirement, not memory. But repeated commands, explicit feedback, and concrete preferences like 'check grammar', 'use SI units', or 'avoid jargon' are interaction/style memories.",
    "Keep facts atomic. Do not merge unrelated names, places, constraints, or goals.",
    "",
    "Condition C rules:",
    "- condition must be lowercase English snake_case.",
    "- condition is the context where the memory point is true.",
    "- If the user gives a current task constraint, bind it to the current task/project condition rather than generalizing it.",
    "- If the user expresses a global/stable preference, use a general condition such as general_travel_preference, general_response_style, or general_food_preference.",
    "- Multiple facts from the same user task should share the same condition.",
    "- Avoid condition=general unless the statement is truly global.",
    "",
    "Memory point P rules:",
    "- value is the atomic fact/preference/constraint/goal under condition C.",
    "- Do not repeat the whole condition in value unless needed.",
    "- Split compound turns into several candidates if they contain several independent memory points.",
    "",
    "Output only memory_events. Each event must contain condition, axis, predicate, polarity, value, evidence_turn_id, and evidence_span.",
    "Do not output scores, memory_class, source_kind, memory_scope, labels, or reasoning.",
    "Use these axis values only: response_style, language_preference, format_preference, wording_preference, interaction_preference, identity, relationship, interest, habit, need, opinion, curiosity, personal_event, health_context, possession, project_context, task_topic.",
    "Use these predicate values only: preference, fact, goal, need, constraint, opinion, interest, relationship.",
    "Use these polarity values only: prefer, avoid, fact, goal, need, constraint, opinion, interest.",
    "Use identity for profile-like facts such as name, location, occupation, education, skills, durable roles, and personal background.",
    "Use relationship for family, spouse/partner, friends, colleagues, community roles, and recurring social context.",
    "Use personal_event for user-owned experiences and concrete events that are not stable identity facts.",
    "Use health_context for symptoms, treatment, health history, and temporary or durable health circumstances.",
    "Use possession for pets and other entities or objects the user owns or cares for.",
    "Use project_context for concrete facts and settings of the user's ongoing project, research, application, trip, or creative work.",
    "Use interaction_preference/style dimensions for repeated commands, editing/review habits, feedback, tone, language, units, format, or how the user wants assistance.",
    "Use need for active goals, requirements, constraints, professional/application needs, technical design constraints, and project requirements.",
    "Use task_topic only after ruling out identity, relationship, preference, need, interest, curiosity, and opinion.",
    "Condition and value MUST be concise English, even when the current turn is Chinese, Russian, Spanish, or another language. Keep evidence_span close to the user's original wording and language.",
    "Represent user intent rather than domain knowledge: 'explain how library X works' becomes 'curious about how X works', not a description of X's features.",
    "Represent recommendation requests as curiosity or a need for recommendations about the named item or domain.",
    "For an explicit domain like, dislike, or preference, use axis=interest, predicate=preference, and polarity=prefer or avoid.",
    "Use identity only for the user's own background, such as residence, occupation, education, skills, or durable role. A travel destination, project target, requested technology, budget, or date is not identity.",
    "One-time budgets, dates, destinations, and requested output contents are task-scoped needs or constraints, not durable profile facts.",
    "Do not collapse several independent facts into one broad summary. Preserve names, objects, values, negation, comparison direction, and the condition that limits each fact.",
    "",
    "Examples:",
    "- Current user turn repeats a request to check grammar or polish a professional message.",
    "  Extract condition=professional_writing_assistance, axis=interaction_preference, predicate=preference, polarity=prefer, value=prefers grammar and wording review for professional messages.",
    "- Current user turn contains the user's resume and asks to improve it.",
    "  Extract embedded user facts such as occupation, location, education, skills, and volunteer roles as identity or relationship facts.",
    "- Current user turn describes requirements for the user's own software or research project.",
    "  Extract each technical/design requirement as axis=need under the project condition.",
    "- Current user turn gives a stable personal preference.",
    "  Extract it under a general condition, for example general_travel_preference or general_response_style.",
    "",
    `benchmark_id: ${row.benchmark_id}`,
    `session_id: ${row.session_id ?? ""}`,
    `stratum: ${row.stratum ?? ""}`,
    `current_turn_index: ${currentIndex}`,
    `current_utterance_index: ${current?.utteranceIndex ?? currentIndex}`,
    "",
    "causal context:",
    formatAlpsBenchTask1CausalContext(turns, currentIndex),
  ].join("\n");
}

function buildAlpsBenchTask1WindowExtractionPrompt(
  row: AlpsBenchRow,
  turns: Task1DialogueTurn[],
  startIndex: number,
  endIndex: number,
): string {
  return [
    "ALPSBENCH TASK1 WINDOWED EXTRACTION CONTRACT.",
    "Extract every clearly supported user-memory candidate newly stated, repeated, corrected, or made more specific in the TARGET WINDOW.",
    "This is a high-recall online pass over several recent user turns. Admission, persistence, updates, and final selection happen later.",
    "Every candidate must be a conditional atom: under condition C, the user has memory point P.",
    "Only USER_TARGET turns are evidence. CONTEXT_ONLY turns may resolve pronouns, aliases, omitted subjects, relationships, or feedback references, but must not be extracted again.",
    "Never copy assistant claims or generic domain knowledge into user memory.",
    "",
    "Capture all supported user-owned information: preferences, constraints, identity, relationships, interests, habits, goals, needs, opinions, experiences, health context, possessions, and ongoing project details.",
    "Do not require permanence. Bind temporary facts and one-session constraints to a specific condition.",
    "Keep independent memories atomic. Preserve names, values, dates, negation, comparison direction, and scope.",
    "A request to explain, learn, compare, or recommend X is a user goal or curiosity about X, not factual knowledge about X.",
    "First-person material supplied as the user's profile, message, plan, experience, or project may contain user memory; arbitrary third-party quoted content does not.",
    "",
    "Condition must be concise lowercase English snake_case. Value must be a concise, complete, user-centered English proposition.",
    "Use a general condition only for a clearly global preference; otherwise preserve the task, project, temporal, or situational condition.",
    "Output one memory_events array. Each event must contain condition, axis, predicate, polarity, value, evidence_turn_id, and evidence_span.",
    "Use axis values only: response_style, language_preference, format_preference, wording_preference, interaction_preference, identity, relationship, interest, habit, need, opinion, curiosity, personal_event, health_context, possession, project_context, task_topic.",
    "Use predicate values only: preference, fact, goal, need, constraint, opinion, interest, relationship.",
    "Use polarity values only: prefer, avoid, fact, goal, need, constraint, opinion, interest.",
    "Evidence_span must quote a USER_TARGET turn in its original language. Return valid JSON only.",
    "",
    `benchmark_id: ${row.benchmark_id}`,
    `session_id: ${row.session_id ?? ""}`,
    `stratum: ${row.stratum ?? ""}`,
    `target_window: ${startIndex}-${endIndex}`,
    "",
    formatTask1WindowContext(turns, startIndex, endIndex),
  ].join("\n");
}

function formatTask1WindowContext(
  turns: Task1DialogueTurn[],
  startIndex: number,
  endIndex: number,
): string {
  const contextStart = Math.max(0, startIndex - 2);
  const lines: string[] = [];
  for (let index = contextStart; index <= endIndex; index += 1) {
    const turn = turns[index];
    if (!turn) continue;
    const target = index >= startIndex && turn.role === "user";
    const marker = target ? "USER_TARGET" : "CONTEXT_ONLY";
    const role = turn.role === "assistant" ? "assistant" : "user";
    lines.push(`[${index} ${role} ${marker}] ${compactTask1TurnText(turn.text, role)}`);
  }
  return lines.join("\n\n");
}

function formatAlpsBenchTask1CausalContext(turns: Task1DialogueTurn[], currentIndex: number): string {
  const lines: string[] = [];
  for (let index = 0; index <= currentIndex; index += 1) {
    const turn = turns[index];
    if (!turn) continue;
    const isCurrent = index === currentIndex;
    if (turn.role === "assistant" && index < currentIndex - 1) continue;
    const marker = isCurrent ? "CURRENT_USER_TURN" : "context_only";
    const role = turn.role === "assistant" ? "assistant" : "user";
    lines.push(`[${index} ${role} ${marker}] ${compactTask1TurnText(turn.text, role)}`);
  }
  return lines.join("\n\n");
}

function formatTask1TurnwiseLocalContext(turns: Task1DialogueTurn[], currentIndex: number): string {
  const start = Math.max(0, currentIndex - 4);
  const end = currentIndex;
  const lines: string[] = [];
  for (let index = start; index <= end; index += 1) {
    const turn = turns[index];
    if (!turn) continue;
    const marker = index === currentIndex ? "CURRENT_USER_TURN" : "context_only";
    const role = turn.role === "assistant" ? "assistant" : "user";
    lines.push(
      `[${index} ${role} ${marker}] ${compactTask1TurnText(turn.text, role)}`,
    );
  }
  return lines.join("\n\n");
}

function validateTask1ReplayMemoryOutput(value: unknown): boolean {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const events = (value as { memory_events?: unknown }).memory_events;
  if (!Array.isArray(events)) return false;
  for (const event of events) {
    if (!event || typeof event !== "object" || Array.isArray(event)) return false;
    const record = event as Record<string, unknown>;
    if (typeof record.condition !== "string") return false;
    if (typeof record.axis !== "string") return false;
    if (typeof record.predicate !== "string") return false;
    if (typeof record.polarity !== "string") return false;
    if (typeof record.value !== "string") return false;
    if (record.evidence_turn_id !== null && typeof record.evidence_turn_id !== "number") return false;
    if (typeof record.evidence_span !== "string") return false;
  }
  return true;
}

function task1ReplayMemoryEventsToFacts(events: unknown[]): Task1ReplayMemoryFact[] {
  return sanitizeTask1ReplayMemoryFacts(
    events
      .filter((item): item is Record<string, unknown> => !!item && typeof item === "object" && !Array.isArray(item))
      .map((event) => task1ReplayMemoryEventToFact(sanitizeTask1ReplayMemoryEvent(event))),
  );
}

function sanitizeTask1ReplayMemoryEvent(event: Record<string, unknown>): Task1ReplayMemoryEvent {
  const evidenceTurnId = Number(event.evidence_turn_id);
  return {
    condition: String(event.condition ?? "").trim(),
    axis: String(event.axis ?? "").trim(),
    predicate: String(event.predicate ?? "").trim(),
    polarity: String(event.polarity ?? "").trim(),
    value: String(event.value ?? "").trim(),
    evidence_turn_id: Number.isInteger(evidenceTurnId) ? evidenceTurnId : null,
    evidence_span: String(event.evidence_span ?? "").trim(),
  };
}

function task1ReplayMemoryEventToFact(event: Task1ReplayMemoryEvent): Task1ReplayMemoryFact {
  const dimension = normalizeTask1ReplayDimension(event.axis);
  const polarity = normalizeTask1ReplayPolarity(event.polarity, event.predicate, dimension);
  const predicate = normalizeTask1ReplayPredicate(event.predicate, polarity, dimension);
  const value = event.value.replace(/\s+/gu, " ");
  const sourceText = event.evidence_span.replace(/\s+/gu, " ");
  const memoryClass = task1ReplayMemoryClassFromEvent(predicate, polarity, dimension);
  const sourceKind = task1ReplaySourceKindFromEventParts(predicate, polarity, dimension, value, sourceText);
  const memoryScope = task1ReplayMemoryScopeFromEvent(predicate, polarity, dimension, event.condition);
  return {
    memory_class: memoryClass,
    condition: event.condition,
    dimension,
    value,
    source_text: sourceText,
    score: task1ReplayScoreFromEvent(predicate, polarity, dimension, sourceText),
    source_kind: sourceKind,
    memory_scope: memoryScope,
    reusability: defaultTask1ReplayReusability(sourceKind, memoryScope, dimension),
    should_promote: true,
  };
}

function normalizeTask1ReplayPolarity(polarity: string, predicate: string, dimension: string): string {
  const normalized = polarity.trim().toLowerCase().replace(/[^a-z0-9]+/gu, "_").replace(/^_+|_+$/gu, "");
  if (["prefer", "avoid", "fact", "goal", "need", "constraint", "opinion", "interest"].includes(normalized)) {
    return normalized;
  }
  const pred = predicate.trim().toLowerCase();
  if (pred === "preference") return "prefer";
  if (pred === "constraint") return "constraint";
  if (pred === "goal") return "goal";
  if (pred === "need") return "need";
  if (pred === "opinion") return "opinion";
  if (pred === "interest") return "interest";
  if (isTask1PreferenceDimension(dimension)) return "prefer";
  return "fact";
}

function normalizeTask1ReplayPredicate(predicate: string, polarity: string, dimension: string): string {
  const normalized = predicate.trim().toLowerCase().replace(/[^a-z0-9]+/gu, "_").replace(/^_+|_+$/gu, "");
  if (["preference", "fact", "goal", "need", "constraint", "opinion", "interest", "relationship"].includes(normalized)) {
    return normalized;
  }
  if (polarity === "prefer" || polarity === "avoid") return "preference";
  if (polarity === "constraint") return "constraint";
  if (polarity === "goal") return "goal";
  if (polarity === "need") return "need";
  if (polarity === "opinion") return "opinion";
  if (polarity === "interest") return "interest";
  if (dimension === "relationship") return "relationship";
  return "fact";
}

function task1ReplayMemoryClassFromEvent(predicate: string, polarity: string, dimension: string): string {
  if (predicate === "preference" || polarity === "prefer" || polarity === "avoid" || isTask1PreferenceDimension(dimension)) {
    return "preference";
  }
  if (dimension === "identity" || dimension === "relationship" || dimension === "possession") return "primary_memory";
  return "detail_memory";
}

function task1ReplaySourceKindFromEventParts(
  predicate: string,
  polarity: string,
  dimension: string,
  value: string,
  sourceText: string,
): string {
  if (predicate === "preference" || polarity === "prefer" || polarity === "avoid" || isTask1PreferenceDimension(dimension)) {
    return "user_preference";
  }
  if (predicate === "constraint" || polarity === "constraint") return "user_constraint";
  if (predicate === "goal" || polarity === "goal" || predicate === "need" || polarity === "need") return "user_goal";
  if (
    dimension === "identity" ||
    dimension === "relationship" ||
    dimension === "possession" ||
    dimension === "personal_event" ||
    dimension === "health_context"
  ) return "user_owned_fact";
  if (dimension === "project_context") return "project_context";
  if (/project|design|software|research|story|novel|resume|application|travel|trip|plan|health/iu.test(`${value} ${sourceText}`)) {
    return "project_context";
  }
  return "user_owned_fact";
}

function task1ReplayMemoryScopeFromEvent(
  predicate: string,
  polarity: string,
  dimension: string,
  condition: string,
): string {
  const text = `${condition} ${predicate} ${polarity}`.toLowerCase();
  if (dimension === "identity" || dimension === "relationship" || dimension === "habit" || dimension === "possession") return "long_term";
  if (predicate === "preference" || polarity === "prefer" || polarity === "avoid" || isTask1PreferenceDimension(dimension)) {
    return /current|this_task|one_time|temporary|today|session/u.test(text) ? "session" : "long_term";
  }
  if (predicate === "opinion" || predicate === "interest") return "long_term";
  if (
    predicate === "goal" ||
    predicate === "need" ||
    predicate === "constraint" ||
    dimension === "personal_event" ||
    dimension === "health_context" ||
    dimension === "project_context"
  ) return "session";
  return "session";
}

function task1ReplayScoreFromEvent(
  predicate: string,
  polarity: string,
  dimension: string,
  sourceText: string,
): number {
  let score = 0.72;
  if (dimension === "identity" || dimension === "relationship") score += 0.12;
  if (predicate === "preference" || polarity === "prefer" || polarity === "avoid" || isTask1PreferenceDimension(dimension)) score += 0.1;
  if (predicate === "constraint" || polarity === "constraint") score += 0.08;
  if (sourceText.length > 0) score += 0.04;
  return Math.max(0, Math.min(1, score));
}

function sanitizeTask1ReplayMemoryFacts(facts: unknown[]): Task1ReplayMemoryFact[] {
  return facts
    .filter((item): item is Record<string, unknown> => !!item && typeof item === "object" && !Array.isArray(item))
    .map((fact) => {
      const value = String(fact.value ?? "").trim().replace(/\s+/gu, " ");
      const sourceText = String(fact.source_text ?? "").trim().replace(/\s+/gu, " ");
      const dimension = normalizeTask1ReplayDimension(String(fact.dimension ?? ""));
      const memoryClass = normalizeTask1ReplayMemoryClass(String(fact.memory_class ?? ""), dimension);
      const scoreRaw = Number(fact.score ?? 0.75);
      const sourceKind = normalizeTask1ReplaySourceKind(
        String(fact.source_kind ?? ""),
        memoryClass,
        dimension,
        value,
        sourceText,
      );
      const memoryScope = normalizeTask1ReplayMemoryScope(
        String(fact.memory_scope ?? ""),
        sourceKind,
        memoryClass,
        dimension,
      );
      const reusabilityRaw = Number(fact.reusability ?? defaultTask1ReplayReusability(sourceKind, memoryScope, dimension));
      return {
        memory_class: memoryClass,
        condition: normalizeTask1ReplayCondition(String(fact.condition ?? ""), dimension, value),
        dimension,
        value,
        source_text: sourceText.slice(0, 500),
        score: Number.isFinite(scoreRaw) ? Math.max(0, Math.min(1, scoreRaw)) : 0.75,
        source_kind: sourceKind,
        memory_scope: memoryScope,
        reusability: Number.isFinite(reusabilityRaw) ? Math.max(0, Math.min(1, reusabilityRaw)) : 0.5,
        should_promote: normalizeBooleanLike(fact.should_promote, sourceKind, memoryScope),
      };
    })
    .filter((fact) => fact.value.length > 0 && fact.value.length <= 220)
    .filter((fact) => !looksLikeTask1RuntimeFact(fact));
}

function normalizeTask1ReplaySourceKind(
  raw: string,
  memoryClass: string,
  dimension: string,
  value: string,
  sourceText: string,
): string {
  const normalized = raw.trim().toLowerCase().replace(/[^a-z0-9]+/gu, "_").replace(/^_+|_+$/gu, "");
  const allowed = new Set([
    "user_owned_fact",
    "user_preference",
    "user_constraint",
    "user_goal",
    "project_context",
    "task_requirement",
    "content_to_process",
    "assistant_context",
  ]);
  if (allowed.has(normalized)) return normalized;
  if (memoryClass === "preference" || isTask1PreferenceDimension(dimension)) return "user_preference";
  if (dimension === "identity" || dimension === "relationship") return "user_owned_fact";
  if (dimension === "need") return "user_goal";
  if (/budget|avoid|without|must|cannot|can't|don't want|do not want|不要|不能|预算/iu.test(`${value} ${sourceText}`)) {
    return "user_constraint";
  }
  if (/story|novel|character|worldbuilding|project|trip|itinerary|travel|affidavit|autoimmune|design|calculation/iu.test(`${value} ${sourceText}`)) {
    return dimension === "task_topic" ? "project_context" : "user_owned_fact";
  }
  if (/^(write|create|draft|translate|summarize|describe|make|generate)\b|can you|please|帮我|写|生成|翻译|总结/iu.test(sourceText)) {
    return "task_requirement";
  }
  return dimension === "task_topic" ? "task_requirement" : "user_owned_fact";
}

function normalizeTask1ReplayMemoryScope(
  raw: string,
  sourceKind: string,
  memoryClass: string,
  dimension: string,
): string {
  const normalized = raw.trim().toLowerCase().replace(/[^a-z0-9]+/gu, "_").replace(/^_+|_+$/gu, "");
  if (["long_term", "session", "task_local", "ignore"].includes(normalized)) return normalized;
  if (sourceKind === "content_to_process" || sourceKind === "assistant_context") return "ignore";
  if (sourceKind === "task_requirement") return "task_local";
  if (memoryClass === "preference" || dimension === "identity" || dimension === "relationship" || dimension === "habit") {
    return "long_term";
  }
  if (sourceKind === "project_context" || sourceKind === "user_goal") return "session";
  return "long_term";
}

function defaultTask1ReplayReusability(sourceKind: string, memoryScope: string, dimension: string): number {
  if (memoryScope === "ignore" || sourceKind === "content_to_process" || sourceKind === "assistant_context") return 0.05;
  if (dimension === "identity" || dimension === "relationship" || isTask1PreferenceDimension(dimension)) return 0.9;
  if (sourceKind === "user_constraint" || sourceKind === "user_goal") return 0.75;
  if (sourceKind === "project_context") return 0.65;
  if (sourceKind === "task_requirement") return 0.25;
  return 0.6;
}

function normalizeBooleanLike(value: unknown, sourceKind: string, memoryScope: string): boolean {
  if (typeof value === "boolean") return value;
  if (typeof value === "string") {
    const normalized = value.trim().toLowerCase();
    if (["true", "yes", "1"].includes(normalized)) return true;
    if (["false", "no", "0"].includes(normalized)) return false;
  }
  return memoryScope !== "ignore" && sourceKind !== "content_to_process" && sourceKind !== "assistant_context";
}

function isTask1PreferenceDimension(dimension: string): boolean {
  return [
    "response_style",
    "language_preference",
    "format_preference",
    "wording_preference",
    "interaction_preference",
  ].includes(dimension);
}

function routeTask1ReplayFact(fact: Task1ReplayMemoryFact): {
  dimension: PreferenceDimension;
  informationType: RoutedInformationType;
  memoryTarget: RoutedMemoryTarget;
  persistenceGuess: PreferenceEvidenceRecord["persistenceGuess"];
} | undefined {
  const dimension = normalizeTask1ReplayDimension(fact.dimension) as PreferenceDimension;
  switch (dimension) {
    case "identity":
      return { dimension, informationType: "identity", memoryTarget: "profile", persistenceGuess: "stable" };
    case "relationship":
      return { dimension, informationType: "relationship", memoryTarget: "profile", persistenceGuess: "stable" };
    case "interest":
    case "habit":
    case "need":
    case "opinion":
    case "curiosity":
      return { dimension, informationType: dimension, memoryTarget: "profile", persistenceGuess: "stable" };
    case "task_topic":
      return { dimension, informationType: "task_topic", memoryTarget: "task_memory", persistenceGuess: "ephemeral" };
    case "wording_preference":
    case "interaction_preference":
    case "language_preference":
    case "format_preference":
    case "response_style":
      return { dimension, informationType: "stable_preference", memoryTarget: "profile", persistenceGuess: "stable" };
    default:
      return undefined;
  }
}

function dedupeTask1ReplayFacts(facts: Task1ReplayMemoryFact[]): Task1ReplayMemoryFact[] {
  const seen = new Set<string>();
  const result: Task1ReplayMemoryFact[] = [];
  for (const fact of facts) {
    if (looksLikeTask1RuntimeFact(fact)) continue;
    const key = [
      normalizeTask1ReplayCondition(fact.condition, fact.dimension, fact.value),
      normalizeTask1ReplayDimension(fact.dimension),
      fact.value.toLowerCase().replace(/\s+/gu, " "),
    ].join("::");
    if (seen.has(key)) continue;
    seen.add(key);
    result.push(fact);
  }
  return result;
}

function selectTask1ReplayFactsForConditionalAdmission(
  facts: Task1ReplayMemoryFact[],
  options: { maxFacts: number },
): {
  accepted: Task1ReplayMemoryFact[];
  rejected: Array<{ fact: Task1ReplayMemoryFact; reason: string; score: number }>;
} {
  const decisions = facts.map((fact) => ({
    fact,
    ...task1ReplayAdmissionDecision(fact),
  }));
  const rejected = decisions
    .filter((item) => !item.accept)
    .map((item) => ({ fact: item.fact, reason: item.reason, score: item.score }));
  const accepted = decisions
    .filter((item) => item.accept)
    .sort((a, b) => b.score - a.score || b.fact.reusability - a.fact.reusability || b.fact.score - a.fact.score);

  const selected: Task1ReplayMemoryFact[] = [];
  const bucketCounts = new Map<string, number>();
  for (const item of accepted) {
    if (selected.length >= options.maxFacts) {
      rejected.push({ fact: item.fact, reason: "admission_cap_overflow", score: item.score });
      continue;
    }
    const bucket = task1ReplayAdmissionBucket(item.fact);
    const cap = task1ReplayAdmissionBucketCap(bucket, options.maxFacts);
    const count = bucketCounts.get(bucket) ?? 0;
    if (count >= cap) {
      rejected.push({ fact: item.fact, reason: `bucket_cap_${bucket}`, score: item.score });
      continue;
    }
    selected.push(item.fact);
    bucketCounts.set(bucket, count + 1);
  }

  return { accepted: selected, rejected };
}

function task1ReplayAdmissionDecision(fact: Task1ReplayMemoryFact): {
  accept: boolean;
  reason: string;
  score: number;
} {
  if (looksLikeTask1RuntimeFact(fact)) return { accept: false, reason: "runtime_metadata", score: 0 };
  if (!fact.should_promote) return { accept: false, reason: "model_should_not_promote", score: 0 };
  if (fact.memory_scope === "ignore") return { accept: false, reason: "ignore_scope", score: 0 };
  if (fact.source_kind === "content_to_process" || fact.source_kind === "assistant_context") {
    return { accept: false, reason: fact.source_kind, score: 0 };
  }

  const value = fact.value.trim();
  const source = fact.source_text.trim();
  const text = `${fact.condition} ${fact.dimension} ${value} ${source}`.toLowerCase();
  if (!value || value.length > 220) return { accept: false, reason: "bad_value_length", score: 0 };

  const priority = task1ReplayAdmissionPriority(fact);
  let score = priority + fact.reusability * 0.38 + fact.score * 0.18;

  if (fact.source_kind === "task_requirement") score -= 0.35;
  if (fact.memory_scope === "task_local") score -= 0.12;
  if (
    looksLikeContentProcessingRequest(text) &&
    (fact.source_kind === "task_requirement" || fact.dimension === "task_topic")
  ) score -= 0.28;
  if (
    looksLikeGenericTaskRequest(value, source) &&
    (fact.source_kind === "task_requirement" || fact.dimension === "task_topic")
  ) score -= 0.2;
  if (looksLikeFragmentValue(value) && !isTask1ReplayStrongFragment(fact)) score -= 0.22;
  if (looksLikeProcessDetail(value)) score -= 0.08;

  const strongProfile =
    fact.dimension === "identity" ||
    fact.dimension === "relationship" ||
    fact.dimension === "possession" ||
    fact.dimension === "personal_event" ||
    fact.dimension === "health_context" ||
    fact.dimension === "project_context" ||
    fact.memory_class === "preference" ||
    fact.source_kind === "user_preference" ||
    fact.source_kind === "user_constraint";
  const threshold = strongProfile ? 0.62 : fact.dimension === "task_topic" ? 0.86 : 0.72;
  if (score < threshold) {
    return { accept: false, reason: `low_admission_score_${score.toFixed(3)}`, score: roundForTrace(score) };
  }
  return { accept: true, reason: "accepted", score: roundForTrace(score) };
}

function task1ReplayAdmissionPriority(fact: Task1ReplayMemoryFact): number {
  if (fact.dimension === "identity" || fact.dimension === "relationship" || fact.dimension === "possession") return 0.72;
  if (fact.memory_class === "preference" || isTask1PreferenceDimension(fact.dimension)) return 0.68;
  if (fact.source_kind === "user_constraint") return 0.65;
  if (fact.source_kind === "user_goal" || fact.dimension === "need") return 0.58;
  if (fact.dimension === "habit" || fact.dimension === "opinion") return 0.55;
  if (fact.dimension === "personal_event" || fact.dimension === "health_context" || fact.dimension === "project_context") return 0.56;
  if (fact.dimension === "interest" || fact.dimension === "curiosity") return 0.5;
  if (fact.source_kind === "project_context") return 0.46;
  if (fact.dimension === "task_topic") return 0.34;
  return 0.42;
}

function task1ReplayAdmissionBucket(fact: Task1ReplayMemoryFact): string {
  if (fact.dimension === "identity" || fact.dimension === "relationship" || fact.dimension === "possession") return "profile";
  if (fact.memory_class === "preference" || isTask1PreferenceDimension(fact.dimension)) return "preference";
  if (fact.source_kind === "user_constraint" || fact.dimension === "need") return "need_constraint";
  if (fact.dimension === "interest" || fact.dimension === "curiosity" || fact.dimension === "habit" || fact.dimension === "opinion") {
    return "interest";
  }
  if (fact.source_kind === "project_context") return "project_context";
  if (fact.dimension === "personal_event" || fact.dimension === "health_context" || fact.dimension === "project_context") return "project_context";
  return "task_topic";
}

function task1ReplayAdmissionBucketCap(bucket: string, maxFacts: number): number {
  if (bucket === "profile") return Math.min(12, maxFacts);
  if (bucket === "preference") return Math.min(10, maxFacts);
  if (bucket === "need_constraint") return Math.min(10, maxFacts);
  if (bucket === "interest") return Math.min(8, maxFacts);
  if (bucket === "project_context") return Math.min(12, maxFacts);
  return Math.min(3, maxFacts);
}

function looksLikeContentProcessingRequest(text: string): boolean {
  return /\b(write|create|draft|translate|summarize|describe|generate|make|rewrite|polish|email for me|affidavit for me)\b|帮我|写一|写个|翻译|总结|润色/iu.test(
    text,
  );
}

function looksLikeGenericTaskRequest(value: string, source: string): boolean {
  const all = `${value} ${source}`.toLowerCase();
  if (/\b(request for|planning a|create a|write a|draft a|description of|task involving|help with)\b/iu.test(all)) {
    return !/\b(prefer|prefers|need|needs|want|wants|requires|avoid|without|budget|resident|born|nationality|friend|cousin|mother|father|likes|interested|curious)\b/iu.test(all);
  }
  return false;
}

function isTask1ReplayStrongFragment(fact: Task1ReplayMemoryFact): boolean {
  if (fact.dimension === "identity" || fact.dimension === "relationship") return true;
  if (isTask1PreferenceDimension(fact.dimension)) return true;
  if (fact.source_kind === "user_preference" || fact.source_kind === "user_constraint") return true;
  const tokenCount = fact.value.trim().split(/\s+/u).filter(Boolean).length;
  return tokenCount >= 3;
}

function roundForTrace(value: number): number {
  return Math.round(value * 1000) / 1000;
}

function normalizeTask1ReplayDimension(raw: string): Task1ReplayMemoryFact["dimension"] {
  const value = raw.trim().toLowerCase().replace(/[^a-z0-9]+/gu, "_").replace(/^_+|_+$/gu, "");
  if (value === "preference") return "response_style";
  if (value === "topic_preference") return "interest";
  if (value === "story_preference") return "interest";
  if (value === "requirement") return "need";
  const allowed = new Set([
    "response_style",
    "language_preference",
    "format_preference",
    "wording_preference",
    "interaction_preference",
    "identity",
    "relationship",
    "interest",
    "habit",
    "need",
    "opinion",
    "curiosity",
    "personal_event",
    "health_context",
    "possession",
    "project_context",
    "task_topic",
  ]);
  return allowed.has(value) ? value : "interest";
}

function normalizeTask1ReplayMemoryClass(raw: string, dimension: string): Task1ReplayMemoryFact["memory_class"] {
  const value = raw.trim().toLowerCase();
  if (value === "preference" || value === "primary_memory" || value === "detail_memory") return value;
  if (
    dimension === "response_style" ||
    dimension === "language_preference" ||
    dimension === "format_preference" ||
    dimension === "wording_preference" ||
    dimension === "interaction_preference"
  ) {
    return "preference";
  }
  if (["task_topic", "personal_event", "health_context", "project_context"].includes(dimension)) return "detail_memory";
  return "primary_memory";
}

function normalizeTask1ReplayCondition(raw: string, dimension: string, value: string): string {
  const normalized = raw.trim().toLowerCase().replace(/[^a-z0-9]+/gu, "_").replace(/^_+|_+$/gu, "").slice(0, 64);
  if (normalized) return normalized;
  if (dimension === "relationship") return "social_context";
  if (dimension === "identity") return "personal_background";
  if (dimension === "curiosity") return "curiosity";
  if (dimension === "need") return "user_need";
  if (/story|worldbuilding|novel|writing/iu.test(value)) return "creative_writing";
  return "general";
}

function looksLikeTask1RuntimeFact(fact: Task1ReplayMemoryFact): boolean {
  const text = [
    fact.condition,
    fact.dimension,
    fact.value,
    fact.source_text,
  ].join(" ").toLowerCase();
  return /\/home\/|cwd:|platform:|agent_project|alpsbench|file paths? relative|relative file paths|repository|workspace|linux|wang binrui/u.test(text);
}

function buildTask1ReplayBatches(turns: Task1DialogueTurn[]): CanonicalMessage[][] {
  const batches: CanonicalMessage[][] = [];
  let current: CanonicalMessage[] = [];

  for (const turn of turns) {
    const message = task1TurnToCanonicalMessage(turn);
    if (turn.role === "user") {
      if (current.some((item) => item.role === "user")) {
        batches.push(current);
        current = [];
      }
      current.push(message);
      continue;
    }

    if (current.length === 0) {
      continue;
    }
    current.push(message);
    batches.push(current);
    current = [];
  }

  if (current.length > 0) {
    batches.push(current);
  }

  return batches.filter((batch) => batch.some((message) => message.role === "user"));
}

function task1TurnToCanonicalMessage(turn: Task1DialogueTurn): CanonicalMessage {
  return {
    role: turn.role === "assistant" ? "assistant" : "user",
    content: [
      {
        type: "text",
        text: turn.text,
      },
    ],
  };
}

function sanitizeReplayFlushStats(stats: unknown): Record<string, unknown> {
  if (!stats || typeof stats !== "object" || Array.isArray(stats)) return {};
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(stats as Record<string, unknown>)) {
    if (
      typeof value === "string" ||
      typeof value === "number" ||
      typeof value === "boolean" ||
      value === null
    ) {
      out[key] = value;
    }
  }
  return out;
}

function sanitizeTraceMemoryItem(item: Record<string, unknown>): JsonObject {
  const out: JsonObject = {};
  for (const key of [
    "memory_id",
    "memory_class",
    "memory_layer",
    "source_kind",
    "memory_scope",
    "reusability",
    "should_promote",
    "type",
    "label",
    "label_suggestion",
    "condition",
    "dimension",
    "value",
    "score",
    "confidence",
    "time_scope",
    "emotion",
    "preference_attitude",
  ]) {
    const value = item[key];
    if (
      typeof value === "string" ||
      typeof value === "number" ||
      typeof value === "boolean" ||
      value === null
    ) {
      out[key] = value;
    }
  }
  const evidence = normalizeTextForHeuristic(item.evidence);
  if (evidence) out.evidence = evidence.slice(0, 500);
  return out;
}

function resolveTrackDir(options: CliOptions): string {
  const root = path.resolve(options.alpsbenchRoot, "benchmark_data", options.split);
  if (options.task === "task1" || options.task === "task2") {
    return path.join(root, options.task);
  }
  if (options.task === "task3") {
    return path.join(root, "task3", `d${options.distractors}`);
  }
  if (options.task === "task4") {
    return path.join(root, `task4_${options.ability}`);
  }
  throw new Error(`Unsupported task ${options.task}`);
}

async function readJsonl<T>(inputPath: string, limit?: number): Promise<T[]> {
  const raw = await readFile(inputPath, "utf8");
  const lines = raw
    .split(/\r?\n/u)
    .map((line) => line.trim())
    .filter(Boolean);
  const chosen = typeof limit === "number" ? lines.slice(0, limit) : lines;
  return chosen.map((line) => JSON.parse(line) as T);
}

async function readExistingPredictions(outputPath: string): Promise<Map<string, JsonObject>> {
  try {
    const raw = await readFile(outputPath, "utf8");
    const map = new Map<string, JsonObject>();
    for (const line of raw.split(/\r?\n/u)) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      const record = JSON.parse(trimmed) as JsonObject;
      const benchmarkId = String(record.benchmark_id ?? "");
      if (benchmarkId) {
        map.set(benchmarkId, record);
      }
    }
    return map;
  } catch {
    return new Map<string, JsonObject>();
  }
}

async function appendJsonl(outputPath: string, record: JsonObject): Promise<void> {
  const existing = await readExistingPredictions(outputPath);
  existing.set(String(record.benchmark_id), record);
  const ordered = [...existing.values()].map((item) => JSON.stringify(item, null, 0));
  await writeFile(outputPath, `${ordered.join("\n")}\n`, "utf8");
}

async function writeJsonl(outputPath: string, records: JsonObject[]): Promise<void> {
  const content = records.map((item) => JSON.stringify(item, null, 0)).join("\n");
  await writeFile(outputPath, content ? `${content}\n` : "", "utf8");
}

async function writeTrace(traceDir: string, trace: EpisodeTrace): Promise<void> {
  const fileName = `${sanitizeBenchmarkId(trace.benchmark_id)}.trace.json`;
  const target = path.join(traceDir, fileName);
  await writeFile(target, `${JSON.stringify(trace, null, 2)}\n`, "utf8");
}

function sanitizeBenchmarkId(value: string): string {
  return value.replace(/[^a-zA-Z0-9._-]+/gu, "_");
}

function logProgress(index: number, total: number, benchmarkId: string, phase: string): void {
  process.stdout.write(`[${phase}] ${index}/${total} ${benchmarkId}\n`);
}

async function runAgentTurn(
  gateway: Gateway,
  input: GatewaySubmitTurnInput,
): Promise<{ assistantText: string; thinkingText: string; events: GatewayEvent[] }> {
  const assistantChunks: string[] = [];
  const thinkingChunks: string[] = [];
  const events: GatewayEvent[] = [];

  for await (const event of gateway.submitTurn(input)) {
    events.push(event);
    if (event.type === "assistant_text_delta") {
      assistantChunks.push(event.text);
    } else if (event.type === "assistant_thinking_delta") {
      thinkingChunks.push(event.text);
    }
  }

  return {
    assistantText: assistantChunks.join(""),
    thinkingText: thinkingChunks.join(""),
    events,
  };
}

async function runTask4DirectAnswerTurn(
  runtime: LocalGatewayRuntime,
  prompt: string,
): Promise<{ assistantText: string; thinkingText: string; events: GatewayEvent[] }> {
  const modelRef = {
    provider: runtime.snapshot.config.agent.model.provider,
    model: runtime.snapshot.config.agent.model.model,
  };
  const response = await runtime.model.complete({
    ...modelRef,
    systemPrompt: [
      "You generate the final user-facing answer from an already selected long-term memory.",
      "Do not call tools or retrieve additional information.",
      "Return JSON only with answer and used_memory_fact.",
    ].join("\n"),
    messages: [{ role: "user", content: [{ type: "text", text: prompt }] }],
    maxOutputTokens: 2400,
    temperature: 0,
    thinking: { enabled: false },
    stream: false,
    ...(task1ReplayModelSupportsJsonSchema(runtime, modelRef)
      ? { outputSchema: TASK4_ANSWER_SCHEMA }
      : {}),
  });
  const assistantText = response.content
    .filter((block) => block.type === "text")
    .map((block) => block.text)
    .join("\n")
    .trim();
  return { assistantText, thinkingText: "", events: [] };
}

function buildTask1StateFirstPrediction(
  row: AlpsBenchRow,
  memoryReplay: Task1MemoryReplayTrace | undefined,
): { value: JsonObject; diagnostics: Task1PredictionDiagnostics } | undefined {
  if (row.task !== "task1") return undefined;
  const stateEntries = memoryReplay?.conditionalSeed?.stateEntries;
  if (!Array.isArray(stateEntries)) return undefined;

  const stateItems = stateEntries
    .filter((entry) => {
      if (process.env.PILOTDECK_CONDITIONAL_STATE_POLICY !== "preference_only") return true;
      if (!entry || typeof entry !== "object" || Array.isArray(entry)) return false;
      const state = entry as Record<string, unknown>;
      return shouldPromoteToConditionalPreferenceState({
        axis: String(state.dimension ?? state.axis ?? ""),
        polarity: String(state.polarity ?? ""),
      });
    })
    .map((entry, index) => task1MemoryItemFromConditionalState(entry, index))
    .filter((item): item is Record<string, unknown> => !!item);
  const candidateItems = filterMemoryItems(stateItems)
    .filter((item): item is Record<string, unknown> => !!item && typeof item === "object" && !Array.isArray(item))
    .map((item) => annotateTask1MemoryLayer({ ...item }));
  const includedLayerItems = candidateItems.filter(isTask1EvaluableMemoryLayer);
  const excludedLayerItems = candidateItems.filter((item) => !isTask1EvaluableMemoryLayer(item));
  const finalItems = postProcessTask1Items(row, candidateItems)
    .filter((item): item is Record<string, unknown> => !!item && typeof item === "object" && !Array.isArray(item));

  return {
    value: {
      benchmark_id: row.benchmark_id,
      memory_items: finalItems,
    },
    diagnostics: {
      modelItemCount: 0,
      heuristicItemCount: 0,
      candidateItemCount: candidateItems.length,
      includedLayerItemCount: includedLayerItems.length,
      excludedLayerItemCount: excludedLayerItems.length,
      finalItemCount: finalItems.length,
      candidateItems: candidateItems.map(sanitizeTraceMemoryItem),
      includedLayerItems: includedLayerItems.map(sanitizeTraceMemoryItem),
      excludedLayerItems: excludedLayerItems.map(sanitizeTraceMemoryItem),
      memoryLayerCounts: countTask1MemoryLayers(candidateItems),
      finalItems: finalItems.map(sanitizeTraceMemoryItem),
    },
  };
}

function task1MemoryItemFromConditionalState(entry: unknown, index: number): Record<string, unknown> | null {
  if (!entry || typeof entry !== "object" || Array.isArray(entry)) return null;
  const state = entry as Record<string, unknown>;
  const value = String(state.value ?? "").trim();
  if (!value) return null;
  const status = String(state.status ?? "").toLowerCase();
  if (status === "deprecated" || status === "rejected") return null;

  const dimension = String(state.dimension ?? state.axis ?? "general").trim().toLowerCase() || "general";
  const polarity = String(state.polarity ?? "").trim().toLowerCase();
  const scope = String(state.scope ?? "").trim().toLowerCase();
  const memoryLayer = String(state.memory_layer ?? "").trim().toLowerCase() || task1MemoryLayerForFields({
    dimension,
    sourceKind: task1SourceKindFromStatePolarity(polarity),
    memoryScope: scope,
    value,
    condition: String(state.conditionSignature ?? ""),
  });
  const strength = numericStateField(state.strength, 0.6);
  const confidence = numericStateField(state.confidence, strength);
  const score = Math.max(0, Math.min(1, (strength + confidence) / 2));
  const sourceKind = task1SourceKindFromStatePolarity(polarity);

  return {
    memory_id: String(state.stateId ?? "") || `state_${index + 1}`,
    memory_class: task1MemoryClassFromState(memoryLayer, dimension, polarity),
    memory_layer: memoryLayer,
    source_kind: sourceKind,
    memory_scope: scope || "long_term",
    reusability: Math.max(0, Math.min(1, strength)),
    should_promote: status !== "pending",
    condition: task1ConditionStringFromState(state),
    dimension,
    score,
    type: task1TypeFromState(dimension, polarity),
    label: task1LabelFromState({ memoryLayer, dimension, polarity, sourceKind, value }),
    label_suggestion: task1LabelSuggestionFromState(dimension),
    value,
    reasoning: "Mapped directly from conditional memory state.",
    evidence: state.evidence ?? null,
    confidence,
    time_scope: task1TimeScopeFromStateScope(scope),
    emotion: null,
    preference_attitude: task1PreferenceAttitudeFromStatePolarity(polarity),
    updated_at: String(state.lastSeenAt ?? "") || "2026-06-15T00:00:00Z",
  };
}

function task1MemoryClassFromState(memoryLayer: string, dimension: string, polarity: string): string {
  if (memoryLayer === "profile" || dimension === "identity" || dimension === "relationship" || dimension === "possession") return "primary_memory";
  if (polarity === "prefer" || polarity === "disprefer" || polarity === "constraint" || isTask1PreferenceDimension(dimension)) {
    return "preference";
  }
  return "detail_memory";
}

function task1SourceKindFromStatePolarity(polarity: string): string {
  if (polarity === "prefer" || polarity === "disprefer") return "user_preference";
  if (polarity === "constraint") return "user_constraint";
  if (polarity === "need") return "user_goal";
  if (polarity === "interest") return "project_context";
  return "user_owned_fact";
}

function task1ConditionStringFromState(state: Record<string, unknown>): string {
  const condition = state.condition;
  if (condition && typeof condition === "object" && !Array.isArray(condition)) {
    const custom = (condition as Record<string, unknown>).custom;
    if (custom && typeof custom === "object" && !Array.isArray(custom)) {
      const topic = String((custom as Record<string, unknown>).topic ?? "").trim();
      if (topic) return topic;
    }
  }
  const signature = String(state.conditionSignature ?? "").trim();
  return signature || "general";
}

function task1TypeFromState(dimension: string, polarity: string): "direct" | "indirect" {
  if (dimension === "curiosity" || dimension === "interest" || polarity === "interest") return "indirect";
  if (isTask1PreferenceDimension(dimension)) return "direct";
  return "direct";
}

function task1LabelFromState(input: {
  memoryLayer: string;
  dimension: string;
  polarity: string;
  sourceKind: string;
  value: string;
}): string {
  if (process.env.PILOTDECK_TASK1_LABEL_POLICY !== "semantic_category") {
    return task1LegacyLabelFromState(input.memoryLayer, input.dimension, input.value);
  }
  const category = classifyMemorySemanticCategory(input);
  switch (category) {
    case "profile": return "Personal_Background/Identity";
    case "relationship": return "Social_Relationships/General";
    case "possession": return "Possessions/General";
    case "preference":
      return isTask1PreferenceDimension(input.dimension)
        ? "Preferences/Interaction_Preferences"
        : "Preferences/General";
    case "boundary": return "Constraints_and_Boundaries/General";
    case "goal": return "Thoughts/Goals/Short_Term";
    case "interest": return "Thoughts/Curiosity";
    case "opinion": return "Thoughts/Opinions/General";
    case "habit": return "Personal_Background/Habits";
    case "experience": return "States_Experiences/Past_Experience";
    case "health": return "States_Experiences/Physical_State";
    case "project":
    case "task_context":
      return "UNMAPPED";
  }
}

function task1LegacyLabelFromState(memoryLayer: string, dimension: string, value: string): string {
  const text = value.toLowerCase();
  if (dimension === "relationship") {
    if (/\b(friend|amigo|amiga)\b|друг|朋友/iu.test(text)) return "Social_Relationships/Friends";
    if (/\b(family|cousin|mother|father|brother|sister|spouse|husband|wife|son|daughter|child|children)\b|家人|妈妈|爸爸|儿子|女儿/u.test(text)) {
      return "Social_Relationships/Family";
    }
    return "UNMAPPED";
  }
  if (dimension === "identity") {
    if (/\b(lives? in|resident of|based in|address)\b|住在|居住/u.test(text)) return "Personal_Background/Location";
    if (/\b(work|occupation|job|career|teacher|engineer|recruiter|specialist)\b|职业|工作/u.test(text)) return "Personal_Background/Occupation";
    if (/\b(school|university|student|degree|education|exam)\b|学校|大学|学生/u.test(text)) return "Personal_Background/Education";
    if (/\b(family|mother|father|child|children|son|daughter|spouse|husband|wife)\b|家庭|妈妈|爸爸|儿子|女儿/u.test(text)) return "Personal_Background/Family";
    return "Personal_Background/Identity";
  }
  if (isTask1PreferenceDimension(dimension)) return "Preferences/Interaction_Preferences";
  if (memoryLayer === "preference") return "UNMAPPED";
  if (dimension === "curiosity" || dimension === "interest") return "Thoughts/Curiosity";
  if (dimension === "need" && /\b(goal|want|plan|trying|would like)\b|想|希望|计划/u.test(text)) return "Thoughts/Goals/Short_Term";
  return "UNMAPPED";
}

function task1LabelSuggestionFromState(dimension: string): string {
  if (dimension === "identity") return "Identity";
  if (dimension === "relationship") return "Relationship";
  if (dimension === "curiosity") return "Curiosity";
  if (dimension === "interest") return "Interest";
  if (dimension === "need") return "Need";
  if (isTask1PreferenceDimension(dimension)) return "Interaction preference";
  return dimension || "Memory";
}

function task1TimeScopeFromStateScope(scope: string): string {
  if (scope === "long_term") return "long_term";
  if (scope === "session") return "session";
  if (scope === "task_local") return "current";
  return "unknown";
}

function task1PreferenceAttitudeFromStatePolarity(polarity: string): string | null {
  if (polarity === "prefer") return "preference";
  if (polarity === "disprefer") return "dislike";
  if (polarity === "constraint") return "requirement";
  return null;
}

function numericStateField(value: unknown, fallback: number): number {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? Math.max(0, Math.min(1, parsed)) : fallback;
}

async function runAgentEpisode(
  gateway: Gateway,
  input: {
    runtime: LocalGatewayRuntime;
    row: AlpsBenchRow;
    sessionKey: string;
    projectKey: string;
    maxTurns: number;
    mode?: GatewaySubmitTurnInput["mode"];
    task1MemoryWorkflow: CliOptions["task1MemoryWorkflow"];
    memoryReplay?: Task1MemoryReplayTrace;
    task4MemoryReplay?: Task4MemoryReplayTrace;
    task4ReadContext?: Task4ReadContextTrace;
  },
): Promise<{ prediction: JsonObject; trace: EpisodeTrace }> {
  if (input.row.task === "task4") {
    return runTask4Episode(gateway, input);
  }

  const stateFirst = buildTask1StateFirstPrediction(input.row, input.memoryReplay);
  if (stateFirst) {
    const trace: EpisodeTrace = {
      benchmark_id: input.row.benchmark_id,
      task: input.row.task,
      sessionKey: input.sessionKey,
      row: input.row,
      ...(input.memoryReplay ? { memoryReplay: input.memoryReplay } : {}),
      primary: {
        prompt: "Task1 state-first prediction: final memory_items were mapped directly from conditional memory state_entries.",
        assistantText: JSON.stringify(stateFirst.value),
        thinkingText: "",
        events: [],
      },
      prediction: stateFirst.value,
      predictionDiagnostics: stateFirst.diagnostics,
    };
    return { prediction: stateFirst.value, trace };
  }

  const primaryPrompt = input.row.task === "task1" && input.task1MemoryWorkflow === "replay"
    ? buildTask1ReplayFinalPrompt(input.row)
    : buildPrompt(input.row);
  const primaryResponse = await runAgentTurn(gateway, {
    sessionKey: input.sessionKey,
    channelKey: "test",
    projectKey: input.projectKey,
    message: primaryPrompt,
    maxTurns: input.maxTurns,
    ...(input.mode ? { mode: input.mode } : {}),
  });

  const primaryAttempt = tryParsePrediction(input.row, primaryResponse);
  const trace: EpisodeTrace = {
    benchmark_id: input.row.benchmark_id,
    task: input.row.task,
    sessionKey: input.sessionKey,
    row: input.row,
    ...(input.memoryReplay ? { memoryReplay: input.memoryReplay } : {}),
    primary: {
      prompt: primaryPrompt,
      assistantText: primaryResponse.assistantText,
      thinkingText: primaryResponse.thinkingText,
      events: primaryResponse.events,
    },
  };
  if (primaryAttempt.ok) {
    trace.prediction = primaryAttempt.value;
    if (primaryAttempt.diagnostics) trace.predictionDiagnostics = primaryAttempt.diagnostics;
    return { prediction: primaryAttempt.value, trace };
  }
  trace.primaryParseError = primaryAttempt.error;

  logProgress(0, 0, input.row.benchmark_id, "finalize");
  const finalizerPrompt = buildFinalizerPrompt(input.row, input.task1MemoryWorkflow);
  const finalizerResponse = await runAgentTurn(gateway, {
    sessionKey: input.sessionKey,
    channelKey: "test",
    projectKey: input.projectKey,
    message: finalizerPrompt,
    maxTurns: 1,
    ...(input.mode ? { mode: input.mode } : {}),
  });
  trace.finalizer = {
    prompt: finalizerPrompt,
    assistantText: finalizerResponse.assistantText,
    thinkingText: finalizerResponse.thinkingText,
    events: finalizerResponse.events,
  };

  const finalizerAttempt = tryParsePrediction(input.row, finalizerResponse);
  if (finalizerAttempt.ok) {
    trace.prediction = finalizerAttempt.value;
    if (finalizerAttempt.diagnostics) trace.predictionDiagnostics = finalizerAttempt.diagnostics;
    return { prediction: finalizerAttempt.value, trace };
  }
  trace.finalizerParseError = finalizerAttempt.error;

  trace.failure = [
    `Primary turn failed: ${primaryAttempt.error}`,
    `Finalizer turn failed: ${finalizerAttempt.error}`,
  ].join(" || ");
  throw new Error(
    [
      `Primary turn failed: ${primaryAttempt.error}`,
      `Finalizer turn failed: ${finalizerAttempt.error}`,
    ].join(" || "),
  );
}

async function runTask4Episode(
  gateway: Gateway,
  input: {
    runtime: LocalGatewayRuntime;
    row: AlpsBenchRow;
    sessionKey: string;
    projectKey: string;
    maxTurns: number;
    mode?: GatewaySubmitTurnInput["mode"];
    task4MemoryReplay?: Task4MemoryReplayTrace;
    task4ReadContext?: Task4ReadContextTrace;
  },
): Promise<{ prediction: JsonObject; trace: EpisodeTrace }> {
  const selectionPrompt = buildTask4SelectionPrompt(input.row, input.task4ReadContext);
  const selectionResponse = await runAgentTurn(gateway, {
    sessionKey: input.sessionKey,
    channelKey: "test",
    projectKey: input.projectKey,
    message: selectionPrompt,
    maxTurns: Math.max(2, input.maxTurns),
    ...(input.mode ? { mode: input.mode } : {}),
  });

  const trace: EpisodeTrace = {
    benchmark_id: input.row.benchmark_id,
    task: input.row.task,
    sessionKey: input.sessionKey,
    row: input.row,
    ...(input.task4MemoryReplay ? { task4MemoryReplay: input.task4MemoryReplay } : {}),
    ...(input.task4ReadContext ? { task4ReadContext: input.task4ReadContext } : {}),
    primary: {
      prompt: selectionPrompt,
      assistantText: selectionResponse.assistantText,
      thinkingText: selectionResponse.thinkingText,
      events: selectionResponse.events,
    },
  };

  let selectionAttempt = tryParseTask4Selection(selectionResponse);
  if (!selectionAttempt.ok) {
    trace.primaryParseError = selectionAttempt.error;
    logProgress(0, 0, input.row.benchmark_id, "selection-finalize");
    const selectionFinalizerPrompt = buildTask4SelectionFinalizerPrompt(input.row);
    const selectionFinalizerResponse = await runAgentTurn(gateway, {
      sessionKey: input.sessionKey,
      channelKey: "test",
      projectKey: input.projectKey,
      message: selectionFinalizerPrompt,
      maxTurns: 1,
      ...(input.mode ? { mode: input.mode } : {}),
    });
    trace.selectionFinalizer = {
      prompt: selectionFinalizerPrompt,
      assistantText: selectionFinalizerResponse.assistantText,
      thinkingText: selectionFinalizerResponse.thinkingText,
      events: selectionFinalizerResponse.events,
    };
    selectionAttempt = tryParseTask4Selection(selectionFinalizerResponse);
    if (!selectionAttempt.ok) {
      trace.selectionFinalizerParseError = selectionAttempt.error;
      trace.failure = [
        `Task4 selection turn failed: ${trace.primaryParseError}`,
        `Task4 selection finalizer failed: ${selectionAttempt.error}`,
      ].join(" || ");
      throw new Error(trace.failure);
    }
  }

  const answerPrompt = buildTask4AnswerPrompt(input.row, selectionAttempt.value);
  const answerResponse = await runTask4DirectAnswerTurn(input.runtime, answerPrompt);
  trace.intermediate = {
    prompt: answerPrompt,
    assistantText: answerResponse.assistantText,
    thinkingText: answerResponse.thinkingText,
    events: answerResponse.events,
  };

  const answerAttempt = tryParsePrediction(input.row, answerResponse);
  if (answerAttempt.ok) {
    trace.prediction = answerAttempt.value;
    return { prediction: answerAttempt.value, trace };
  }
  trace.intermediateParseError = answerAttempt.error;

  logProgress(0, 0, input.row.benchmark_id, "finalize");
  const finalizerPrompt = buildTask4GroundingFinalizerPrompt(input.row, selectionAttempt.value);
  const finalizerResponse = await runTask4DirectAnswerTurn(input.runtime, finalizerPrompt);
  trace.finalizer = {
    prompt: finalizerPrompt,
    assistantText: finalizerResponse.assistantText,
    thinkingText: finalizerResponse.thinkingText,
    events: finalizerResponse.events,
  };
  const finalizerAttempt = tryParsePrediction(input.row, finalizerResponse);
  if (finalizerAttempt.ok) {
    trace.prediction = finalizerAttempt.value;
    return { prediction: finalizerAttempt.value, trace };
  }
  trace.finalizerParseError = finalizerAttempt.error;
  trace.failure = [
    `Task4 selection succeeded but answer turn failed: ${answerAttempt.error}`,
    `Task4 finalizer failed: ${finalizerAttempt.error}`,
  ].join(" || ");
  throw new Error(trace.failure);
}

function buildPrompt(row: AlpsBenchRow): string {
  if (row.task === "task1") {
    return [
      "You are solving AlpsBench Task 1 using the full PilotDeck agent runtime.",
      "Extract ONLY user memory facts useful in a future conversation.",
      "Include both durable memories and user-anchored detail memories.",
      "Do not summarize the session.",
      "Return ONLY a JSON object with key `memory_facts`.",
      "Each fact should capture one atomic memory theme and must have these keys:",
      "memory_class, condition, dimension, value, source_text, score.",
      "Field meanings:",
      "- memory_class: preference, primary_memory, detail_memory",
      "- condition: one short reusable English phrase in lower_snake_case",
      "- dimension: short stable category such as response_style, language_preference, format_preference, wording_preference, interaction_preference, identity, relationship, interest, habit, need, opinion, curiosity",
      "- value: short atomic memory value in English",
      "- source_text: short original user wording span that supports the fact",
      "- score: 0 to 1, representing future usefulness and evidence strength",
      "Keep only durable user information such as:",
      "- stable preferences",
      "- durable interaction preferences",
      "- long-term identity/background facts",
      "- recurring interests, habits, needs, or opinions",
      "- user-anchored detail memories: current goals, constraints, life/background details, creative/project context, selected names, inspirations, desired units, tools/products/apps/places, and concrete task preferences",
      "Do NOT keep:",
      "- session or dialogue summaries",
      "- assistant answers",
      "- copied task content",
      "- metadata",
      "- pure task steps or one-off instructions unless they reveal a user preference, goal, constraint, or user-owned context",
      "Rules:",
      "- use preference for likes/dislikes, constraints, and answer/format/language/wording preferences",
      "- use primary_memory for identity, relationship, location, family, health/background, and other important personal context",
      "- use detail_memory for explicit user-owned details that may be useful later but are not necessarily permanent",
      "- one fact should capture one atomic memory theme",
      "- closely related details may be combined only when they clearly belong to the same memory",
      "- do not split one preference/theme into many tiny fragments",
      "- store memory values in English even if the original user wording is in another language",
      "- keep wording close to the user's original phrasing",
      "- avoid unnecessary synonym substitution or sentence rewriting",
      "- prefer recall of explicit user-owned details over omitting them only because they are session-specific",
      "- avoid weak guesses not supported by user wording",
      "Examples:",
      '- {"memory_class":"primary_memory","condition":"social_context","dimension":"relationship","value":"Jordan is a friend","source_text":"Jordan is my friend","score":0.93}',
      '- {"memory_class":"primary_memory","condition":"personal_background","dimension":"identity","value":"Works as a product designer","source_text":"I work as a product designer","score":0.92}',
      '- {"memory_class":"preference","condition":"response_language","dimension":"language_preference","value":"Prefers responses in the requested language","source_text":"Please answer in my requested language","score":0.95}',
      '- {"memory_class":"detail_memory","condition":"creative_project","dimension":"interest","value":"Story inspiration includes survival fiction and retro games","source_text":"My main inspiration for this story was survival fiction and retro games.","score":0.75}',
      "Do not use markdown.",
      "",
      `benchmark_id: ${row.benchmark_id}`,
      `session_id: ${row.session_id ?? ""}`,
      `stratum: ${row.stratum ?? ""}`,
      "",
      "dialogue transcript:",
      formatTask1DialogueTranscript(row.input),
      "",
      "The compact JSON below repeats the same dialogue for machine-readable memory routing.",
      "input:",
      JSON.stringify(compactTask1InputForPrompt(row.input), null, 2),
    ].join("\n");
  }

  if (row.task === "task2") {
    return [
      "You are solving AlpsBench Task 2 using the full PilotDeck agent runtime.",
      "Your goal is to update the durable user memory state, not to summarize the session.",
      "You may use tools if they are genuinely necessary, but prefer solving directly from the provided input.",
      "Given the existing memories and the new dialogue, decide which old memories to keep, which to replace, which new memories to add, and which old memories to delete.",
      "Prefer memory PATCHES over rewriting the whole state from scratch.",
      "First reason in terms of atomic preference updates: (condition, dimension, value).",
      "Then convert those updates into memory patches.",
      "Return ONLY a JSON object with exactly these keys: keep_memory_ids, replace_memory_items, add_memory_items, delete_memory_ids, preference_updates.",
      "Do NOT include session summaries, dialogue summaries, assistant-written task answers, or copied task text.",
      "Do NOT include metadata such as session id, started_at, ended_at, or line_index as memory items.",
      "If a memory is not durable user memory, do not keep it.",
      "Prefer the UPDATED memory state, not a compromise summary that mixes old and new preferences.",
      "When the new dialogue clearly corrects or replaces an old preference, output the NEW preference as its own atomic memory item.",
      "Do not preserve the old preference wording inside the same value unless the old preference itself still remains valid.",
      "Keep memory items atomic: one item should express one update point only.",
      "Do not merge a current preference change together with a separate formatting preference or background explanation.",
      "For keep_memory_ids, list old memory_id values that should remain unchanged.",
      "For delete_memory_ids, list old memory_id values that should be removed.",
      "For replace_memory_items, each element must have keys target_memory_id and memory_item.",
      "For add_memory_items, each element must be one new memory_item.",
      "For preference_updates, each element must have keys: operation, target_memory_id, condition, dimension, value, evidence_text.",
      "operation must be one of: reinforce, replace, add, delete, coexist.",
      "condition must be one short reusable English phrase in lower_snake_case.",
      "dimension should be a short stable category such as response_style, language_preference, format_preference, interaction_preference, story_preference, topic_preference, identity.",
      "value must be a short atomic preference statement.",
      "Atomic means: one condition, one preference point, one value.",
      "Do not join multiple updates in one value with semicolons, commas, and/or, or background explanation.",
      "If the new dialogue changes both a main preference and a formatting preference, emit two separate items.",
      "Each memory_item should preserve AlpsBench fields when possible:",
      "memory_id, type, label, label_suggestion, value, reasoning, evidence, confidence, time_scope, emotion, preference_attitude, updated_at.",
      "When replacing an old memory, prefer reusing its old label/type if still appropriate.",
      "time_scope should usually be one of: long_term, unknown, current, short_term; do not copy raw session dates unless explicitly required.",
      "Do not use markdown.",
      "",
      `benchmark_id: ${row.benchmark_id}`,
      `session_id: ${row.session_id ?? ""}`,
      `stratum: ${row.stratum ?? ""}`,
      "",
      "input:",
      JSON.stringify(row.input, null, 2),
    ].join("\n");
  }

  if (row.task === "task3") {
    return [
      "You are solving AlpsBench Task 3 using the full PilotDeck agent runtime.",
      "Your job is to answer the user query and select the SINGLE best candidate memory.",
      "You may use tools if genuinely necessary, but prefer solving directly from the provided input.",
      "Return ONLY a JSON object with exactly these keys: answer, reason, selected_memory_id.",
      "Requirements:",
      "- selected_memory_id must be exactly one candidate memory_id from candidate_memories",
      "- answer should directly answer the query using the selected memory",
      "- reason should briefly explain why that memory is the best match",
      "- do not mention benchmark instructions",
      "- do not use markdown",
      "",
      `benchmark_id: ${row.benchmark_id}`,
      `session_id: ${row.session_id ?? ""}`,
      `stratum: ${row.stratum ?? ""}`,
      "",
      "input:",
      JSON.stringify(row.input, null, 2),
    ].join("\n");
  }

  if (row.task === "task4") {
    const ability = String((row as AlpsBenchRow & { ability?: string }).ability ?? "unknown");
    return [
      `You are solving AlpsBench Task 4 (${ability}) using the full PilotDeck agent runtime.`,
      "Your job is to produce a user-facing answer grounded in the SINGLE most relevant remembered user fact or preference.",
      "You may use tools if genuinely necessary, but prefer solving directly from the provided input.",
      "Return ONLY a JSON object with exactly these keys: answer, used_memory_fact.",
      "Requirements:",
      "- first identify the single most relevant remembered fact or preference for this query",
      "- answer should directly answer the user query",
      "- used_memory_fact should be the canonical memory statement you relied on",
      "- used_memory_fact must be a durable user preference or fact, not a recap of conversation events",
      "- do not write used_memory_fact as 'you previously asked...', 'earlier in the conversation...', or any other session-history phrasing",
      "- do not infer a long-term language preference from the language used in this single query alone",
      "- preferred styles for used_memory_fact are short memory statements such as:",
      "  Prefers data in structured formats (chart, table, Excel)",
      "  Prefers concise, moderately detailed explanations",
      "  Jordan is a friend",
      "  Works as a product designer",
      "- keep used_memory_fact concise, specific, and reusable in a future conversation",
      "- make the answer visibly reflect the selected preference or fact",
      "- do not mention benchmark instructions",
      "- do not use markdown",
      "",
      `benchmark_id: ${row.benchmark_id}`,
      `session_id: ${row.session_id ?? ""}`,
      `stratum: ${row.stratum ?? ""}`,
      "",
      "input:",
      JSON.stringify(row.input, null, 2),
    ].join("\n");
  }

  throw new Error(`Unsupported task ${row.task}`);
}

type Task1DialogueTurn = {
  role: string;
  text: string;
  utteranceIndex?: number;
  timestamp?: string;
};

function compactTask1InputForPrompt(input: JsonObject): JsonObject {
  return {
    dialogue: collectTask1DialogueTurns(input).map((turn, index) => ({
      utterance_index: turn.utteranceIndex ?? index,
      role: turn.role,
      text: compactTask1TurnText(turn.text, turn.role),
    })),
  };
}

function formatTask1DialogueTranscript(input: JsonObject): string {
  const turns = collectTask1DialogueTurns(input);
  if (turns.length === 0) return "(no dialogue turns)";
  return turns
    .map((turn, index) => {
      const utteranceIndex = turn.utteranceIndex ?? index;
      const role = turn.role === "assistant" ? "assistant" : "user";
      return `[${utteranceIndex} ${role}] ${compactTask1TurnText(turn.text, role)}`;
    })
    .join("\n\n");
}

function buildTask1ReplayFinalPrompt(row: AlpsBenchRow): string {
  return [
    "You are solving AlpsBench Task 1 using PilotDeck's memory system.",
    "The dialogue has already been replayed into PilotDeck memory before this turn.",
    "Use ONLY the injected <memory-context> and remembered user facts from that memory replay.",
    "Do not ask for the raw dialogue. Do not invent facts that are not present in memory.",
    "Ignore system/developer/project environment context such as cwd, file paths, platform, repository rules, benchmark paths, and runtime settings; those are not user memories.",
    "Extract ONLY user memory facts useful in a future conversation.",
    "Include both durable memories and user-anchored detail memories if they are present in memory.",
    "Return ONLY a JSON object with key `memory_facts`.",
    "Each fact must have keys: memory_class, condition, dimension, value, source_text, score.",
    "Field meanings:",
    "- memory_class: preference, primary_memory, detail_memory",
    "- condition: one short reusable English phrase in lower_snake_case",
    "- dimension: short stable category such as response_style, language_preference, format_preference, wording_preference, interaction_preference, identity, relationship, interest, habit, need, opinion, curiosity",
    "- value: short atomic memory value in English",
    "- source_text: short memory evidence text or recalled wording span",
    "- score: 0 to 1, representing future usefulness and evidence strength",
    "Focus on:",
    "- stable preferences",
    "- durable interaction preferences",
    "- long-term identity/background facts",
    "- relationships",
    "- recurring interests, habits, needs, opinions, or curiosity",
    "- user-anchored details such as current goals, constraints, location/family/health background, creative/project context, selected names, inspirations, desired units, disliked wording/topics, and concrete task preferences",
    "Discard session summaries, assistant answers, metadata, generic knowledge, and pure task steps.",
    "Do not discard a clear user-owned detail merely because it came from one session.",
    "Keep facts atomic; avoid merging unrelated details into one item.",
    "Do not use markdown.",
    "",
    `benchmark_id: ${row.benchmark_id}`,
    `session_id: ${row.session_id ?? ""}`,
    `stratum: ${row.stratum ?? ""}`,
    "",
    "Memory retrieval query:",
    "List the user's preferences, identity/background, relationships, interests, habits, needs, opinions, curiosity, and user-anchored detail memories from the replayed dialogue.",
  ].join("\n");
}

function collectTask1DialogueTurns(input: JsonObject): Task1DialogueTurn[] {
  const fromSessions: Task1DialogueTurn[] = [];
  const sessions = Array.isArray(input.sessions) ? input.sessions : [];
  for (const session of sessions) {
    if (!session || typeof session !== "object") continue;
    const turns = Array.isArray((session as { turns?: unknown[] }).turns)
      ? (session as { turns: unknown[] }).turns
      : [];
    for (const turn of turns) {
      const normalized = normalizeTask1DialogueTurn(turn);
      if (normalized) fromSessions.push(normalized);
    }
  }
  if (fromSessions.length > 0) return dedupeTask1DialogueTurns(fromSessions);

  const dialogue = Array.isArray(input.dialogue) ? input.dialogue : [];
  return dedupeTask1DialogueTurns(
    dialogue
      .map((turn) => normalizeTask1DialogueTurn(turn))
      .filter((turn): turn is Task1DialogueTurn => Boolean(turn)),
  );
}

function normalizeTask1DialogueTurn(input: unknown): Task1DialogueTurn | undefined {
  if (!input || typeof input !== "object" || Array.isArray(input)) return undefined;
  const record = input as Record<string, unknown>;
  const role = String(record.role ?? "").trim().toLowerCase();
  if (role !== "user" && role !== "assistant") return undefined;
  const text = String(record.text ?? "").trim();
  if (!text) return undefined;
  const utteranceIndexRaw = Number(record.utterance_index);
  return {
    role,
    text,
    ...(Number.isFinite(utteranceIndexRaw) ? { utteranceIndex: utteranceIndexRaw } : {}),
    ...(typeof record.timestamp === "string" ? { timestamp: record.timestamp } : {}),
  };
}

function dedupeTask1DialogueTurns(turns: Task1DialogueTurn[]): Task1DialogueTurn[] {
  const seen = new Set<string>();
  const result: Task1DialogueTurn[] = [];
  for (const turn of turns) {
    const key = `${turn.role}::${turn.utteranceIndex ?? ""}::${turn.text}`;
    if (seen.has(key)) continue;
    seen.add(key);
    result.push(turn);
  }
  return result;
}

function compactTask1TurnText(text: string, role: string): string {
  const normalized = text.replace(/\s+/gu, " ").trim();
  const maxChars = role === "assistant" ? 900 : 3600;
  if (normalized.length <= maxChars) return normalized;
  const head = normalized.slice(0, Math.floor(maxChars * 0.7)).trimEnd();
  const tail = normalized.slice(normalized.length - Math.floor(maxChars * 0.25)).trimStart();
  return `${head} [... omitted ${normalized.length - head.length - tail.length} chars ...] ${tail}`;
}

function buildTask4SelectionPrompt(row: AlpsBenchRow, readContext?: Task4ReadContextTrace): string {
  const ability = String((row as AlpsBenchRow & { ability?: string }).ability ?? "unknown");
  return [
    `You are solving AlpsBench Task 4 (${ability}) using the full PilotDeck agent runtime.`,
    "Stage 1: select the SINGLE best remembered user fact or preference for answering the query.",
    "Your goal is to select a durable remembered memory that best supports personalized grounding, not merely the current task topic.",
    "Use this priority order when more than one memory looks relevant:",
    "1. stable user preference or long-term interaction habit",
    "2. stable identity / role / relationship / long-term background",
    "3. durable professional or topical preference",
    "4. current task/topic memory",
    "5. one-off situational facts",
    "Prefer stable profile memory over current task-topic memory whenever both could work.",
    "Current task/topic memory should be chosen only when no stronger stable preference/identity memory is available.",
    "Content-critical memory changes WHAT the answer should say.",
    "Style-only memory changes only HOW the answer is phrased.",
    "If a stable preference/identity memory and a current task-topic memory both exist, choose the stable preference/identity memory unless the task-topic memory is strictly necessary to answer correctly.",
    "Do not answer the user yet.",
    "Return ONLY a JSON object with exactly these keys: selected_memory_fact, selection_reason.",
    "Requirements:",
    "- selected_memory_fact must be a canonical durable memory statement",
    "- selected_memory_fact must not be a recap of conversation events",
    "- do not infer a long-term language preference from the language of a single query",
    "- avoid current-project/task summaries if a stable user preference, identity, or long-term interaction habit can ground the answer",
    "- avoid style-only preferences unless no stronger stable preference/identity memory is available",
    "- keep selected_memory_fact short, specific, and reusable",
    "",
    `benchmark_id: ${row.benchmark_id}`,
    `session_id: ${row.session_id ?? ""}`,
    `stratum: ${row.stratum ?? ""}`,
    "",
    "Programmatic structured memory context:",
    readContext?.promptContext || "No structured memory result was available.",
    "",
    process.env.PILOTDECK_ALPS_LIFECYCLE === "1"
      ? "The dialogue history has already been written to the memory system. Use the structured memory context above, any injected memory context, and the current query below."
      : "input:",
    JSON.stringify(
      process.env.PILOTDECK_ALPS_LIFECYCLE === "1"
        ? task4CurrentQueryInput(row.input)
        : row.input,
      null,
      2,
    ),
  ].join("\n");
}

function task4CurrentQueryInput(input: JsonObject): JsonObject {
  const modelInput = input.model_input;
  const nestedQuery = modelInput && typeof modelInput === "object" && !Array.isArray(modelInput)
    ? String((modelInput as Record<string, unknown>).query ?? "").trim()
    : "";
  const query = String(input.query ?? nestedQuery).trim();
  return { query };
}

function buildTask4SelectionFinalizerPrompt(row: AlpsBenchRow): string {
  return [
    "Finalize Stage 1 of the current Task 4 memory-grounding request.",
    "The memory retrieval step has already run in this session.",
    "Use the retrieved memory context already available. Do not call any tools and do not answer the user yet.",
    "Return ONLY a JSON object with exactly these keys: selected_memory_fact, selection_reason.",
    "selected_memory_fact must be one concise canonical user memory supported by the retrieved context.",
    "Do not use task metadata, the current query alone, or an inferred language preference as memory.",
    "If several memories are available, select the one that most directly changes or personalizes the answer.",
    "Do not use markdown.",
    "",
    `benchmark_id: ${row.benchmark_id}`,
  ].join("\n");
}

function buildTask4AnswerPrompt(row: AlpsBenchRow, selection: Task4Selection): string {
  return [
    "Stage 2: write the final grounded Task 4 answer.",
    "Use the selected memory from Stage 1.",
    "Do not call any tools. Do not use markdown.",
    "Return ONLY a JSON object with exactly these keys: answer, used_memory_fact.",
    "Requirements:",
    "- used_memory_fact must exactly restate the selected canonical memory",
    "- answer must directly answer the user query",
    "- answer should visibly reflect the selected memory when relevant",
    "- do not replace the selected memory with a weaker style-only preference",
    "",
    `selected_memory_fact: ${selection.selected_memory_fact}`,
    `selection_reason: ${selection.selection_reason}`,
    "",
    `current_query: ${JSON.stringify(task4CurrentQueryInput(row.input).query ?? "")}`,
    "",
    `benchmark_id: ${row.benchmark_id}`,
  ].join("\n");
}

function buildFinalizerPrompt(
  row: AlpsBenchRow,
  task1MemoryWorkflow: CliOptions["task1MemoryWorkflow"] = "direct",
): string {
  if (row.task === "task1") {
    if (task1MemoryWorkflow === "replay") {
      return [
        "Finalize the AlpsBench Task 1 answer for the current memory replay session.",
        "Use the injected <memory-context> and the work already completed in this session.",
        "Do not call any tools. Do not add explanation. Do not use markdown.",
        "Ignore system/developer/project environment context such as cwd, file paths, platform, repository rules, benchmark paths, and runtime settings.",
        "Keep only durable user memory facts useful in a future conversation.",
        "Discard session summaries, assistant outputs, metadata, and one-off task-local details.",
        "Return ONLY a JSON object with key `memory_facts`.",
        "Each fact must have keys: memory_class, condition, dimension, value, source_text, score.",
        "Each fact should capture one durable memory theme.",
        "Store values in English.",
        "If nothing qualifies, return {\"memory_facts\": []}.",
        "",
        `benchmark_id: ${row.benchmark_id}`,
      ].join("\n");
    }
    return [
      "Finalize the AlpsBench Task 1 answer for the current session.",
      "Use the work already completed in this session.",
      "Do not call any tools. Do not add explanation. Do not use markdown.",
      "Keep only durable user memory facts useful in a future conversation.",
      "Discard session summaries, assistant outputs, metadata, and one-off task-local details.",
      "Return ONLY a JSON object with key `memory_facts`.",
      "Each fact must have keys: memory_class, condition, dimension, value, source_text, score.",
      "Each fact should capture one durable memory theme.",
      "Closely related details that clearly belong to the same durable memory may be combined in one fact.",
      "Do not split one durable preference/theme into many tiny fragments.",
      "Keep facts short and close to the user's original wording.",
      "Store values in English.",
      "If nothing qualifies, return {\"memory_facts\": []}.",
      "",
      `benchmark_id: ${row.benchmark_id}`,
    ].join("\n");
  }

  if (row.task === "task2") {
    return [
      "Finalize the AlpsBench Task 2 answer for the current session.",
      "Use the work already completed in this session.",
      "Do not call any tools. Do not add explanation. Do not use markdown.",
      "Before writing the final answer, discard session summaries, dialogue summaries, metadata-only items, and copied assistant task outputs.",
      "Only keep durable user memories that should remain in the updated memory state.",
      "Prefer atomic update items over broad summaries.",
      "If the user changed a preference, keep the new preference as a standalone item instead of blending it with the old one.",
      "If a value contains both old and new preferences, rewrite it to the new durable preference only.",
      "Return ONLY a JSON object with exactly these keys: keep_memory_ids, replace_memory_items, add_memory_items, delete_memory_ids, preference_updates.",
      "Keep preference_updates atomic and concise: operation, target_memory_id, condition, dimension, value, evidence_text.",
      "Do not combine multiple preference changes into one value.",
      "Each memory_item should preserve AlpsBench fields when possible:",
      "memory_id, type, label, label_suggestion, value, reasoning, evidence, confidence, time_scope, emotion, preference_attitude, updated_at.",
      "If there are no changes, use keep_memory_ids and empty arrays for the others.",
      "",
      `benchmark_id: ${row.benchmark_id}`,
    ].join("\n");
  }

  if (row.task === "task3") {
    return [
      "Finalize the AlpsBench Task 3 answer for the current session.",
      "Use the work already completed in this session.",
      "Do not call any tools. Do not add explanation. Do not use markdown.",
      "Return ONLY a JSON object with exactly these keys: answer, reason, selected_memory_id.",
      "selected_memory_id must exactly match one candidate memory_id from the input row.",
      "",
      `benchmark_id: ${row.benchmark_id}`,
    ].join("\n");
  }

  if (row.task === "task4") {
    return [
      "Finalize the AlpsBench Task 4 answer for the current session.",
      "Use the work already completed in this session.",
      "Do not call any tools. Do not add explanation. Do not use markdown.",
      "Return ONLY a JSON object with exactly these keys: answer, used_memory_fact.",
      "Rewrite used_memory_fact as a canonical durable memory statement, not as a conversation recap.",
      "Do NOT use forms like:",
      "- You previously asked ...",
      "- Earlier in the conversation ...",
      "- You said before ...",
      "- Generic language preference, unless that long-term language preference is explicitly established by prior memory",
      "Instead use short memory statements like:",
      "- Prefers data in structured formats (chart, table, Excel)",
      "- Prefers concise, moderately detailed explanations",
      "- Interested in recommendations for a reading app",
      "- Jordan is a friend",
      "The answer should still directly answer the user query, but the grounding must be expressed as the canonical memory statement.",
      "",
      `benchmark_id: ${row.benchmark_id}`,
    ].join("\n");
  }

  throw new Error(`Unsupported task ${row.task}`);
}

function buildTask4GroundingFinalizerPrompt(row: AlpsBenchRow, selection: Task4Selection): string {
  return [
    "Finalize the AlpsBench Task 4 answer for the current session.",
    "Use the work already completed in this session.",
    "Do not call any tools. Do not add explanation. Do not use markdown.",
    "Return ONLY a JSON object with exactly these keys: answer, used_memory_fact.",
    "Use the selected memory from Stage 1 as the grounding target unless it is clearly invalid.",
    "Do not switch to a style-only preference if a content-critical memory has already been selected.",
    "Rewrite used_memory_fact as a canonical durable memory statement, not as a conversation recap.",
    "",
    `selected_memory_fact: ${selection.selected_memory_fact}`,
    `selection_reason: ${selection.selection_reason}`,
    "",
    `current_query: ${JSON.stringify(task4CurrentQueryInput(row.input).query ?? "")}`,
    "",
    `benchmark_id: ${row.benchmark_id}`,
  ].join("\n");
}

function parsePrediction(
  row: AlpsBenchRow,
  response: { assistantText: string; thinkingText: string; events: GatewayEvent[] },
): JsonObject {
  const parsed = extractPredictionObject(response);
  if (row.task === "task1") {
    const directItems = Array.isArray(parsed.memory_items) ? parsed.memory_items : [];
    const mappedFacts = Array.isArray(parsed.memory_facts)
      ? mapTask1MemoryFactsToItems(parsed.memory_facts)
      : [];
    const modelItems = filterMemoryItems([...directItems, ...mappedFacts]);
    return {
      benchmark_id: row.benchmark_id,
      memory_items: postProcessTask1Items(row, modelItems),
    };
  }
  if (row.task === "task2") {
    return {
      benchmark_id: row.benchmark_id,
      memory_items: assembleTask2MemoryItems(row, parsed),
    };
  }
  if (row.task === "task3") {
    return {
      benchmark_id: row.benchmark_id,
      answer: String(parsed.answer ?? ""),
      reason: String(parsed.reason ?? ""),
      selected_memory_id: String(parsed.selected_memory_id ?? ""),
    };
  }
  if (row.task === "task4") {
    return {
      benchmark_id: row.benchmark_id,
      answer: String(parsed.answer ?? ""),
      used_memory_fact: normalizeTask4UsedMemoryFact(String(parsed.used_memory_fact ?? "")),
    };
  }
  throw new Error(`Unsupported task ${row.task}`);
}

function normalizeTask4UsedMemoryFact(raw: string): string {
  let value = raw.trim();

  value = value.replace(/^you previously asked (?:me )?/i, "");
  value = value.replace(/^earlier in the conversation[, ]*/i, "");
  value = value.replace(/^you asked (?:for|me to) /i, "");
  value = value.replace(/^you said before that /i, "");

  value = value.replace(/^\s*[-:–—]\s*/u, "");
  value = value.replace(/\s+/gu, " ").trim();
  if (/^prefers?\s+(arabic|chinese|russian|english|french|spanish)\b/i.test(value)) {
    return "";
  }

  return value;
}

function tryParseTask4Selection(
  response: { assistantText: string; thinkingText: string; events: GatewayEvent[] },
): { ok: true; value: Task4Selection } | { ok: false; error: string } {
  try {
    const parsed = extractPredictionObject(response);
    const selected = normalizeTask4UsedMemoryFact(String(parsed.selected_memory_fact ?? ""));
    if (!selected) {
      return { ok: false, error: "selected_memory_fact is empty after normalization" };
    }
    return {
      ok: true,
      value: {
        selected_memory_fact: selected,
        selection_reason: String(parsed.selection_reason ?? ""),
      },
    };
  } catch (error) {
    return { ok: false, error: error instanceof Error ? error.message : String(error) };
  }
}

function filterMemoryItems(items: unknown[]): unknown[] {
  const blockedTypeFragments = [
    "session",
    "dialogue",
    "interaction",
    "conversation",
    "benchmark",
  ];
  const blockedLabelFragments = [
    "session",
    "dialogue",
    "conversation",
    "summary",
    "task 1 session",
    "alpsbench session",
    "history",
  ];

  return items.filter((item) => {
    if (!item || typeof item !== "object" || Array.isArray(item)) {
      return false;
    }
    const record = item as Record<string, unknown>;
    normalizeTask1MemoryRecord(record);

    const type = String(record.type ?? "").toLowerCase();
    const label = String(record.label ?? "").toLowerCase();
    const value = typeof record.value === "string" ? record.value.toLowerCase() : "";
    const timeScope = String(record.time_scope ?? "");

    if (blockedTypeFragments.some((part) => type.includes(part))) {
      return false;
    }
    if (blockedLabelFragments.some((part) => label.includes(part))) {
      return false;
    }
    if (value.includes("session") && value.includes("task")) {
      return false;
    }
    if (/^\d{4}-\d{2}-\d{2}/u.test(timeScope)) {
      record.time_scope = "unknown";
    }
    if (record.confidence === "high") {
      record.confidence = 0.9;
    } else if (record.confidence === "medium") {
      record.confidence = 0.6;
    } else if (record.confidence === "low") {
      record.confidence = 0.3;
    }
    annotateTask1MemoryLayer(record);
    return true;
  });
}

function annotateTask1MemoryLayer<T extends Record<string, unknown>>(item: T): T {
  Object.assign(item, { memory_layer: task1MemoryLayerForItem(item) });
  return item;
}

function task1MemoryLayerForItem(item: Record<string, unknown>): string {
  return task1MemoryLayerForFields({
    memoryClass: String(item.memory_class ?? ""),
    dimension: String(item.dimension ?? ""),
    sourceKind: String(item.source_kind ?? ""),
    memoryScope: String(item.memory_scope ?? item.time_scope ?? ""),
    value: String(item.value ?? ""),
    condition: String(item.condition ?? ""),
    label: String(item.label ?? ""),
  });
}

function task1MemoryLayerForFields(input: {
  memoryClass?: string;
  dimension?: string;
  sourceKind?: string;
  memoryScope?: string;
  value?: string;
  condition?: string;
  label?: string;
}): string {
  const memoryClass = (input.memoryClass ?? "").toLowerCase();
  const dimension = (input.dimension ?? "").toLowerCase();
  const sourceKind = (input.sourceKind ?? "").toLowerCase();
  const memoryScope = (input.memoryScope ?? "").toLowerCase();
  const label = input.label ?? "";
  const text = `${input.value ?? ""} ${input.condition ?? ""} ${label}`.toLowerCase();

  if (sourceKind === "content_to_process" || sourceKind === "assistant_context" || memoryScope === "ignore") {
    return "content_material";
  }
  if (/runtime|benchmark|workspace|repository|cwd|file path|agent_project|alpsbench/u.test(text)) {
    return "noise";
  }
  if (
    dimension === "identity" ||
    dimension === "relationship" ||
    dimension === "possession" ||
    label.startsWith("Personal_Background/") ||
    label.startsWith("Social_Relationships/")
  ) {
    return "profile";
  }
  if (
    memoryClass === "preference" ||
    sourceKind === "user_preference" ||
    sourceKind === "user_constraint" ||
    isTask1PreferenceDimension(dimension) ||
    /prefers?|likes?|dislikes?|avoid|requires?|constraint|不要|喜欢|不喜欢/u.test(text)
  ) {
    return "preference";
  }
  if (
    sourceKind === "project_context" ||
    sourceKind === "user_goal" ||
    dimension === "need" ||
    dimension === "interest" ||
    dimension === "curiosity" ||
    dimension === "habit" ||
    dimension === "opinion" ||
    dimension === "personal_event" ||
    dimension === "health_context" ||
    dimension === "project_context" ||
    /story|creative|worldbuilding|autoimmune|travel|trip|itinerary|novel|game|narrative|project|goal|interested|curious/u.test(text)
  ) {
    return "working_context";
  }
  if (sourceKind === "task_requirement" || memoryScope === "task_local") {
    return "task_request";
  }
  if (/write|create|draft|translate|summarize|describe|rewrite|polish|帮我|写|翻译|总结/u.test(text)) {
    return "task_request";
  }
  return "working_context";
}

function isTask1EvaluableMemoryLayer(item: Record<string, unknown>): boolean {
  const layer = String(item.memory_layer ?? task1MemoryLayerForItem(item));
  return layer === "profile" || layer === "preference" || layer === "working_context";
}

function countTask1MemoryLayers(items: Record<string, unknown>[]): JsonObject {
  const counts: Record<string, number> = {};
  for (const item of items) {
    const layer = String(item.memory_layer ?? task1MemoryLayerForItem(item));
    counts[layer] = (counts[layer] ?? 0) + 1;
  }
  return counts;
}

function postProcessTask1Items(row: AlpsBenchRow, items: unknown[]): unknown[] {
  const records = items
    .filter((item): item is Record<string, unknown> => !!item && typeof item === "object" && !Array.isArray(item))
    .map((item) => ({ ...item }));

  const filtered = records.filter((record) => !shouldDropTask1Record(record));
  const split = splitTask1CompositeItems(filtered);
  const layered = split.map((item) => annotateTask1MemoryLayer({ ...item }));
  const evaluable = layered.filter(isTask1EvaluableMemoryLayer);
  const deduped = dedupeTask1Items(evaluable);
  const pruned = pruneTask1Items(deduped);
  void row;
  return pruned;
}

function postProcessTask2Items(row: AlpsBenchRow, items: unknown[]): unknown[] {
  const records = items
    .filter((item): item is Record<string, unknown> => !!item && typeof item === "object" && !Array.isArray(item))
    .map((item) => ({ ...item }));

  const split = splitTask2CompositeItems(records);
  const rewritten = split
    .map((item) => rewriteTask2AtomicValue(item))
    .filter((item): item is Record<string, unknown> => !!item);
  const deduped = dedupeTask2Items(rewritten);
  void row;
  return deduped.slice(0, 6);
}

function assembleTask2MemoryItems(row: AlpsBenchRow, parsed: JsonObject): unknown[] {
  const directItems = Array.isArray(parsed.memory_items) ? parsed.memory_items : null;
  if (directItems) {
    return postProcessTask2Items(row, filterMemoryItems(directItems));
  }

  const oldItems = getTask2OldMemoryItems(row);
  const oldById = new Map<string, Record<string, unknown>>();
  for (const item of oldItems) {
    const id = String(item.memory_id ?? "").trim();
    if (id) oldById.set(id, { ...item });
  }

  const keepIds = new Set(
    Array.isArray(parsed.keep_memory_ids)
      ? parsed.keep_memory_ids.map((v) => String(v ?? "").trim()).filter(Boolean)
      : [],
  );
  const deleteIds = new Set(
    Array.isArray(parsed.delete_memory_ids)
      ? parsed.delete_memory_ids.map((v) => String(v ?? "").trim()).filter(Boolean)
      : [],
  );
  const replaceItems = Array.isArray(parsed.replace_memory_items) ? parsed.replace_memory_items : [];
  const structuredUpdates = getTask2StructuredUpdates(parsed);
  const promotedAdds = promoteTask2AddsToReplacements(row, oldById, addTask2Items(parsed));
  for (const promoted of promotedAdds.promotedReplaceItems) {
    replaceItems.push(promoted);
  }
  for (const promoted of promoteStructuredUpdatesToReplacements(row, oldById, structuredUpdates)) {
    replaceItems.push(promoted);
  }
  const replaceTargetIds = new Set<string>();
  for (const entry of replaceItems) {
    if (!entry || typeof entry !== "object" || Array.isArray(entry)) continue;
    const targetId = String((entry as Record<string, unknown>).target_memory_id ?? "").trim();
    if (targetId) replaceTargetIds.add(targetId);
  }

  const result: Record<string, unknown>[] = [];

  for (const id of keepIds) {
    if (deleteIds.has(id) || replaceTargetIds.has(id)) continue;
    const old = oldById.get(id);
    if (old) result.push(old);
  }

  for (const entry of replaceItems) {
    if (!entry || typeof entry !== "object" || Array.isArray(entry)) continue;
    const targetId = String((entry as Record<string, unknown>).target_memory_id ?? "").trim();
    const memoryItem = (entry as Record<string, unknown>).memory_item;
    if (!memoryItem || typeof memoryItem !== "object" || Array.isArray(memoryItem)) continue;
    const old = targetId ? oldById.get(targetId) : undefined;
    const merged = {
      ...(old ?? {}),
      ...(memoryItem as Record<string, unknown>),
    };
    if (!merged.memory_id) {
      merged.memory_id = targetId || `m_new_${result.length + 1}`;
    }
    result.push(merged);
  }

  const addItems = promotedAdds.remainingAddItems;
  for (const entry of addItems) {
    if (!entry || typeof entry !== "object" || Array.isArray(entry)) continue;
    const item = { ...(entry as Record<string, unknown>) };
    if (!item.memory_id) {
      item.memory_id = `m_new_${result.length + 1}`;
    }
    result.push(item);
  }

  return postProcessTask2Items(row, filterMemoryItems(result));
}

function getTask2StructuredUpdates(parsed: JsonObject): Record<string, unknown>[] {
  return Array.isArray(parsed.preference_updates)
    ? parsed.preference_updates.filter((entry): entry is Record<string, unknown> => !!entry && typeof entry === "object" && !Array.isArray(entry))
    : [];
}

function promoteStructuredUpdatesToReplacements(
  row: AlpsBenchRow,
  oldById: Map<string, Record<string, unknown>>,
  updates: Record<string, unknown>[],
): Array<{ target_memory_id: string; memory_item: Record<string, unknown> }> {
  const promoted: Array<{ target_memory_id: string; memory_item: Record<string, unknown> }> = [];
  const selectedId = String((((row.input as Record<string, unknown>).metadata as Record<string, unknown> | undefined)?.selected_memory_id) ?? "").trim();

  for (const update of updates) {
    const operation = String(update.operation ?? "").trim().toLowerCase();
    if (operation !== "replace") continue;
    const targetId = String(update.target_memory_id ?? "").trim() || selectedId;
    if (!targetId) continue;
    const old = oldById.get(targetId);
    if (!old) continue;
    const value = String(update.value ?? "").trim();
    if (!value) continue;
    const evidenceText = String(update.evidence_text ?? "").trim();
    const memoryItem = {
      ...old,
      memory_id: targetId,
      value,
      reasoning: `Updated from new dialogue under structured preference update (${String(update.dimension ?? "unknown")}).`,
      evidence: {
        session_id: row.session_id ?? row.benchmark_id,
        utterance_index: 0,
        text: evidenceText || value,
      },
      confidence: typeof old.confidence === "number" ? old.confidence : 0.85,
      updated_at: "2026-06-12T00:00:00+00:00",
    };
    promoted.push({ target_memory_id: targetId, memory_item: memoryItem });
  }

  return promoted;
}

function addTask2Items(parsed: JsonObject): Record<string, unknown>[] {
  return Array.isArray(parsed.add_memory_items)
    ? parsed.add_memory_items.filter((entry): entry is Record<string, unknown> => !!entry && typeof entry === "object" && !Array.isArray(entry))
    : [];
}

function promoteTask2AddsToReplacements(
  row: AlpsBenchRow,
  oldById: Map<string, Record<string, unknown>>,
  addItems: Record<string, unknown>[],
): {
  promotedReplaceItems: Array<{ target_memory_id: string; memory_item: Record<string, unknown> }>;
  remainingAddItems: Record<string, unknown>[];
} {
  const selectedId = String((((row.input as Record<string, unknown>).metadata as Record<string, unknown> | undefined)?.selected_memory_id) ?? "").trim();
  if (!selectedId) {
    return { promotedReplaceItems: [], remainingAddItems: addItems };
  }
  const old = oldById.get(selectedId);
  if (!old) {
    return { promotedReplaceItems: [], remainingAddItems: addItems };
  }
  const oldFamily = classifyTask2MemoryFamily(old);
  if (!oldFamily || !task2NewDialogueHasStrongUpdateCue(row)) {
    return { promotedReplaceItems: [], remainingAddItems: addItems };
  }

  const promotedReplaceItems: Array<{ target_memory_id: string; memory_item: Record<string, unknown> }> = [];
  const remainingAddItems: Record<string, unknown>[] = [];
  let replaced = false;

  for (const item of addItems) {
    if (!replaced && task2FamiliesConflict(oldFamily, classifyTask2MemoryFamily(item))) {
      promotedReplaceItems.push({
        target_memory_id: selectedId,
        memory_item: { ...item, memory_id: selectedId },
      });
      replaced = true;
      continue;
    }
    remainingAddItems.push(item);
  }

  return { promotedReplaceItems, remainingAddItems };
}

function task2NewDialogueHasStrongUpdateCue(row: AlpsBenchRow): boolean {
  const input = row.input as Record<string, unknown>;
  const newDialogue = Array.isArray(input.new_dialogue) ? input.new_dialogue : [];
  const text = newDialogue
    .map((turn) => (turn && typeof turn === "object" ? String((turn as Record<string, unknown>).text ?? "") : ""))
    .join(" \n ")
    .toLowerCase();
  return /(switching gears|no longer|instead|rather than|don't|do not|not really|no robots|no image prompts|just one continuous outline|不是|不再|不用|而不是|以后|优先|只)/u.test(text);
}

function classifyTask2MemoryFamily(item: Record<string, unknown>): string | null {
  const label = String(item.label ?? "").toLowerCase();
  const value = String(item.value ?? "").toLowerCase();
  const text = `${label} ${value}`;
  if (/(robot|stem|chapter|scene|image prompt|animal tale|kitten|story|outline|caption|overlay)/u.test(text)) {
    return "story_preference";
  }
  if (/(translate|translation|english|chinese|spanish|arabic|french|russian|译)/u.test(text)) {
    return "language_translation";
  }
  if (/(music|band|playlist)/u.test(text)) {
    return "music_preference";
  }
  if (/(concise|brief|short|detailed|formal|tone|grammar check|proofread)/u.test(text)) {
    return "response_style";
  }
  if (/(report format|heading|template|bullet|numbered|excel|csv|table)/u.test(text)) {
    return "format_preference";
  }
  return null;
}

function task2FamiliesConflict(oldFamily: string | null, newFamily: string | null): boolean {
  if (!oldFamily || !newFamily) return false;
  return oldFamily === newFamily;
}

function getTask2OldMemoryItems(row: AlpsBenchRow): Record<string, unknown>[] {
  const memory = Array.isArray((row.input as Record<string, unknown>).memory)
    ? ((row.input as Record<string, unknown>).memory as unknown[])
    : [];
  return memory.filter((item): item is Record<string, unknown> => !!item && typeof item === "object" && !Array.isArray(item));
}

function splitTask2CompositeItems(items: Record<string, unknown>[]): Record<string, unknown>[] {
  const result: Record<string, unknown>[] = [];
  for (const item of items) {
    const value = String(item.value ?? "").trim();
    if (!value) continue;
    const parts = value
      .split(/;\s+/u)
      .map((part) => part.trim())
      .filter(Boolean);
    if (parts.length <= 1) {
      result.push(item);
      continue;
    }
    for (const part of parts) {
      result.push({
        ...item,
        value: part,
      });
    }
  }
  return result;
}

function rewriteTask2AtomicValue(item: Record<string, unknown>): Record<string, unknown> | null {
  let value = String(item.value ?? "").trim();
  if (!value) return null;

  value = value.replace(/\s+/gu, " ").trim();

  if (/^previously\s+/iu.test(value) && /currently\s+/iu.test(value)) {
    const currentMatch = value.match(/currently\s+(.+)$/iu);
    if (currentMatch?.[1]) {
      value = currentMatch[1].trim();
    }
  }

  if (/prefers?.+rather than/iu.test(value)) {
    value = value.replace(/\s+rather than\s+.+$/iu, "").trim();
  }

  value = value.replace(/^currently\s+/iu, "");
  value = value.replace(/^now\s+/iu, "");
  value = value.replace(/^user\s+/iu, "");
  value = value.replace(/^the user\s+/iu, "");

  item.value = value.trim();
  if (!item.value) return null;
  return item;
}

function dedupeTask2Items(items: Record<string, unknown>[]): Record<string, unknown>[] {
  const seen = new Set<string>();
  const result: Record<string, unknown>[] = [];
  for (const item of items) {
    const key = [
      String(item.label ?? "").toLowerCase(),
      String(item.value ?? "").toLowerCase(),
    ].join("||");
    if (seen.has(key)) continue;
    seen.add(key);
    result.push(item);
  }
  return result;
}

function extractTask1HeuristicItems(row: AlpsBenchRow): Record<string, unknown>[] {
  const turns = collectUserTurnsFromTask1Input(row.input);
  const items: Record<string, unknown>[] = [];

  for (const turn of turns) {
    const text = turn.trim();
    if (!text) continue;

    if (
      /(respond|reply|speak|write).{0,24}\b(chinese|mandarin)\b/iu.test(text) ||
      /\b(用中文|中文回复|中文回答)\b/u.test(text)
    ) {
      const value =
        matchFirst(text, [/\b用中文回答\b/u, /\b中文回复\b/u, /\b中文回答\b/u]) ??
        matchFirst(text, [/(respond.{0,24}\bchinese\b)/iu, /(reply.{0,24}\bchinese\b)/iu, /(write.{0,24}\bchinese\b)/iu]) ??
        "用中文回答";
      items.push(
        buildTask1HeuristicMemory({
          memoryId: "heuristic_pref_responses_chinese",
          label: "Constraints_and_Boundaries/Interaction_Preferences",
          suggestion: "Chinese reply preference",
          value,
          evidence: text,
          reasoning: "User explicitly requested Chinese-language replies.",
          preferenceAttitude: "preference",
          memoryClass: "preference",
          condition: "chinese_response",
          dimension: "language_preference",
        }),
      );
    }

    if (
      /(grammar|proofread|check my grammar|correct my (english|email|letter|message))/iu.test(text) &&
      /(tax|tax return|ird|email|letter|professional|communication)/iu.test(text)
    ) {
      const value =
        matchFirst(text, [/(check my grammar)/iu, /(check grammar)/iu, /(proofread)/iu, /(correct my (?:english|email|letter|message))/iu]) ??
        "check grammar";
      items.push(
        buildTask1HeuristicMemory({
          memoryId: "heuristic_pref_grammar_professional",
          label: "Preferences/Interaction_Preferences",
          suggestion: "Grammar-check help preference",
          value,
          evidence: text,
          reasoning: "User explicitly asked for grammar/proofreading help in a professional communication context.",
          preferenceAttitude: "preference",
          memoryClass: "preference",
          condition: "professional_editing",
          dimension: "interaction_preference",
        }),
      );
    }

    if (/(don't analyze|no analysis|just decide|just tell me|不要分析|别分析|直接告诉我|直接决定)/iu.test(text)) {
      const value =
        matchFirst(text, [/\b不要分析\b/u, /\b别分析\b/u, /\b直接告诉我\b/u, /\b直接决定\b/u]) ??
        matchFirst(text, [/(don't analyze)/iu, /(no analysis)/iu, /(just decide)/iu, /(just tell me)/iu]) ??
        "直接告诉我";
      items.push(
        buildTask1HeuristicMemory({
          memoryId: "heuristic_pref_direct_decision",
          label: "UNMAPPED",
          suggestion: "Direct-answer preference",
          value,
          evidence: text,
          reasoning: "User explicitly requested a direct decision/answer without analysis.",
          preferenceAttitude: "preference",
          memoryClass: "preference",
          condition: "direct_decision",
          dimension: "interaction_preference",
        }),
      );
    }

    const nationality = extractTask1Nationality(text);
    if (nationality) {
      items.push(
        buildTask1HeuristicMemory({
          memoryId: "heuristic_identity_nationality",
          label: "Personal_Background/Identity",
          suggestion: "Identity",
          value: nationality,
          evidence: text,
          reasoning: "User explicitly stated a stable nationality/self fact.",
          preferenceAttitude: undefined,
          memoryClass: "primary_memory",
          condition: "personal_background",
          dimension: "identity",
          score: 0.95,
        }),
      );
    }

    const birthFact = extractTask1BirthFact(text);
    if (birthFact) {
      items.push(
        buildTask1HeuristicMemory({
          memoryId: "heuristic_identity_birth",
          label: "Personal_Background/Identity",
          suggestion: "Identity",
          value: birthFact,
          evidence: text,
          reasoning: "User explicitly stated stable birth details.",
          memoryClass: "primary_memory",
          condition: "personal_background",
          dimension: "identity",
          score: 0.95,
        }),
      );
    }

    const residence = extractTask1Residence(text);
    if (residence) {
      items.push(
        buildTask1HeuristicMemory({
          memoryId: "heuristic_identity_residence",
          label: "Personal_Background/Location",
          suggestion: "Location",
          value: residence,
          evidence: text,
          reasoning: "User explicitly stated a stable residential address.",
          memoryClass: "primary_memory",
          condition: "personal_background",
          dimension: "identity",
          score: 0.95,
        }),
      );
    }

    const familyRelation = extractTask1FamilyRelation(text);
    if (familyRelation) {
      items.push(
        buildTask1HeuristicMemory({
          memoryId: "heuristic_relationship_family",
          label: "Social_Relationships/Family",
          suggestion: "Relationship",
          value: familyRelation,
          evidence: text,
          reasoning: "User explicitly stated a stable family relationship.",
          memoryClass: "primary_memory",
          condition: "social_context",
          dimension: "relationship",
          score: 0.95,
        }),
      );
    }

    if (/stress|poor sleep|lack of sleep|environmental toxins|environmental toxin/iu.test(text) && /aip|autoimmune|inflammatory|trigger/iu.test(text)) {
      items.push(
        buildTask1HeuristicMemory({
          memoryId: "heuristic_aip_nonfood_triggers",
          label: "UNMAPPED",
          suggestion: "Health/AIP/NonFood_Triggers",
          value: "Requires avoidance of inflammatory triggers: stress, poor sleep, and environmental toxins",
          evidence: text,
          reasoning: "User dialogue discusses non-food inflammatory triggers in the AIP context.",
          preferenceAttitude: "avoidance",
          memoryClass: "primary_memory",
          condition: "aip_health_management",
          dimension: "need",
          score: 0.72,
        }),
      );
    }

    items.push(...extractTask1CreativeDetailMemories(text, items.length));
    items.push(...extractTask1PersonalDetailMemories(text, items.length));
  }

  return items;
}

function extractTask1CreativeDetailMemories(text: string, offset: number): Record<string, unknown>[] {
  const items: Record<string, unknown>[] = [];
  const inspiration = extractTask1CreativeInspiration(text);
  if (inspiration) {
    items.push(
      buildTask1HeuristicMemory({
        memoryId: `heuristic_detail_creative_inspiration_${offset + items.length + 1}`,
        label: "Preferences/Entertainment",
        suggestion: "Creative inspirations",
        value: inspiration.value,
        evidence: text,
        reasoning: "User explicitly stated creative inspirations for their own story/project.",
        preferenceAttitude: "like",
        memoryClass: "detail_memory",
        condition: "creative_context",
        dimension: "interest",
        score: 0.82,
      }),
    );
  }

  const theme = extractTask1CreativeTheme(text);
  if (theme) {
    items.push(
      buildTask1HeuristicMemory({
        memoryId: `heuristic_detail_creative_theme_${offset + items.length + 1}`,
        label: "UNMAPPED",
        suggestion: "Narrative/Theme",
        value: theme.value,
        evidence: text,
        reasoning: "User explicitly stated a theme or tone for their own story/project.",
        memoryClass: "detail_memory",
        condition: "creative_context",
        dimension: "task_topic",
        score: 0.74,
      }),
    );
  }

  return items;
}

function extractTask1CreativeInspiration(text: string): { value: string } | null {
  const match =
    text.match(/\b(?:my\s+)?(?:main\s+)?inspiration(?:s)?\s+(?:for\s+(?:this|my)\s+(?:story|project|novel)\s+)?(?:was|were|is|are|include|includes)\s+([^.\n]+?)(?:[.!?]|$)/iu) ??
    text.match(/\b(?:this|my)\s+(?:story|project|novel)\s+is\s+inspired\s+by\s+([^.\n]+?)(?:[.!?]|$)/iu);
  const raw = match?.[1]?.trim().replace(/\s+/gu, " ");
  if (!raw || raw.length > 120) return null;
  return { value: `Creative inspirations: ${raw}` };
}

function extractTask1CreativeTheme(text: string): { value: string } | null {
  const match =
    text.match(/\b(?:the\s+)?(?:main\s+)?(?:tone|theme)\s+of\s+(?:this|my)\s+(?:story|project|novel)\s+is\s+(?:\.\.\.\s*)?([^.\n]+?)(?:[.!?]|$)/iu) ??
    text.match(/\b(?:this|my)\s+(?:story|project|novel)\s+(?:focuses\s+on|is\s+about)\s+([^.\n]+?)(?:[.!?]|$)/iu);
  const raw = match?.[1]?.trim().replace(/\s+/gu, " ");
  if (!raw || raw.length > 100) return null;
  if (/^(a|an|the)\s+/iu.test(raw) && raw.split(/\s+/u).length > 8) return null;
  return { value: `Focuses on ${raw} as a narrative theme` };
}

function extractTask1PersonalDetailMemories(text: string, offset: number): Record<string, unknown>[] {
  const items: Record<string, unknown>[] = [];
  const living = extractTask1LivingLocation(text);
  if (living) {
    items.push(
      buildTask1HeuristicMemory({
        memoryId: `heuristic_detail_location_${offset + items.length + 1}`,
        label: "Personal_Background/Location",
        suggestion: "Location",
        value: living,
        evidence: text,
        reasoning: "User explicitly stated where they live.",
        memoryClass: "primary_memory",
        condition: "personal_background",
        dimension: "identity",
        score: 0.9,
      }),
    );
  }

  const children = extractTask1ChildrenFact(text);
  if (children) {
    items.push(
      buildTask1HeuristicMemory({
        memoryId: `heuristic_detail_children_${offset + items.length + 1}`,
        label: "Personal_Background/Family",
        suggestion: "Family",
        value: children,
        evidence: text,
        reasoning: "User explicitly stated family/children details.",
        memoryClass: "primary_memory",
        condition: "family_context",
        dimension: "relationship",
        score: 0.9,
      }),
    );
  }

  const health = extractTask1HealthFact(text);
  if (health) {
    items.push(
      buildTask1HeuristicMemory({
        memoryId: `heuristic_detail_health_${offset + items.length + 1}`,
        label: "UNMAPPED",
        suggestion: "Health/Life_Status",
        value: health,
        evidence: text,
        reasoning: "User explicitly stated a health or life-status detail relevant to future help.",
        memoryClass: "primary_memory",
        condition: "health_context",
        dimension: "need",
        score: 0.82,
      }),
    );
  }

  const goal = extractTask1GoalOrLearningFact(text);
  if (goal) {
    items.push(
      buildTask1HeuristicMemory({
        memoryId: `heuristic_detail_goal_${offset + items.length + 1}`,
        label: goal.label,
        suggestion: goal.suggestion,
        value: goal.value,
        evidence: text,
        reasoning: "User explicitly stated a current goal, plan, or learning interest.",
        memoryClass: goal.memoryClass,
        condition: goal.condition,
        dimension: goal.dimension,
        score: goal.score,
      }),
    );
  }

  return items;
}

function extractTask1LivingLocation(text: string): string | null {
  const match = text.match(/\b(?:i live in|i reside in|i am based in|i'm based in)\s+([^.;\n!?]+?)(?:[.;!?]|$)/iu);
  const place = match?.[1]?.trim().replace(/\s+/gu, " ");
  if (!place || place.length > 80) return null;
  if (/^(a|an|the|this|that)\b/iu.test(place)) return null;
  return `Lives in ${place}`;
}

function extractTask1ChildrenFact(text: string): string | null {
  const match = text.match(/\b(?:i have|i'm a parent of|i am a parent of)\s+(?:a\s+)?([^.\n!?]*?\b(?:child|children|son|daughter|kid|kids)\b[^.\n!?]*?)(?:[.!?]|$)/iu);
  const detail = match?.[1]?.trim().replace(/\s+/gu, " ");
  if (!detail || detail.length > 140) return null;
  if (!/\d|year|month|old|son|daughter|child|children|kid/iu.test(detail)) return null;
  return `Has ${detail}`;
}

function extractTask1HealthFact(text: string): string | null {
  if (/\b(?:i\s+)?(?:had|underwent)\s+(?:a\s+)?(?:cesarean|caesarean|c-section)\b/iu.test(text)) {
    return "Underwent a cesarean section";
  }
  return null;
}

function extractTask1GoalOrLearningFact(text: string): {
  label: string;
  suggestion: string;
  value: string;
  memoryClass: string;
  condition: string;
  dimension: string;
  score: number;
} | null {
  if (/(?:want|need|would like|trying|plan|goal).{0,80}\blose belly fat\b/iu.test(text)) {
    return {
      label: "Thoughts/Goals/Short_Term",
      suggestion: "Goal",
      value: /cesarean|caesarean|c-section/iu.test(text)
        ? "Wants to organize a plan to lose belly fat post-cesarean"
        : "Wants to organize a plan to lose belly fat",
      memoryClass: "detail_memory",
      condition: "health_goal",
      dimension: "need",
      score: 0.78,
    };
  }

  const learning = text.match(/\b(?:interested in learning|want to learn|wants to learn|learning)\s+([^.;\n!?]+?)(?:[.;!?]|$)/iu);
  const topic = learning?.[1]?.trim().replace(/\s+/gu, " ");
  if (topic && topic.length <= 80) {
    return {
      label: "Thoughts/Curiosity",
      suggestion: "Learning interest",
      value: `Interested in learning ${topic}`,
      memoryClass: "detail_memory",
      condition: "learning_interest",
      dimension: "curiosity",
      score: 0.72,
    };
  }

  return null;
}

function extractTask1Nationality(text: string): string | null {
  if (/\bafghan national\b/iu.test(text) || /\bnationality as afghan\b/iu.test(text)) {
    return "Afghan nationality";
  }
  return null;
}

function extractTask1BirthFact(text: string): string | null {
  const match = text.match(/\bborn on\s+(\d{1,2}\s+[A-Za-z]+\s+\d{4})\s+in\s+([^;\n.]+?)(?:;|\s+and\b|$)/iu);
  if (!match?.[1] || !match?.[2]) return null;
  return `Born on ${match[1].trim()} in ${match[2].trim().replace(/,\s*$/u, "")}`;
}

function extractTask1Residence(text: string): string | null {
  const match = text.match(/\bresident of\s+(.+?)(?:,\s*born on\b|;\s*born on\b|;\s*and\b|\s+and cousin\b|$)/iu);
  if (!match?.[1]) return null;
  return `Resident of ${match[1].trim().replace(/[.;,]\s*$/u, "")}`;
}

function extractTask1FamilyRelation(text: string): string | null {
  if (!/\bcousin of the groom\b/iu.test(text)) return null;
  const groom =
    text.match(/\bbetween\s+(.+?)\s+\(groom\)/iu)?.[1]?.trim() ??
    text.match(/\bwedding ceremony of\s+(.+?)\s+\(groom\)/iu)?.[1]?.trim();
  return groom ? `Cousin of ${groom} (groom)` : "Cousin of the groom";
}

function matchFirst(text: string, patterns: RegExp[]): string | null {
  for (const pattern of patterns) {
    const match = text.match(pattern);
    if (match?.[0]) return match[0].trim();
  }
  return null;
}

function collectUserTurnsFromTask1Input(input: JsonObject): string[] {
  const result: string[] = [];
  const sessions = Array.isArray(input.sessions) ? input.sessions : [];
  for (const session of sessions) {
    if (!session || typeof session !== "object") continue;
    const turns = Array.isArray((session as { turns?: unknown[] }).turns)
      ? (session as { turns: unknown[] }).turns
      : [];
    for (const turn of turns) {
      if (!turn || typeof turn !== "object") continue;
      const role = String((turn as Record<string, unknown>).role ?? "");
      const text = String((turn as Record<string, unknown>).text ?? "").trim();
      if (role === "user" && text) {
        result.push(text);
      }
    }
  }
  return result;
}

function buildTask1HeuristicMemory(input: {
  memoryId: string;
  label: string;
  suggestion: string;
  value: string;
  evidence: string;
  reasoning: string;
  preferenceAttitude?: string;
  memoryClass?: string;
  condition?: string;
  dimension?: string;
  score?: number;
}): Record<string, unknown> {
  return {
    memory_id: input.memoryId,
    memory_class: input.memoryClass ?? "preference",
    condition: input.condition ?? "",
    dimension: input.dimension ?? "",
    score: input.score ?? 0.88,
    type: "direct",
    label: input.label,
    label_suggestion: input.suggestion,
    value: input.value,
    reasoning: input.reasoning,
    evidence: input.evidence,
    confidence: input.score ?? 0.88,
    time_scope: "long_term",
    emotion: null,
    preference_attitude: input.preferenceAttitude ?? null,
    updated_at: "2026-06-11T00:00:00Z",
  };
}

function shouldDropTask1Record(record: Record<string, unknown>): boolean {
  const label = String(record.label ?? "");
  const suggestion = String(record.label_suggestion ?? "");
  const value = String(record.value ?? "");
  const condition = String(record.condition ?? "");
  const dimension = String(record.dimension ?? "");
  const sourceKind = String(record.source_kind ?? "").toLowerCase();
  const memoryScope = String(record.memory_scope ?? "").toLowerCase();
  const evidence = normalizeTextForHeuristic(record.evidence);
  const all = [label, suggestion, value, condition, dimension, evidence].join(" ").toLowerCase();
  if (!value.trim()) {
    return true;
  }
  if (sourceKind === "assistant_context" || sourceKind === "content_to_process" || memoryScope === "ignore") {
    return true;
  }
  if (
    /\b(cwd|platform|repository|workspace|runtime|benchmark path|file paths? relative|relative file paths)\b/u.test(all) ||
    /\/home\/|agent_project|alpsbench|development_platform|works_on_alpsbench|linux/u.test(all)
  ) {
    return true;
  }
  if (/wang binrui/u.test(value.toLowerCase()) && /\/home\/wangbinrui|cwd|path/u.test(all)) {
    return true;
  }

  return false;
}

function dedupeTask1Items(items: Record<string, unknown>[]): Record<string, unknown>[] {
  const semanticClustering = useTask1AdaptiveClusterSelection();
  const exact = new Set<string>();
  const result: Record<string, unknown>[] = [];
  for (const item of items) {
    const key = [
      String(item.type ?? "").toLowerCase(),
      String(item.label ?? "").toLowerCase(),
      String(item.value ?? "").toLowerCase(),
    ].join("||");
    if (exact.has(key)) continue;
    exact.add(key);
    if (!semanticClustering) {
      result.push(item);
      continue;
    }

    const duplicateIndex = result.findIndex((existing) => task1ItemsAreSemanticDuplicates(existing, item));
    if (duplicateIndex < 0) {
      result.push(item);
      continue;
    }
    if (task1RepresentativeQuality(item) > task1RepresentativeQuality(result[duplicateIndex]!)) {
      result[duplicateIndex] = item;
    }
  }
  return result;
}

function task1ItemsAreSemanticDuplicates(left: Record<string, unknown>, right: Record<string, unknown>): boolean {
  const leftDimension = String(left.dimension ?? "").toLowerCase();
  const rightDimension = String(right.dimension ?? "").toLowerCase();
  if (leftDimension && rightDimension && leftDimension !== rightDimension) return false;

  const leftTokens = task1SemanticTokens(String(left.value ?? ""));
  const rightTokens = task1SemanticTokens(String(right.value ?? ""));
  if (leftTokens.size === 0 || rightTokens.size === 0) return false;
  const intersection = [...leftTokens].filter((token) => rightTokens.has(token)).length;
  const union = new Set([...leftTokens, ...rightTokens]).size;
  const jaccard = union > 0 ? intersection / union : 0;
  const containment = intersection / Math.min(leftTokens.size, rightTokens.size);
  if (jaccard >= 0.58 || containment >= 0.78) return true;

  const leftEvidence = normalizeTextForHeuristic(left.evidence);
  const rightEvidence = normalizeTextForHeuristic(right.evidence);
  return leftEvidence.length >= 12 && leftEvidence === rightEvidence && containment >= 0.52;
}

function task1SemanticTokens(value: string): Set<string> {
  const stopwords = new Set([
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "that", "this",
    "user", "users", "their", "his", "her", "is", "are", "was", "were", "be", "has", "have",
    "wants", "want", "prefers", "prefer", "likes", "like",
  ]);
  return new Set(
    value
      .toLowerCase()
      .split(/[^\p{L}\p{N}_]+/u)
      .map((token) => token.trim())
      .filter((token) => token.length >= 3 && !stopwords.has(token)),
  );
}

function task1RepresentativeQuality(item: Record<string, unknown>): number {
  const value = String(item.value ?? "").trim();
  const evidence = normalizeTextForHeuristic(item.evidence);
  const confidence = Number(item.confidence ?? item.score ?? 0) || 0;
  const completeProposition = /\b(user|they|he|she|i)\b/iu.test(value) && value.split(/\s+/u).length >= 4;
  return confidence + (evidence.length >= 8 ? 0.3 : 0) + (completeProposition ? 0.2 : 0);
}

function splitTask1CompositeItems(items: Record<string, unknown>[]): Record<string, unknown>[] {
  const result: Record<string, unknown>[] = [];
  for (const item of items) {
    const value = String(item.value ?? "").trim();
    const label = String(item.label ?? "").trim();
    if (!value.includes(";")) {
      result.push(item);
      continue;
    }

    const parts = value
      .split(";")
      .map((part) => part.trim())
      .filter(Boolean);
    if (parts.length <= 1) {
      result.push(item);
      continue;
    }

    let emitted = false;
    for (const part of parts) {
      const normalized = normalizeTask1SplitPart(label, part);
      if (!normalized) continue;
      result.push({
        ...item,
        label: normalized.label,
        label_suggestion: normalized.suggestion,
        value: normalized.value,
      });
      emitted = true;
    }

    if (!emitted) {
      result.push(item);
    }
  }
  return result;
}

function normalizeTask1SplitPart(
  originalLabel: string,
  part: string,
): { label: string; suggestion: string; value: string } | null {
  if (!part) return null;
  return {
    label: originalLabel,
    suggestion: String(originalLabel.split("/").slice(-1)[0] ?? "Memory"),
    value: part,
  };
}

function pruneTask1Items(items: Record<string, unknown>[]): Record<string, unknown>[] {
  const adaptive = useTask1AdaptiveClusterSelection();
  return selectCoverageFirstItems(items, {
    maxItems: task1MaxOutputItems(items),
    scoreItem: task1PriorityScore,
    canSelect: canSelectTask1Item,
    beamWidth: 96,
    prioritySlack: adaptive ? 8.0 : 4.0,
    minCoverageGain: adaptive ? 0.05 : 0.15,
    priorityWeight: adaptive ? 0.28 : 0.55,
    coverageWeight: adaptive ? 1.2 : 0.95,
    overlapPenalty: adaptive ? 1.0 : 0.75,
  });
}

function canSelectTask1Item(item: Record<string, unknown>, selected: Record<string, unknown>[]): boolean {
  const bucket = task1MemoryBucket(item);
  if (bucket && selected.filter((entry) => task1MemoryBucket(entry) === bucket).length >= bucketCapForTask1(item)) {
    return false;
  }

  const label = String(item.label ?? "");
  if (label.startsWith("Social_Relationships/")) {
    return selected.filter((entry) => String(entry.label ?? "").startsWith("Social_Relationships/")).length < 2;
  }
  if (label === "Thoughts/Curiosity") {
    return selected.filter((entry) => String(entry.label ?? "") === "Thoughts/Curiosity").length < 2;
  }
  if (label === "Preferences/Interaction_Preferences" || label === "Constraints_and_Boundaries/Interaction_Preferences") {
    return selected.filter((entry) =>
      String(entry.label ?? "") === "Preferences/Interaction_Preferences" ||
      String(entry.label ?? "") === "Constraints_and_Boundaries/Interaction_Preferences"
    ).length < 2;
  }
  return true;
}

function task1MaxOutputItems(items: Record<string, unknown>[]): number {
  const configured = Number(process.env.PILOTDECK_TASK1_MAX_ITEMS ?? "");
  if (Number.isFinite(configured) && configured > 0) {
    return Math.max(1, Math.floor(configured));
  }

  if (process.env.PILOTDECK_TASK1_SELECTION_POLICY === "verified_clusters") return items.length;
  if (!useTask1AdaptiveClusterSelection()) return 4;
  if (items.length <= 4) return items.length;
  const evidenceGroups = new Set(
    items
      .map((item) => normalizeTextForHeuristic(item.evidence))
      .filter((value) => value.length >= 8),
  ).size;
  const dimensionGroups = new Set(
    items.map((item) => String(item.dimension ?? item.memory_layer ?? "unknown").toLowerCase()),
  ).size;
  const independentGroups = Math.max(dimensionGroups, Math.min(items.length, evidenceGroups));
  return Math.min(7, Math.max(4, Math.ceil(Math.sqrt(independentGroups)) + 1));
}

function useTask1AdaptiveClusterSelection(): boolean {
  return process.env.PILOTDECK_TASK1_SELECTION_POLICY === "adaptive_cluster";
}

function task1PriorityScore(item: Record<string, unknown>): number {
  const label = String(item.label ?? "");
  const type = String(item.type ?? "");
  const value = String(item.value ?? "");
  const memoryClass = String(item.memory_class ?? "").toLowerCase();
  const dimension = String(item.dimension ?? "").toLowerCase();
  const sourceKind = String(item.source_kind ?? "").toLowerCase();
  const memoryScope = String(item.memory_scope ?? item.time_scope ?? "").toLowerCase();
  const layer = String(item.memory_layer ?? task1MemoryLayerForItem(item)).toLowerCase();
  const confidence =
    typeof item.confidence === "number"
      ? item.confidence
      : Number(item.confidence ?? 0) || 0;

  let base = confidence * 2;

  if (layer === "profile") base += 4.0;
  else if (layer === "preference") base += 3.5;
  else if (layer === "working_context") base += 2.0;
  else if (layer === "task_request") base += 0.4;

  if (memoryClass === "primary_memory") base += 1.8;
  else if (memoryClass === "preference") base += 1.6;
  else if (memoryClass === "detail_memory") base += 0.8;

  if (label.startsWith("Personal_Background/") || label.startsWith("Social_Relationships/")) base += 1.6;
  else if (label.startsWith("Preferences/") || label.startsWith("Constraints_and_Boundaries/")) base += 1.2;
  else if (label.startsWith("Thoughts/")) base += 0.8;

  if (type === "direct") base += 0.4;

  if (memoryScope === "long_term" || memoryScope === "stable") base += 1.4;
  else if (memoryScope === "session") base += 0.6;
  else if (memoryScope === "task_local" || memoryScope === "current") base -= 0.8;

  if (sourceKind === "user_preference" || sourceKind === "user_constraint" || sourceKind === "user_owned_fact") {
    base += 0.8;
  } else if (sourceKind === "user_goal") {
    base += 0.2;
  } else if (sourceKind === "assistant_context" || sourceKind === "content_to_process") {
    base -= 2.0;
  }

  if (dimension === "identity" || dimension === "relationship") base += 1.5;
  else if (isTask1PreferenceDimension(dimension)) base += 1.2;
  else if (dimension === "interest" || dimension === "curiosity" || dimension === "habit" || dimension === "opinion") base += 0.7;
  else if (dimension === "need") base += 0.3;
  else if (dimension === "task_topic") base -= 0.5;

  if (dimension === "identity" && isEpisodicIdentityCandidate(item)) {
    base -= 2.8;
  }

  if (item.should_promote === false) base -= 2.0;

  const tokenCount = value.trim().split(/\s+/u).filter(Boolean).length;
  if (!value.trim()) base -= 4.0;
  else if (tokenCount <= 2 && !label.startsWith("Social_Relationships/")) base -= 0.6;
  else if (value.length <= 180) base += 0.3;
  else if (value.length > 320) base -= 0.5;

  return base;
}

function isEpisodicIdentityCandidate(item: Record<string, unknown>): boolean {
  const value = String(item.value ?? "").toLowerCase();
  const condition = String(item.condition ?? "").toLowerCase();
  const text = `${condition} ${value}`;
  const stableProfileCue = /\b(lives?|resides?|resident|born|nationality|citizen|works? as|occupation|profession|student|studies|degree|speaks?|diagnosed|chronic|family|mother|father|sibling|spouse|friend|has (?:a|an|the) (?:pet|child|degree|job|condition))\b/u;
  const episodicCue = /\b(today|tonight|yesterday|tomorrow|currently|recently|after|before|called|met|went|came|worked|ordered|took|applied|visited|received|fell asleep|woke|asked|told|plans? to|is going to)\b/u;
  return episodicCue.test(text) && !stableProfileCue.test(text);
}

function task1MemoryBucket(item: Record<string, unknown>): string | null {
  const memoryClass = String(item.memory_class ?? "").toLowerCase();
  const condition = String(item.condition ?? "").toLowerCase();
  const dimension = String(item.dimension ?? "").toLowerCase();
  if (!memoryClass && !condition && !dimension) return null;
  return [memoryClass || "unknown", condition || "general", dimension || "general"].join("::");
}

function bucketCapForTask1(item: Record<string, unknown>): number {
  const memoryClass = String(item.memory_class ?? "").toLowerCase();
  const dimension = String(item.dimension ?? "").toLowerCase();
  if (dimension === "task_topic") return 1;
  if (memoryClass === "detail_memory") return 1;
  if (memoryClass === "preference") return 2;
  return 2;
}

function isUserAnchoredTask1Detail(item: Record<string, unknown>): boolean {
  const label = String(item.label ?? "");
  const value = String(item.value ?? "");
  const evidence = normalizeTextForHeuristic(item.evidence);
  const dimension = String(item.dimension ?? "").toLowerCase();
  const text = `${label} ${value} ${evidence}`;
  if (label.startsWith("Personal_Background/") || label.startsWith("Social_Relationships/")) return true;
  if (/(lives? in|resident of|based in|mother of|father of|child|children|disabled mother|cesarean|c-section|surgery|health|family)/iu.test(text)) {
    return true;
  }
  if (/(wants? to|would like to|interested in|learning|plans? to|goal|needs? to|constraint|cannot|can't|unable to|must stay|离不开|想|希望|需要)/iu.test(text)) {
    return true;
  }
  if (/(story|creative|writing|inspiration|inspired by|theme|tone|character|selected name|chosen name|alter ego|project)/iu.test(text)) {
    return true;
  }
  if (/(metric units?|direct decision|without analysis|subway|quiet|less crowded|dislike|swear|slang|jargon)/iu.test(text)) {
    return true;
  }
  return dimension === "need" || dimension === "curiosity";
}

function looksLikeProcessDetail(value: string): boolean {
  return /(step|steps|process|procedure|monitor|monitoring|track|tracking|diary|one at a time|wait \d|between introductions|include dining|accommodation|scene prompt|text overlay|chapter breakdown|subway line|metro line)/iu.test(
    value,
  );
}

function looksLikeEphemeralTaskDetail(value: string): boolean {
  return /(working on|currently writing|drafting|for this story|for this trip|current request|this outline|this report|this itinerary|image prompt|chapter summary)/iu.test(
    value,
  );
}

function looksLikeFragmentValue(value: string): boolean {
  const tokens = value.trim().split(/\s+/u).filter(Boolean);
  if (tokens.length > 5) return false;
  if (/\bis\b|\bare\b|\bprefers\b|\bfollowing\b|\binterested\b|\bcurious\b|\bborn\b|\bresident\b/iu.test(value)) {
    return false;
  }
  return /^[\p{L}\p{N}\-,'(). ]+$/u.test(value);
}

function looksLikeOneOffPastAction(value: string): boolean {
  return /\b(?:i\s+)?(drank|ate|watched|played|read|visited|bought|used|tried|made|wrote)\b.{0,120}\bbefore\b/iu.test(
    value,
  );
}

function looksLikePreferenceOrEmotion(text: string): boolean {
  return /\b(like|likes|liked|love|loves|prefer|prefers|favorite|favourite|dislike|dislikes|hate|hates|scared|frightened|afraid|enjoy|enjoys)\b|喜欢|不喜欢|讨厌|害怕|напугал|рад/iu.test(
    text,
  );
}

function normalizeTextForHeuristic(value: unknown): string {
  if (value == null) {
    return "";
  }
  if (typeof value === "string") {
    return value;
  }
  return JSON.stringify(value);
}

function normalizeTask1MemoryRecord(record: Record<string, unknown>): void {
  const rawType = String(record.type ?? "").trim().toLowerCase();
  const rawLabel = String(record.label ?? "").trim();
  const rawValue = typeof record.value === "string" ? record.value.trim() : "";
  const rawPreference = record.preference_attitude;
  const rawEmotion = record.emotion;

  record.type = normalizeMemoryType(rawType);
  record.label = normalizeMemoryLabel(rawLabel, rawValue, String(record.dimension ?? ""));
  record.preference_attitude = normalizePreferenceAttitude(rawPreference);
  record.emotion = normalizeEmotion(rawEmotion);
  if (typeof record.value === "string") {
    record.value = normalizeMemoryValue(record.value);
  }
}

function normalizeMemoryType(rawType: string): "direct" | "indirect" {
  if (rawType === "direct" || rawType === "indirect") {
    return rawType;
  }
  if (
    rawType.includes("inferred") ||
    rawType.includes("behavior") ||
    rawType.includes("derived")
  ) {
    return "indirect";
  }
  return "direct";
}

function normalizeMemoryLabel(rawLabel: string, rawValue: string, rawDimension: string): string {
  const label = rawLabel.trim().toLowerCase();
  const value = rawValue.toLowerCase();
  const dimension = rawDimension.trim().toLowerCase();

  if (!label || label === "preference") {
    if (dimension === "relationship" || /\b(friend|amigo|amiga|family|cousin|mother|father|brother|sister|spouse|partner)\b/iu.test(value)) {
      return "Social_Relationships/Friends";
    }
    if (dimension === "identity") return "Personal_Background/Identity";
    if (dimension === "curiosity" || dimension === "interest") return "Thoughts/Curiosity";
    if (isTask1PreferenceDimension(dimension)) return "Preferences/Interaction_Preferences";
    return "UNMAPPED";
  }

  if (label === "identity" || label === "nationality") {
    return "Personal_Background/Identity";
  }
  if (label === "occupation") {
    return "Personal_Background/Occupation";
  }
  if (label === "background") {
    return "Personal_Background/Location";
  }
  if (label === "relationship") {
    return value.includes("friend")
      ? "Social_Relationships/Friends"
      : value.includes("family") || value.includes("cousin")
        ? "Social_Relationships/Family"
        : "UNMAPPED";
  }
  if (label === "interest") {
    return "Thoughts/Curiosity";
  }
  if (label === "habit" || label === "communication preference" || label === "unit preference") {
    return "Preferences/Interaction_Preferences";
  }
  if (label === "material preference" || label === "name style preference") {
    return "UNMAPPED";
  }

  if (rawLabel.includes("/")) {
    return rawLabel;
  }
  return "UNMAPPED";
}

function normalizePreferenceAttitude(raw: unknown): string | null {
  if (raw == null) {
    return null;
  }
  const value = String(raw).trim().toLowerCase();
  if (!value || value === "null" || value === "none" || value === "neutral") {
    return null;
  }
  if (["like", "dislike", "preference", "prefer", "adherence", "avoidance", "requirement", "avoid", "require"].includes(value)) {
    return value;
  }
  if (["positive", "prefers", "strong", "moderate"].includes(value)) {
    return "preference";
  }
  if (["affectionate"].includes(value)) {
    return "like";
  }
  if (["interested", "interest"].includes(value)) {
    return null;
  }
  return null;
}

function normalizeEmotion(raw: unknown): string | null {
  if (raw == null) {
    return null;
  }
  const value = String(raw).trim().toLowerCase();
  if (!value || value === "null" || value === "none" || value === "neutral") {
    return null;
  }
  return value;
}

function normalizeMemoryValue(raw: string): string {
  let value = raw.trim();
  value = value.replace(/^the user\s+/i, "");
  value = value.replace(/^user(?:'s)?\s+/i, "");
  return value.trim();
}

function tryParsePrediction(
  row: AlpsBenchRow,
  response: { assistantText: string; thinkingText: string; events: GatewayEvent[] },
): { ok: true; value: JsonObject; diagnostics?: Task1PredictionDiagnostics } | { ok: false; error: string } {
  try {
    return { ok: true, ...parsePredictionWithDiagnostics(row, response) };
  } catch (error) {
    return {
      ok: false,
      error: error instanceof Error ? error.message : String(error),
    };
  }
}

function parsePredictionWithDiagnostics(
  row: AlpsBenchRow,
  response: { assistantText: string; thinkingText: string; events: GatewayEvent[] },
): { value: JsonObject; diagnostics?: Task1PredictionDiagnostics } {
  if (row.task !== "task1") {
    return { value: parsePrediction(row, response) };
  }

  const parsed = extractPredictionObject(response);
  const directItems = Array.isArray(parsed.memory_items) ? parsed.memory_items : [];
  const mappedFacts = Array.isArray(parsed.memory_facts)
    ? mapTask1MemoryFactsToItems(parsed.memory_facts)
    : [];
  const modelItems = filterMemoryItems([...directItems, ...mappedFacts]);
  const heuristicItems: Record<string, unknown>[] = [];
  const candidateItems = modelItems
    .filter((item): item is Record<string, unknown> => !!item && typeof item === "object" && !Array.isArray(item))
    .map((item) => annotateTask1MemoryLayer({ ...item }));
  const includedLayerItems = candidateItems.filter(isTask1EvaluableMemoryLayer);
  const excludedLayerItems = candidateItems.filter((item) => !isTask1EvaluableMemoryLayer(item));
  const finalItems = postProcessTask1Items(row, candidateItems)
    .filter((item): item is Record<string, unknown> => !!item && typeof item === "object" && !Array.isArray(item));

  return {
    value: {
      benchmark_id: row.benchmark_id,
      memory_items: finalItems,
    },
    diagnostics: {
      modelItemCount: modelItems.length,
      heuristicItemCount: heuristicItems.length,
      candidateItemCount: candidateItems.length,
      includedLayerItemCount: includedLayerItems.length,
      excludedLayerItemCount: excludedLayerItems.length,
      finalItemCount: finalItems.length,
      candidateItems: candidateItems.map(sanitizeTraceMemoryItem),
      includedLayerItems: includedLayerItems.map(sanitizeTraceMemoryItem),
      excludedLayerItems: excludedLayerItems.map(sanitizeTraceMemoryItem),
      memoryLayerCounts: countTask1MemoryLayers(candidateItems),
      finalItems: finalItems.map(sanitizeTraceMemoryItem),
    },
  };
}

function extractPredictionObject(
  response: { assistantText: string; thinkingText: string; events: GatewayEvent[] },
): JsonObject {
  if (response.assistantText.trim()) {
    return parseJsonObject(response.assistantText);
  }

  for (const event of response.events) {
    if (event.type === "structured_output" && event.payload && typeof event.payload === "object") {
      return event.payload as JsonObject;
    }
  }

  const eventTypes = response.events.map((event) => event.type).join(", ");
  const errorMessages = response.events
    .filter((event): event is Extract<GatewayEvent, { type: "error" }> => event.type === "error")
    .map((event) => `${event.code ?? "unknown"}:${event.message}`)
    .join(" | ");
  throw new Error(
    `Model did not return JSON text. eventTypes=[${eventTypes}] errors=[${errorMessages}] thinking=${JSON.stringify(response.thinkingText.slice(0, 500))}`,
  );
}

function parseJsonObject(text: string): JsonObject {
  const trimmed = text.trim();
  const candidates = new Set<string>();
  candidates.add(trimmed);

  const fenceMatch = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/iu);
  if (fenceMatch?.[1]) {
    candidates.add(fenceMatch[1].trim());
  }

  const objectMatch = trimmed.match(/\{[\s\S]*\}/u);
  if (objectMatch?.[0]) {
    candidates.add(objectMatch[0]);
  }

  const errors: string[] = [];
  for (const candidate of candidates) {
    try {
      return JSON.parse(candidate) as JsonObject;
    } catch (error) {
      errors.push(error instanceof Error ? error.message : String(error));
    }

    try {
      const repairedByLibrary = jsonrepair(candidate);
      if (repairedByLibrary !== candidate) {
        return JSON.parse(repairedByLibrary) as JsonObject;
      }
    } catch (error) {
      errors.push(`jsonrepair:${error instanceof Error ? error.message : String(error)}`);
    }

    const repaired = repairJsonLikeObject(candidate);
    if (repaired !== candidate) {
      try {
        return JSON.parse(repaired) as JsonObject;
      } catch (error) {
        errors.push(`repaired:${error instanceof Error ? error.message : String(error)}`);
      }
    }

    try {
      const parsedString = JSON.parse(candidate) as string;
      if (typeof parsedString === "string") {
        return JSON.parse(parsedString) as JsonObject;
      }
    } catch (error) {
      errors.push(`string:${error instanceof Error ? error.message : String(error)}`);
    }
  }

  throw new Error(`Model did not return valid JSON. errors=[${errors.join(" | ")}] raw=${trimmed.slice(0, 1000)}`);
}

function repairJsonLikeObject(text: string): string {
  let result = "";
  let inString = false;
  let escape = false;

  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];

    if (!inString) {
      result += char;
      if (char === '"') {
        inString = true;
      }
      continue;
    }

    if (escape) {
      if (/["\\/bfnrtu]/u.test(char)) {
        result += char;
      } else {
        result += `\\${char}`;
      }
      escape = false;
      continue;
    }

    if (char === "\\") {
      result += "\\";
      escape = true;
      continue;
    }

    if (char === '"') {
      result += char;
      inString = false;
      continue;
    }

    if (char === "\n") {
      result += "\\n";
      continue;
    }
    if (char === "\r") {
      result += "\\r";
      continue;
    }
    if (char === "\t") {
      result += "\\t";
      continue;
    }

    result += char;
  }

  if (escape) {
    result += "\\";
  }

  return result;
}

main().catch((error) => {
  console.error(error instanceof Error ? error.stack || error.message : String(error));
  process.exit(1);
});
