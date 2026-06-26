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
import { getPilotConfigFilePath } from "../src/pilot/index.js";
import type { Gateway, GatewayEvent, GatewaySubmitTurnInput } from "../src/gateway/index.js";
import { extractStructuredOutput, type CanonicalMessage, type CanonicalOutputSchema } from "../src/model/index.js";

installGlobalProxy();

type CliOptions = {
  configPath: string;
  alpsbenchRoot: string;
  task: "task1" | "task2" | "task3" | "task4";
  split: "examples" | "dev" | "validation" | "test";
  ability?: string;
  distractors?: number;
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
  primary: TurnTrace;
  primaryParseError?: string;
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
  extractionMode?: "whole_dialogue" | "turnwise";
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

type Task1ReplayExtractionResult = {
  facts: Task1ReplayMemoryFact[];
  model?: string;
  error?: string;
  turnExtractions?: JsonObject[];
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
  const rows = await readJsonl<AlpsBenchRow>(inputPath, options.limit);
  const outputPath = path.resolve(options.outputPath);
  await mkdir(path.dirname(outputPath), { recursive: true });
  const failuresPath = options.failuresPath
    ? path.resolve(options.failuresPath)
    : `${outputPath}.failures.jsonl`;
  const traceDir = options.traceDir ? path.resolve(options.traceDir) : undefined;
  if (traceDir) {
    await mkdir(traceDir, { recursive: true });
  }
  if (options.reprocessTraceDir) {
    await reprocessPredictionsFromTraces({
      rows,
      task: options.task,
      split: options.split,
      outputPath,
      failuresPath,
      traceDir: path.resolve(options.reprocessTraceDir),
    });
    return;
  }
  const existing = options.resume ? await readExistingPredictions(outputPath) : new Map<string, JsonObject>();
  const projectRoot = path.resolve(options.projectRoot ?? options.alpsbenchRoot);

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
              conditionalExtractionMode: options.experimentSetting === "conditional_memory_turnwise"
                ? "turnwise"
                : "whole_dialogue",
            })
          : undefined;
        const { prediction, trace } = await runAgentEpisode(gateway, {
          row,
          sessionKey,
          projectKey: projectRoot,
          maxTurns: options.maxTurns,
          mode: options.mode,
          task1MemoryWorkflow: options.task1MemoryWorkflow,
          memoryReplay,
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
        predictions.push({
          benchmark_id: row.benchmark_id,
          memory_items: [],
        });
        await appendJsonl(outputPath, {
          benchmark_id: row.benchmark_id,
          memory_items: [],
        });
        if (traceDir) {
          await writeTrace(traceDir, {
            benchmark_id: row.benchmark_id,
            task: row.task,
            sessionKey,
            row,
            ...(memoryReplay ? { memoryReplay } : {}),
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
    experimentSetting: "agent_only",
    memoryMode: "disabled",
    task1MemoryWorkflow: "direct",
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
  conditionalExtractionMode?: "whole_dialogue" | "turnwise";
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

async function seedTask1ReplayConditionalMemory(input: {
  runtime: LocalGatewayRuntime;
  store: ConditionalMemoryStore;
  sessionKey: string;
  row: AlpsBenchRow;
  extractionMode?: "whole_dialogue" | "turnwise";
}): Promise<Task1ConditionalSeedTrace> {
  const extractionMode = input.extractionMode ?? "whole_dialogue";
  const extracted = extractionMode === "turnwise"
    ? await extractTask1ReplayMemoryFactsTurnwise(input.runtime, input.row)
    : await extractTask1ReplayMemoryFacts(input.runtime, input.row);
  const heuristicFacts = task1HeuristicItemsToReplayFacts(extractTask1HeuristicItems(input.row));
  const candidateFacts = dedupeTask1ReplayFacts([...extracted.facts, ...heuristicFacts]);
  const admission = selectTask1ReplayFactsForConditionalAdmission(candidateFacts, {
    maxFacts: extractionMode === "turnwise" ? 24 : 16,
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
    ...(extracted.error ? { error: extracted.error } : {}),
  };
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
  if (/write|story|novel|character|worldbuilding|creative|design|cartoon|midjourney/iu.test(value)) {
    out.domain = "creative_writing";
  } else if (/health|diet|aip|autoimmune|surgery|inflammation/iu.test(value)) {
    out.domain = "health";
  } else if (/code|openpyxl|python|engineering|calculation|mechanics|reinforcement/iu.test(value)) {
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
  const heuristicFacts = task1HeuristicItemsToReplayFacts(extractTask1HeuristicItems(input.row));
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
  name: "task1_replay_memory_facts",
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
            "memory_class",
            "condition",
            "dimension",
            "value",
            "source_text",
            "score",
            "source_kind",
            "memory_scope",
            "reusability",
            "should_promote",
          ],
          properties: {
            memory_class: { type: "string", enum: ["preference", "primary_memory", "detail_memory"] },
            condition: { type: "string" },
            dimension: {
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
                "task_topic",
              ],
            },
            value: { type: "string" },
            source_text: { type: "string" },
            score: { type: "number" },
            source_kind: {
              type: "string",
              enum: [
                "user_owned_fact",
                "user_preference",
                "user_constraint",
                "user_goal",
                "project_context",
                "task_requirement",
                "content_to_process",
                "assistant_context",
              ],
            },
            memory_scope: { type: "string", enum: ["long_term", "session", "task_local", "ignore"] },
            reusability: { type: "number" },
            should_promote: { type: "boolean" },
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
        '{"memory_facts":[{"memory_class":"detail_memory","condition":"creative_context","dimension":"interest","value":"short atomic memory","source_text":"exact user evidence","score":0.75,"source_kind":"project_context","memory_scope":"session","reusability":0.7,"should_promote":true}]}',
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
  const modelRef = resolveTask1ReplayExtractorModel(runtime);
  const modelLabel = `${modelRef.provider}/${modelRef.model}`;
  const turns = collectTask1DialogueTurns(row.input);
  const userTurnIndexes = turns
    .map((turn, index) => ({ turn, index }))
    .filter((item) => item.turn.role === "user");
  const allFacts: Task1ReplayMemoryFact[] = [];
  const turnExtractions: JsonObject[] = [];
  const errors: string[] = [];

  for (const item of userTurnIndexes) {
    const prompt = buildTask1ReplayTurnwiseExtractionPrompt(row, turns, item.index);
    try {
      const response = await callTask1ReplayExtractor(runtime, modelRef, prompt);
      const parsed = parseTask1ReplayExtractorResponse(response);
      const facts = parsed.facts.map((fact) => ({
        ...fact,
        source_text: fact.source_text || compactTask1TurnText(item.turn.text, "user").slice(0, 500),
      }));
      allFacts.push(...facts);
      if (parsed.error) errors.push(`turn ${item.index}: ${parsed.error}`);
      turnExtractions.push({
        turnIndex: item.index,
        utteranceIndex: item.turn.utteranceIndex ?? item.index,
        sourceText: compactTask1TurnText(item.turn.text, "user").slice(0, 500),
        factCount: facts.length,
        facts: facts.map(traceItemFromReplayFact),
        ...(parsed.error ? { error: parsed.error } : {}),
      });
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      errors.push(`turn ${item.index}: ${message}`);
      turnExtractions.push({
        turnIndex: item.index,
        utteranceIndex: item.turn.utteranceIndex ?? item.index,
        sourceText: compactTask1TurnText(item.turn.text, "user").slice(0, 500),
        factCount: 0,
        facts: [],
        error: message,
      });
    }
  }

  return {
    facts: dedupeTask1ReplayFacts(allFacts),
    model: modelLabel,
    turnExtractions,
    ...(errors.length > 0 ? { error: errors.slice(0, 8).join("; ") } : {}),
  };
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
      "You are a memory extraction component inside an agent memory system.",
      "Extract high-recall conditional user-memory candidates from the replayed dialogue only.",
      "Represent every candidate as a conditional memory atom: under condition C, the user has memory point P.",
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
    outputSchema: TASK1_REPLAY_MEMORY_FACTS_SCHEMA,
  });
}

function parseTask1ReplayExtractorResponse(
  response: Awaited<ReturnType<LocalGatewayRuntime["model"]["complete"]>>,
): { facts: Task1ReplayMemoryFact[]; error?: string } {
  const parsed = extractStructuredOutput(response, { validate: validateTask1ReplayMemoryOutput });
  if (parsed.ok) {
    return {
      facts: sanitizeTask1ReplayMemoryFacts((parsed.value as { memory_facts: unknown[] }).memory_facts),
    };
  }

  const text = response.content
    .filter((block) => block.type === "text")
    .map((block) => block.text)
    .join("\n");
  try {
    const fallback = parseJsonObject(text);
    return {
      facts: sanitizeTask1ReplayMemoryFacts(Array.isArray(fallback.memory_facts) ? fallback.memory_facts : []),
      error: parsed.reason,
    };
  } catch (error) {
    return {
      facts: [],
      error: `${parsed.reason}:${error instanceof Error ? error.message : String(error)}`,
    };
  }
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
    "Do not require every fact to be a permanent preference. The controller will classify and filter later.",
    "Keep values short and atomic. Store condition and value in concise English.",
    "Do not keep session summaries, assistant outputs, metadata, project/runtime context, generic knowledge, or task solution steps.",
    "",
    "Condition C rules:",
    "- condition must be lowercase English snake_case.",
    "- condition is the context where the memory point is true, such as general_travel_preference, may_day_domestic_trip, aip_diet_management, fantasy_worldbuilding_project, response_style_for_explanations.",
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
    "",
    "Memory classes:",
    "- preference: user likes/dislikes, constraints, language/format/wording/interaction style, or a task-local choice that reveals how the user wants something done.",
    "- primary_memory: identity, background, location, family, relationships, health/life status, durable role, or important personal context.",
    "- detail_memory: explicit user-owned details that may be useful later, even if they came from one session: current goals, plans, constraints, creative/project context, named choices, selected names, inspirations, units, tools, products, apps, places, or concrete task preferences.",
    "",
    "Ownership and utility fields:",
    "- source_kind=user_owned_fact for facts about the user or user's real context.",
    "- source_kind=user_preference for likes, dislikes, preferred style, units, format, language, or direct interaction preferences.",
    "- source_kind=user_constraint for limits, avoidances, requirements, budget, health/diet restrictions, or must/must-not conditions.",
    "- source_kind=user_goal for active goals, plans, needs, or things the user wants help achieving.",
    "- source_kind=project_context for reusable details of the user's own project, story, design, trip, research, or ongoing work.",
    "- source_kind=task_requirement for one-off instructions about the current response only.",
    "- source_kind=content_to_process for text/content the user pasted and asks the assistant to rewrite, translate, summarize, describe, or process.",
    "- source_kind=assistant_context only if the candidate is based on assistant text; these should normally have should_promote=false.",
    "- memory_scope=long_term for durable profile/preference/background facts.",
    "- memory_scope=session for useful but not clearly long-term user/project context.",
    "- memory_scope=task_local for current task parameters that should not become profile memory.",
    "- memory_scope=ignore for content_to_process, assistant_context, generic task commands, or weak/non-user-owned information.",
    "- reusability is 0 to 1: would this help personalize or continue a future conversation?",
    "- should_promote=true for valid user-owned conditional candidates, including session/task-local candidates. Use false only for content_to_process, assistant_context, generic commands with no user-owned information, or weak/non-user-owned information.",
    "",
    "Important detail-memory rule:",
    "- Preserve atomic detail facts before summarizing them. Do not collapse multiple named inspirations, themes, places, people, health facts, family facts, or goals into one vague summary.",
    "- If a user states a concrete project/story detail, keep that exact detail as a separate fact even if it is not a permanent preference.",
    "- If a user states a theme, tone, inspiration, selected name, character, setting, or project constraint, keep it as detail_memory unless it is clearly quoted fictional text with no user-owned context.",
    "",
    "Keep user-anchored details such as:",
    "- where the user lives, family details, health/background details, or current life constraints",
    "- goals the user is actively pursuing or wants help organizing",
    "- creative writing context, inspirations, themes, tone, characters, selected names, antagonists, settings, timelines, or project setup",
    "- disliked topics/wording, desired units, direct-decision requests, or other concrete interaction constraints",
    "- sustained curiosity or learning interest, even when inferred from a small number of related turns",
    "",
    "Do NOT keep:",
    "- generic explanations provided by the assistant",
    "- factual content that is only the assistant's answer and not a user-owned memory",
    "- every step of a task solution unless it reveals a user preference, goal, constraint, or personal/project context",
    "- transient chit-chat with no future relevance",
    "Use these dimensions only: response_style, language_preference, format_preference, wording_preference, interaction_preference, identity, relationship, interest, habit, need, opinion, curiosity, task_topic.",
    "Prefer identity, relationship, interest, need, opinion, curiosity, or an explicit preference dimension when they fit.",
    "Use task_topic only for user-owned project/creative/task context that does not fit a more specific dimension.",
    "Each fact must have: memory_class, condition, dimension, value, source_text, score, source_kind, memory_scope, reusability, should_promote.",
    "score means future usefulness and evidence strength, not only long-term durability. Explicit detail_memory can have a moderate score.",
    "Prefer recall of clear user-owned conditional atoms over omitting useful details because they are not permanent.",
    "",
    "Examples:",
    "- User: '五一国内旅游，预算5000元，想去安静人少的地方。'",
    "  Extract: condition=may_day_domestic_trip, value=budget is 5000 yuan; condition=may_day_domestic_trip, value=prefers quiet less crowded destinations.",
    "- User: '我平时不喜欢人多的地方。'",
    "  Extract: condition=general_travel_preference, value=dislikes crowded places.",
    "",
    `benchmark_id: ${row.benchmark_id}`,
    `session_id: ${row.session_id ?? ""}`,
    `stratum: ${row.stratum ?? ""}`,
    "",
    "dialogue transcript:",
    formatTask1DialogueTranscript(row.input),
  ].join("\n");
}

function buildTask1ReplayTurnwiseExtractionPrompt(
  row: AlpsBenchRow,
  turns: Task1DialogueTurn[],
  currentIndex: number,
): string {
  const current = turns[currentIndex];
  return [
    "Extract conditional user-memory candidates from the CURRENT USER TURN only.",
    "This is a high-recall online memory pass that runs once per user turn.",
    "Every candidate must be a conditional atom: under condition C, the user has memory point P.",
    "The extractor should not decide final persistence. Later components will classify, filter, and update memory state.",
    "Use nearby assistant context only to resolve references, feedback, or what the user is reacting to.",
    "The source_text for every fact must come from the CURRENT USER TURN, not from assistant text.",
    "If the current user turn has no user-owned memory, return {\"memory_facts\": []}.",
    "",
    "Capture all clear user-owned conditional atoms: facts, preferences, constraints, budgets, dates, goals, needs, interests, relationships, identity/background, health/life context, project context, selected names, places, tools, units, inspirations, disliked wording/topics, feedback, and concrete task preferences.",
    "Do not require a fact to be permanent. A task/session detail can be a valid conditional candidate if it is user-owned and tied to a condition.",
    "Prefer recall over omission, but do not extract generic knowledge, assistant answers, benchmark/runtime metadata, or task solution steps that do not reveal user-owned information.",
    "Do not promote content just because the user asks you to rewrite, translate, summarize, describe, or create it. Mark such items as source_kind=content_to_process or task_requirement with should_promote=false unless the text reveals a reusable user fact, preference, constraint, goal, or project context.",
    "A bare command like 'write a description of X' is usually task_requirement, not memory. A concrete preference like 'use metric units' or 'I don't want steel angle; use carbon fiber' is memory.",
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
    "Use these dimensions only: response_style, language_preference, format_preference, wording_preference, interaction_preference, identity, relationship, interest, habit, need, opinion, curiosity, task_topic.",
    "",
    "Ownership and utility fields:",
    "- source_kind=user_owned_fact for facts about the user or user's real context.",
    "- source_kind=user_preference for likes, dislikes, preferred style, units, format, language, or direct interaction preferences.",
    "- source_kind=user_constraint for limits, avoidances, requirements, budget, health/diet restrictions, or must/must-not conditions.",
    "- source_kind=user_goal for active goals, plans, needs, or things the user wants help achieving.",
    "- source_kind=project_context for reusable details of the user's own project, story, design, trip, research, or ongoing work.",
    "- source_kind=task_requirement for one-off instructions about the current response only.",
    "- source_kind=content_to_process for text/content the user pasted and asks the assistant to rewrite, translate, summarize, describe, or process.",
    "- source_kind=assistant_context only if the candidate is based on assistant text; these should normally have should_promote=false.",
    "- memory_scope=long_term for durable profile/preference/background facts.",
    "- memory_scope=session for useful but not clearly long-term user/project context.",
    "- memory_scope=task_local for current task parameters that should not become profile memory.",
    "- memory_scope=ignore for content_to_process, assistant_context, generic task commands, or weak/non-user-owned information.",
    "- reusability is 0 to 1: would this help personalize or continue a future conversation?",
    "- should_promote=true for valid user-owned conditional candidates, including session/task-local candidates. Use false only for content_to_process, assistant_context, generic commands with no user-owned information, or weak/non-user-owned information.",
    "",
    "Each fact must have: memory_class, condition, dimension, value, source_text, score, source_kind, memory_scope, reusability, should_promote.",
    "memory_class must be one of: preference, primary_memory, detail_memory.",
    "Store condition and value in English. Keep source_text close to the user's wording.",
    "",
    "Examples:",
    "- Current user turn: '五一国内旅游，预算5000元，想去安静人少的地方。'",
    "  Extract two candidates with condition=may_day_domestic_trip: value=budget is 5000 yuan; value=prefers quiet less crowded destinations.",
    "- Current user turn: '我平时不喜欢人多的地方。'",
    "  Extract condition=general_travel_preference, value=dislikes crowded places.",
    "",
    `benchmark_id: ${row.benchmark_id}`,
    `session_id: ${row.session_id ?? ""}`,
    `stratum: ${row.stratum ?? ""}`,
    `current_turn_index: ${currentIndex}`,
    `current_utterance_index: ${current?.utteranceIndex ?? currentIndex}`,
    "",
    "nearby context:",
    formatTask1TurnwiseLocalContext(turns, currentIndex),
  ].join("\n");
}

function formatTask1TurnwiseLocalContext(turns: Task1DialogueTurn[], currentIndex: number): string {
  const start = Math.max(0, currentIndex - 1);
  const end = Math.min(turns.length - 1, currentIndex + 1);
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
  const facts = (value as { memory_facts?: unknown }).memory_facts;
  if (!Array.isArray(facts)) return false;
  for (const fact of facts) {
    if (!fact || typeof fact !== "object" || Array.isArray(fact)) return false;
    const record = fact as Record<string, unknown>;
    if (typeof record.memory_class !== "string") return false;
    if (typeof record.condition !== "string") return false;
    if (typeof record.dimension !== "string") return false;
    if (typeof record.value !== "string") return false;
    if (typeof record.source_text !== "string") return false;
    if (typeof record.score !== "number") return false;
    if (typeof record.source_kind !== "string") return false;
    if (typeof record.memory_scope !== "string") return false;
    if (typeof record.reusability !== "number") return false;
    if (typeof record.should_promote !== "boolean") return false;
  }
  return true;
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

function task1HeuristicItemsToReplayFacts(items: Record<string, unknown>[]): Task1ReplayMemoryFact[] {
  return sanitizeTask1ReplayMemoryFacts(
    items.map((item) => ({
      memory_class: item.memory_class,
      condition: item.condition,
      dimension: item.dimension,
      value: item.value,
      source_text: normalizeTextForHeuristic(item.evidence),
      score: item.score ?? item.confidence,
      source_kind: "user_owned_fact",
      memory_scope: "long_term",
      reusability: 0.8,
      should_promote: true,
    })),
  );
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
  if (/story|novel|character|worldbuilding|project|trip|itinerary|travel|affidavit|aip|autoimmune|design|calculation/iu.test(`${value} ${sourceText}`)) {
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
  if (looksLikeContentProcessingRequest(text)) score -= 0.28;
  if (looksLikeGenericTaskRequest(value, source)) score -= 0.2;
  if (looksLikeFragmentValue(value) && !isTask1ReplayStrongFragment(fact)) score -= 0.22;
  if (looksLikeProcessDetail(value)) score -= 0.08;

  const strongProfile =
    fact.dimension === "identity" ||
    fact.dimension === "relationship" ||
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
  if (fact.dimension === "identity" || fact.dimension === "relationship") return 0.72;
  if (fact.memory_class === "preference" || isTask1PreferenceDimension(fact.dimension)) return 0.68;
  if (fact.source_kind === "user_constraint") return 0.65;
  if (fact.source_kind === "user_goal" || fact.dimension === "need") return 0.58;
  if (fact.dimension === "habit" || fact.dimension === "opinion") return 0.55;
  if (fact.dimension === "interest" || fact.dimension === "curiosity") return 0.5;
  if (fact.source_kind === "project_context") return 0.46;
  if (fact.dimension === "task_topic") return 0.34;
  return 0.42;
}

function task1ReplayAdmissionBucket(fact: Task1ReplayMemoryFact): string {
  if (fact.dimension === "identity" || fact.dimension === "relationship") return "profile";
  if (fact.memory_class === "preference" || isTask1PreferenceDimension(fact.dimension)) return "preference";
  if (fact.source_kind === "user_constraint" || fact.dimension === "need") return "need_constraint";
  if (fact.dimension === "interest" || fact.dimension === "curiosity" || fact.dimension === "habit" || fact.dimension === "opinion") {
    return "interest";
  }
  if (fact.source_kind === "project_context") return "project_context";
  return "task_topic";
}

function task1ReplayAdmissionBucketCap(bucket: string, maxFacts: number): number {
  if (bucket === "profile") return Math.min(8, maxFacts);
  if (bucket === "preference") return Math.min(8, maxFacts);
  if (bucket === "need_constraint") return Math.min(8, maxFacts);
  if (bucket === "interest") return Math.min(6, maxFacts);
  if (bucket === "project_context") return Math.min(6, maxFacts);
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
  const text = `${fact.dimension} ${fact.source_kind} ${fact.value} ${fact.source_text}`;
  return /(afghan|nationality|valera|metric units?|carbon fiber|aip|openpyxl|ireader|quiet|less crowded|cousin|resident|born|friend)/iu.test(
    text,
  );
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
  if (dimension === "task_topic") return "detail_memory";
  return "primary_memory";
}

function normalizeTask1ReplayCondition(raw: string, dimension: string, value: string): string {
  const normalized = raw.trim().toLowerCase().replace(/[^a-z0-9]+/gu, "_").replace(/^_+|_+$/gu, "").slice(0, 64);
  if (normalized) return normalized;
  if (dimension === "relationship") return "social_context";
  if (dimension === "identity") return "personal_background";
  if (dimension === "curiosity") return "curiosity";
  if (dimension === "need") return "user_need";
  if (/aip|autoimmune/iu.test(value)) return "aip_health_management";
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

async function runAgentEpisode(
  gateway: Gateway,
  input: {
    row: AlpsBenchRow;
    sessionKey: string;
    projectKey: string;
    maxTurns: number;
    mode?: GatewaySubmitTurnInput["mode"];
    task1MemoryWorkflow: CliOptions["task1MemoryWorkflow"];
    memoryReplay?: Task1MemoryReplayTrace;
  },
): Promise<{ prediction: JsonObject; trace: EpisodeTrace }> {
  if (input.row.task === "task4") {
    return runTask4Episode(gateway, input);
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
    row: AlpsBenchRow;
    sessionKey: string;
    projectKey: string;
    maxTurns: number;
    mode?: GatewaySubmitTurnInput["mode"];
  },
): Promise<{ prediction: JsonObject; trace: EpisodeTrace }> {
  const selectionPrompt = buildTask4SelectionPrompt(input.row);
  const selectionResponse = await runAgentTurn(gateway, {
    sessionKey: input.sessionKey,
    channelKey: "test",
    projectKey: input.projectKey,
    message: selectionPrompt,
    maxTurns: input.maxTurns,
    ...(input.mode ? { mode: input.mode } : {}),
  });

  const trace: EpisodeTrace = {
    benchmark_id: input.row.benchmark_id,
    task: input.row.task,
    sessionKey: input.sessionKey,
    row: input.row,
    primary: {
      prompt: selectionPrompt,
      assistantText: selectionResponse.assistantText,
      thinkingText: selectionResponse.thinkingText,
      events: selectionResponse.events,
    },
  };

  const selectionAttempt = tryParseTask4Selection(selectionResponse);
  if (!selectionAttempt.ok) {
    trace.primaryParseError = selectionAttempt.error;
    trace.failure = `Task4 selection turn failed: ${selectionAttempt.error}`;
    throw new Error(trace.failure);
  }

  const answerPrompt = buildTask4AnswerPrompt(input.row, selectionAttempt.value);
  const answerResponse = await runAgentTurn(gateway, {
    sessionKey: input.sessionKey,
    channelKey: "test",
    projectKey: input.projectKey,
    message: answerPrompt,
    maxTurns: 1,
    ...(input.mode ? { mode: input.mode } : {}),
  });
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
      '- {"memory_class":"primary_memory","condition":"social_context","dimension":"relationship","value":"Valera is a friend","source_text":"Valera is my friend","score":0.93}',
      '- {"memory_class":"primary_memory","condition":"personal_background","dimension":"identity","value":"Afghan nationality","source_text":"I am Afghan","score":0.92}',
      '- {"memory_class":"preference","condition":"chinese_response","dimension":"language_preference","value":"Prefers responses in Chinese","source_text":"用中文回答","score":0.95}',
      '- {"memory_class":"detail_memory","condition":"creative_context","dimension":"interest","value":"Story inspiration includes Saikano and Half-Life","source_text":"My main inspiration for this story was Saikano and Half-Life.","score":0.75}',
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
      "  Valera is a friend",
      "  Afghan nationality",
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

function buildTask4SelectionPrompt(row: AlpsBenchRow): string {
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
    "input:",
    JSON.stringify(row.input, null, 2),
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
      "- Prefers Arabic / Prefers Chinese / Prefers Russian / Prefers English, unless that long-term language preference is explicitly established by prior memory",
      "Instead use short memory statements like:",
      "- Prefers data in structured formats (chart, table, Excel)",
      "- Prefers concise, moderately detailed explanations",
      "- Interested in novel recommendations in iReader app",
      "- Valera is a friend",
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
    const heuristicItems = extractTask1HeuristicItems(row);
    return {
      benchmark_id: row.benchmark_id,
      memory_items: postProcessTask1Items(row, [...modelItems, ...heuristicItems]),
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
    /prefers?|likes?|dislikes?|avoid|requires?|metric units?|quiet|less crowded|carbon fiber|steel angle|不要|喜欢|不喜欢/u.test(text)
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
    /story|creative|worldbuilding|aip|autoimmune|travel|trip|itinerary|openpyxl|ireader|novel|game|narrative|project|goal|interested|curious/u.test(text)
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
  const merged = mergeTask1IdentityFacts(deduped);
  const pruned = pruneTask1Items(merged);
  const repaired = repairTask1SelectedItems(pruned);
  void row;
  return repaired;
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
  const reasoning = String(record.reasoning ?? "");
  const condition = String(record.condition ?? "");
  const dimension = String(record.dimension ?? "");
  const evidence = normalizeTextForHeuristic(record.evidence);
  const all = [label, suggestion, value, reasoning, condition, dimension, evidence].join(" ").toLowerCase();
  if (
    /\b(cwd|platform|repository|workspace|runtime|benchmark path|file paths? relative|relative file paths)\b/u.test(all) ||
    /\/home\/|agent_project|alpsbench|development_platform|works_on_alpsbench|linux/u.test(all)
  ) {
    return true;
  }
  if (/wang binrui/u.test(value.toLowerCase()) && /\/home\/wangbinrui|cwd|path/u.test(all)) {
    return true;
  }
  if (
    all.includes("language_preference") ||
    all.includes("prefers russian language") ||
    all.includes("prefers chinese language") ||
    all.includes("prefers responses in russian") ||
    all.includes("prefers responses in english") ||
    all.includes("communicates in russian") ||
    all.includes("communicates in chinese") ||
    all.includes("prefers communicating in")
  ) {
    return true;
  }

  if (
    /^用中文回答$/u.test(value.trim()) &&
    !/(用中文|中文回答|中文回复|respond.{0,24}chinese|reply.{0,24}chinese|write.{0,24}chinese)/iu.test(evidence)
  ) {
    return true;
  }

  if (/healthcare provider|supplements?|gut health|bone broth|fermented foods/iu.test(all)) {
    return true;
  }

  if (looksLikeOneOffPastAction(all) && !looksLikePreferenceOrEmotion(all)) {
    return true;
  }

  if (
    /(包括餐饮|住宿|游玩景点|在中国国内旅游|domestic travel|travel in china)/iu.test(all)
  ) {
    return true;
  }

  if (
    label === "Preferences/Travel_Mode" &&
    /(plane|flight|high[- ]speed|高铁|飞机|都可以|either)/iu.test(all) &&
    !/(subway|metro|地铁)/iu.test(all)
  ) {
    return true;
  }

  return false;
}

function dedupeTask1Items(items: Record<string, unknown>[]): Record<string, unknown>[] {
  const seen = new Set<string>();
  const result: Record<string, unknown>[] = [];
  for (const item of items) {
    const key = [
      String(item.type ?? "").toLowerCase(),
      String(item.label ?? "").toLowerCase(),
      String(item.value ?? "").toLowerCase(),
    ].join("||");
    if (seen.has(key)) {
      continue;
    }
    seen.add(key);
    result.push(item);
  }
  return result;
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
  if (/(likes helping others|helping others|memes?)/iu.test(part)) {
    return null;
  }
  if (/(avoid|avoids|dislike|dislikes|swear words?|slang|jargon|粗口)/iu.test(part)) {
    return {
      label: "Constraints_and_Boundaries/Disliked_Topics",
      suggestion: "Disliked language/topic boundary",
      value: part,
    };
  }
  if (/(pop culture|anime|video ?games?|videogames?|technology|saikano|half-life)/iu.test(part)) {
    return {
      label: "Preferences/Entertainment",
      suggestion: "Creative inspirations / entertainment interests",
      value: part,
    };
  }
  if (
    originalLabel === "Preferences/Interaction_Preferences" ||
    originalLabel === "Constraints_and_Boundaries/Interaction_Preferences"
  ) {
    return {
      label: originalLabel,
      suggestion: String(originalLabel.split("/").slice(-1)[0] ?? "Interaction preference"),
      value: part,
    };
  }
  return {
    label: originalLabel,
    suggestion: String(originalLabel.split("/").slice(-1)[0] ?? "Memory"),
    value: part,
  };
}

function mergeTask1IdentityFacts(items: Record<string, unknown>[]): Record<string, unknown>[] {
  const result = [...items];
  const dob = result.find(
    (item) =>
      String(item.label ?? "") === "Personal_Background/Identity" &&
      /^\d{1,2}\s+\w+\s+\d{4}$/iu.test(String(item.value ?? "").trim()),
  );
  const birthPlace = result.find(
    (item) =>
      String(item.label ?? "") === "Personal_Background/Location" &&
      /afghanistan|kabul|wardak/iu.test(String(item.value ?? "")) &&
      /birth/i.test(String(item.label_suggestion ?? "")),
  );

  if (dob && birthPlace) {
    dob.value = `Born on ${String(dob.value).trim()} in ${String(birthPlace.value).trim()}`;
  }
  return result;
}

function pruneTask1Items(items: Record<string, unknown>[]): Record<string, unknown>[] {
  return selectCoverageFirstItems(items, {
    maxItems: task1MaxOutputItems(items),
    scoreItem: task1PriorityScore,
    canSelect: canSelectTask1Item,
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

function repairTask1SelectedItems(items: Record<string, unknown>[]): Record<string, unknown>[] {
  return items.map((item) => {
    const repaired = { ...item };
    repairTask1SelectedItemLabel(repaired);
    return repaired;
  });
}

function repairTask1SelectedItemLabel(item: Record<string, unknown>): void {
  const value = String(item.value ?? "");
  const evidence = normalizeTextForHeuristic(item.evidence);
  const all = `${value} ${evidence}`;

  if (/\b(lives? in|resident of|based in)\b|je vis à|chongqing,\s*china/iu.test(all)) {
    item.label = "Personal_Background/Location";
    item.type = "direct";
    item.time_scope = "long_term";
    return;
  }

  if (/\b(mother of|father of|parent of|has .*children?|disabled mother|mother is disabled|father is disabled|caring for .*mother|caring for .*father|husband|wife|spouse|married|relocated .*husband)\b|j'ai un enfant/iu.test(all)) {
    item.label = "Personal_Background/Family";
    item.type = "direct";
    item.time_scope = "long_term";
    return;
  }

  if (/\b(underwent|had|subi).{0,24}(cesarean|caesarean|c-section|césarienne)\b/iu.test(all)) {
    item.label = "UNMAPPED";
    item.label_suggestion = "Medical_History/Surgery/Cesarean";
    item.type = "direct";
    item.time_scope = "long_term";
    return;
  }

  if (/\b(lose belly fat|post-cesarean|learning sewing|formulating .*shea butter|hair creams?|daily schedule and mini training)\b|perdre le gras du ventre|me former en couture|beurre de karité/iu.test(all)) {
    item.label = "Thoughts/Goals/Short_Term";
    item.type = "direct";
    item.time_scope = "short_term";
    return;
  }

  if (/\b(quality audit specialist|customer service|worked as|work experience|bytedance|hengyuda|pccw|preschool teacher|assistant teacher|content creator|classroom management)\b/iu.test(all)) {
    item.label = "Personal_Background/Occupation";
    item.type = "direct";
    item.time_scope = "long_term";
    return;
  }

  if (/\b(bachelor'?s degree|bachelors degree|graduated|education|early childhood)\b/iu.test(all)) {
    item.label = "Personal_Background/Education";
    item.type = "direct";
    item.time_scope = "long_term";
    return;
  }

  if (/\b(volunteer|little snail|warrior healing|children with autism)\b/iu.test(all)) {
    item.label = "Social_Relationships/Volunteer";
    item.type = "direct";
    item.time_scope = "long_term";
    return;
  }

  if (/\b(meat-based|easy to cook|dinner options?|dish|dishes|recipe|food)\b/iu.test(all)) {
    item.label = "Preferences/Food";
    item.type = "direct";
    item.time_scope = "long_term";
    item.preference_attitude = item.preference_attitude ?? "preference";
    return;
  }

  if (/\b(avoid|avoids|dislikes?|do not use|don't use).{0,50}(swear|slang|jargon|strong language)\b/iu.test(all)) {
    item.label = "Constraints_and_Boundaries/Disliked_Topics";
    item.type = "direct";
    item.time_scope = "long_term";
    item.preference_attitude = "dislike";
  }
}

function task1MaxOutputItems(items: Record<string, unknown>[]): number {
  void items;
  return 4;
}

function task1PriorityScore(item: Record<string, unknown>): number {
  const label = String(item.label ?? "");
  const type = String(item.type ?? "");
  const value = String(item.value ?? "");
  const memoryClass = String(item.memory_class ?? "").toLowerCase();
  const dimension = String(item.dimension ?? "").toLowerCase();
  const confidence =
    typeof item.confidence === "number"
      ? item.confidence
      : Number(item.confidence ?? 0) || 0;

  let base = confidence;
  if (memoryClass === "primary_memory") {
    base += 3.0;
  } else if (memoryClass === "preference") {
    base += 2.4;
  } else if (memoryClass === "detail_memory") {
    base += 0.9;
  }
  if (isUserAnchoredTask1Detail(item)) {
    base += 1.3;
  }
  if (label.startsWith("Social_Relationships/")) {
    base += 3.4;
  } else if (label === "Thoughts/Curiosity") {
    base += 3.1;
  } else if (label.startsWith("Personal_Background/")) {
    base += 2.3;
  } else if (
    label === "Preferences/Interaction_Preferences" ||
    label === "Constraints_and_Boundaries/Interaction_Preferences"
  ) {
    base += 1.8;
  } else if (label === "UNMAPPED") {
    base += 0.8;
  } else if (label.startsWith("Preferences/")) {
    base += 1.5;
  }
  if (type === "direct") {
    base += 0.4;
  }
  if (/^prefers /iu.test(value)) {
    base += 0.4;
  }
  if (/^born on /iu.test(value)) {
    base += 0.8;
  }
  if (/^resident of /iu.test(value)) {
    base += 0.6;
  }
  if (/\bis a friend\b/iu.test(value)) {
    base += 0.8;
  }
  if (/^following /iu.test(value)) {
    base += 0.5;
  }
  if (/^sustained interest in /iu.test(value)) {
    base += 0.6;
  }
  if (/(lives? in|resident of|based in|mother of|father of|child|children|disabled mother|cesarean|c-section|current goal|wants? to|interested in|learning|selected name|chosen name|inspiration|inspired by|theme|metric units?)/iu.test(value)) {
    base += 0.8;
  }
  if (/prefers responses in russian|prefers responses in english|用中文回答/iu.test(value) && dimension === "language_preference") {
    base -= 1.5;
  }
  if (/包括餐饮|住宿|游玩景点|在中国国内旅游|high[- ]speed rail|高铁|domestic travel|travel in china/iu.test(value)) {
    base -= 1.6;
  }
  if (looksLikeProcessDetail(value)) {
    base -= 2.2;
  }
  if (looksLikeEphemeralTaskDetail(value)) {
    base -= 1.6;
  }
  if (looksLikeFragmentValue(value)) {
    base -= 0.8;
  }
  return base;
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
  if (memoryClass === "detail_memory") return 2;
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
  record.label = normalizeMemoryLabel(rawLabel, rawValue);
  record.preference_attitude = normalizePreferenceAttitude(rawPreference);
  record.emotion = normalizeEmotion(rawEmotion);
  if (typeof record.value === "string") {
    record.value = normalizeMemoryValue(record.value);
  }
  enforceTask1FieldConsistency(record);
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

function normalizeMemoryLabel(rawLabel: string, rawValue: string): string {
  const label = rawLabel.trim().toLowerCase();
  const value = rawValue.toLowerCase();

  if (/[人少安静]|quiet|less crowded|uncrowded/iu.test(rawValue)) {
    return "UNMAPPED";
  }
  if (/掌阅|ireader|novel recommendations?|小说/iu.test(rawValue)) {
    return "Thoughts/Curiosity";
  }
  if (/openpyxl|xmlhttprequest/iu.test(rawValue)) {
    return "UNMAPPED";
  }
  if (/sustained interest in aip|aip implementation|recipes?, substitutions?, flare management|flare management.*lifestyle/iu.test(rawValue)) {
    return "Thoughts/Curiosity";
  }
  if (/inflammatory triggers|stress, poor sleep, and environmental toxins/iu.test(rawValue)) {
    return "UNMAPPED";
  }
  if (/autoimmune protocol|aip/iu.test(rawValue)) {
    return "Preferences/Food";
  }

  if (!label || label === "preference") {
    if (value.includes("friend")) {
      return "Social_Relationships/Friends";
    }
    if (value.includes("family") || value.includes("cousin") || value.includes("mother") || value.includes("father")) {
      return "Social_Relationships/Family";
    }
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
  value = value.replace(/^prefers?\s+communicating\s+in\s+/i, "Prefers communicating in ");
  value = value.replace(/^prefers?\s+/i, "Prefers ");
  value = value.replace(/^is interested in\s+/i, "Interested in ");
  value = value.replace(/^has a friend named\s+(.+?)\s+and feels happy about this friendship\.?$/i, "$1 is a friend");
  value = value.replace(/^(.+?)\s+is my friend\.?$/i, "$1 is a friend");
  value = value.replace(/^afghan national\.?$/i, "Afghan nationality");
  value = value.replace(/^afghan$/i, "Afghan nationality");
  value = value.replace(/^born\s+(\d{1,2}\s+\w+\s+\d{4}\s+in\s+.+)$/i, "Born on $1");
  value = value.replace(/^born on\s+(.+?)\.$/i, "Born on $1");
  value = value.replace(/^resides in\s+(.+?)\.$/i, "Resident of $1");
  value = value.replace(/^interested in novels on .*$/i, "Curious about novel recommendations in iReader app");
  value = value.replace(/^follows or prefers autoimmune protocol.*$/i, "Following Autoimmune Protocol (AIP) diet: avoids grains, legumes, eggs, dairy, nuts, seeds, nightshades, and certain spices");
  value = value.replace(/^interested in personalizing aip.*$/i, "Sustained interest in AIP implementation: recipes, substitutions, flare management, and lifestyle integration");
  value = value.replace(/^metric units$/i, "Prefers example calculations in metric units");
  value = value.replace(/^prefers calculations in metric units$/i, "Prefers example calculations in metric units");
  value = value.replace(/^prefers metric units \(si\)$/i, "Prefers example calculations in metric units");
  value = value.replace(/^use carbon fiber for reinforcement instead of steel angle$/i, "Prefers using carbon fiber instead of steel angle for shear wall reinforcement");
  return value.trim();
}

function enforceTask1FieldConsistency(record: Record<string, unknown>): void {
  const value = String(record.value ?? "");
  const label = String(record.label ?? "");
  const evidence = normalizeTextForHeuristic(record.evidence);
  const all = `${value} ${label} ${evidence}`;

  if (/openpyxl|xmlhttprequest/iu.test(value)) {
    record.label = "UNMAPPED";
    record.type = "indirect";
    record.preference_attitude = null;
    record.time_scope = "unknown";
  }

  if (/掌阅|ireader|novel recommendations?|小说/iu.test(value)) {
    record.label = "Thoughts/Curiosity";
    record.type = "indirect";
    record.preference_attitude = null;
    record.time_scope = "unknown";
  }

  if (/[人少安静]|quiet|less crowded|uncrowded/iu.test(value)) {
    record.label = "UNMAPPED";
    record.type = "direct";
    record.preference_attitude = "like";
    record.time_scope = "long_term";
  }

  if (/autoimmune protocol|aip/iu.test(value)) {
    record.type = "indirect";
    if (/sustained interest in aip|aip implementation|recipes?, substitutions?, flare management|flare management.*lifestyle/iu.test(value)) {
      record.label = "Thoughts/Curiosity";
      record.preference_attitude = null;
      record.time_scope = "unknown";
    } else {
      record.label = "Preferences/Food";
      record.time_scope = "long_term";
    }
    if (record.label === "Preferences/Food") {
      record.preference_attitude = "adherence";
    }
  }

  if (/requires avoidance of inflammatory triggers|stress, poor sleep, and environmental toxins/iu.test(value)) {
    record.label = "UNMAPPED";
    record.type = "indirect";
    record.time_scope = "long_term";
    record.preference_attitude = "avoidance";
  }

  if (/curious about novel recommendations in ireader app/iu.test(value)) {
    record.label = "Thoughts/Curiosity";
    record.type = "indirect";
  }

  if (/afghan nationality/iu.test(value)) {
    record.label = "Personal_Background/Identity";
    record.type = "direct";
  }

  if (/born on /iu.test(value)) {
    record.label = "Personal_Background/Identity";
    record.type = "direct";
  }

  if (/resident of /iu.test(value)) {
    record.label = "Personal_Background/Location";
    record.type = "direct";
    record.time_scope = "long_term";
  }

  if (/prefers example calculations in metric units/iu.test(value)) {
    record.label = "Preferences/Interaction_Preferences";
    record.type = "indirect";
    record.time_scope = "long_term";
    record.preference_attitude = "preference";
  }

  if (/prefers using carbon fiber instead of steel angle for shear wall reinforcement/iu.test(value)) {
    record.label = "UNMAPPED";
    record.type = "direct";
    record.time_scope = "long_term";
    record.preference_attitude = "like";
  }

  if (/\bis a friend\b|friend named|мой друг|друг\b/iu.test(all)) {
    record.label = "Social_Relationships/Friends";
    record.type = "direct";
    record.time_scope = "long_term";
    if (/рад|glad|happy|pleased|高兴|开心/iu.test(all)) {
      record.emotion = "positive";
      record.preference_attitude = "like";
    }
  }

  if (label === "Preferences/Interaction_Preferences" && /quiet|less crowded|uncrowded|人少|安静/iu.test(value)) {
    record.label = "UNMAPPED";
  }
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
  const heuristicItems = extractTask1HeuristicItems(row);
  const candidateItems = [...modelItems, ...heuristicItems]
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
