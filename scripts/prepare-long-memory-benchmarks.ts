import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import process from "node:process";

type JsonObject = Record<string, unknown>;

type CliOptions = {
  sourceRoot: string;
  outputDir: string;
  limitPerDataset: number;
  maxHistoryTurns: number;
  projectRoot: string;
  benchmarks: Array<UnifiedCase["benchmark"]>;
  memBenchFiles?: string[];
  memBenchCategories?: string[];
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

type BenchmarkSuiteSpec = {
  name: string;
  cases: Array<{
    id: string;
    projectKey: string;
    sharedSessionId: string;
    turns: Array<{
      id: string;
      message: string;
      maxTurns: number;
    }>;
  }>;
};

async function main(): Promise<void> {
  const options = parseArgs(process.argv.slice(2));
  const outputDir = path.resolve(options.outputDir);
  await mkdir(outputDir, { recursive: true });

  const sourceRoot = path.resolve(options.sourceRoot);
  const cases = [
    ...(options.benchmarks.includes("longmemeval")
      ? await loadLongMemEvalCases(sourceRoot, options.limitPerDataset)
      : []),
    ...(options.benchmarks.includes("locomo")
      ? await loadLoCoMoCases(sourceRoot, options.limitPerDataset)
      : []),
    ...(options.benchmarks.includes("membench")
      ? await loadMemBenchCases(sourceRoot, options.limitPerDataset, options)
      : []),
  ].map((benchmarkCase) => trimHistory(benchmarkCase, options.maxHistoryTurns));

  const jsonlPath = path.join(outputDir, "long_memory_cases.sample.jsonl");
  await writeFile(jsonlPath, `${cases.map((row) => JSON.stringify(row)).join("\n")}\n`, "utf8");

  const suite = buildPilotDeckSuite(cases, options.projectRoot);
  const suitePath = path.join(outputDir, "long_memory_pilotdeck_suite.sample.json");
  await writeFile(suitePath, `${JSON.stringify(suite, null, 2)}\n`, "utf8");

  const summary = summarizeCases(cases);
  const summaryPath = path.join(outputDir, "summary.json");
  await writeFile(summaryPath, `${JSON.stringify(summary, null, 2)}\n`, "utf8");

  process.stdout.write(`${JSON.stringify({
    status: "ok",
    outputDir,
    jsonlPath,
    suitePath,
    summaryPath,
    summary,
  }, null, 2)}\n`);
}

function parseArgs(argv: string[]): CliOptions {
  const options: Partial<CliOptions> = {
    sourceRoot: path.resolve(process.cwd(), "..", "external_benchmarks"),
    outputDir: path.resolve(process.cwd(), "..", "long_memory_benchmark_data"),
    limitPerDataset: 3,
    maxHistoryTurns: 80,
    projectRoot: process.cwd(),
    benchmarks: ["longmemeval", "locomo", "membench"],
  };

  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (arg === "--source-root") {
      options.sourceRoot = argv[++index];
    } else if (arg.startsWith("--source-root=")) {
      options.sourceRoot = arg.slice("--source-root=".length);
    } else if (arg === "--output-dir") {
      options.outputDir = argv[++index];
    } else if (arg.startsWith("--output-dir=")) {
      options.outputDir = arg.slice("--output-dir=".length);
    } else if (arg === "--limit-per-dataset") {
      options.limitPerDataset = Number(argv[++index]);
    } else if (arg.startsWith("--limit-per-dataset=")) {
      options.limitPerDataset = Number(arg.slice("--limit-per-dataset=".length));
    } else if (arg === "--max-history-turns") {
      options.maxHistoryTurns = Number(argv[++index]);
    } else if (arg.startsWith("--max-history-turns=")) {
      options.maxHistoryTurns = Number(arg.slice("--max-history-turns=".length));
    } else if (arg === "--project-root") {
      options.projectRoot = argv[++index];
    } else if (arg.startsWith("--project-root=")) {
      options.projectRoot = arg.slice("--project-root=".length);
    } else if (arg === "--benchmarks") {
      options.benchmarks = parseBenchmarks(argv[++index]);
    } else if (arg.startsWith("--benchmarks=")) {
      options.benchmarks = parseBenchmarks(arg.slice("--benchmarks=".length));
    } else if (arg === "--membench-files") {
      options.memBenchFiles = parseCsv(argv[++index]);
    } else if (arg.startsWith("--membench-files=")) {
      options.memBenchFiles = parseCsv(arg.slice("--membench-files=".length));
    } else if (arg === "--membench-categories") {
      options.memBenchCategories = parseCsv(argv[++index]);
    } else if (arg.startsWith("--membench-categories=")) {
      options.memBenchCategories = parseCsv(arg.slice("--membench-categories=".length));
    }
  }

  if (!Number.isFinite(options.limitPerDataset) || Number(options.limitPerDataset) < 1) {
    throw new Error("Invalid --limit-per-dataset; expected a positive number.");
  }
  if (!Number.isFinite(options.maxHistoryTurns) || Number(options.maxHistoryTurns) < 1) {
    throw new Error("Invalid --max-history-turns; expected a positive number.");
  }

  return options as CliOptions;
}

function parseBenchmarks(value: string): Array<UnifiedCase["benchmark"]> {
  const benchmarks = parseCsv(value);
  for (const benchmark of benchmarks) {
    if (benchmark !== "longmemeval" && benchmark !== "locomo" && benchmark !== "membench") {
      throw new Error(`Unsupported benchmark filter ${benchmark}.`);
    }
  }
  return benchmarks as Array<UnifiedCase["benchmark"]>;
}

function parseCsv(value: string): string[] {
  return value.split(",").map((item) => item.trim()).filter(Boolean);
}

async function loadLongMemEvalCases(sourceRoot: string, limit: number): Promise<UnifiedCase[]> {
  const sourceFile = path.join(sourceRoot, "LongMemEval", "data", "longmemeval_oracle.json");
  const rows = await readJsonArray<JsonObject>(sourceFile);
  return rows.slice(0, limit).map((row) => {
    const sessions = asArray(row.haystack_sessions).map((session, sessionIndex) => ({
      session_id: String(asArray(row.haystack_session_ids)[sessionIndex] ?? `session_${sessionIndex}`),
      timestamp: optionalString(asArray(row.haystack_dates)[sessionIndex]),
      turns: asArray(session).map((turn, turnIndex) => {
        const value = asObject(turn);
        return {
          role: normalizeRole(value.role),
          content: String(value.content ?? ""),
          timestamp: optionalString(asArray(row.haystack_dates)[sessionIndex]),
          source_id: `${asArray(row.haystack_session_ids)[sessionIndex] ?? sessionIndex}:${turnIndex}`,
          has_answer: value.has_answer === true,
        };
      }),
    }));
    return withHistoryCount({
      benchmark: "longmemeval",
      case_id: String(row.question_id ?? ""),
      source_file: sourceFile,
      question: String(row.question ?? ""),
      answer: String(row.answer ?? ""),
      question_type: optionalString(row.question_type),
      question_date: optionalString(row.question_date),
      evidence: row.answer_session_ids,
      sessions,
      history_turn_count: 0,
    });
  });
}

async function loadLoCoMoCases(sourceRoot: string, limit: number): Promise<UnifiedCase[]> {
  const sourceFile = path.join(sourceRoot, "LoCoMo", "data", "locomo10.json");
  const rows = await readJsonArray<JsonObject>(sourceFile);
  const cases: UnifiedCase[] = [];
  for (const sample of rows) {
    const conversation = asObject(sample.conversation);
    const sessions = Object.keys(conversation)
      .filter((key) => /^session_\d+$/.test(key))
      .sort((a, b) => Number(a.slice("session_".length)) - Number(b.slice("session_".length)))
      .map((sessionKey) => ({
        session_id: sessionKey,
        timestamp: optionalString(conversation[`${sessionKey}_date_time`]),
        turns: asArray(conversation[sessionKey]).map((turn) => {
          const value = asObject(turn);
          return {
            role: "speaker" as const,
            speaker: optionalString(value.speaker),
            content: String(value.text ?? ""),
            timestamp: optionalString(conversation[`${sessionKey}_date_time`]),
            source_id: optionalString(value.dia_id),
          };
        }),
      }));

    for (const qa of asArray(sample.qa)) {
      const qaObject = asObject(qa);
      cases.push(withHistoryCount({
        benchmark: "locomo",
        case_id: `${String(sample.sample_id ?? "locomo")}:${cases.length}`,
        source_file: sourceFile,
        question: String(qaObject.question ?? ""),
        answer: String(qaObject.answer ?? ""),
        question_type: optionalString(qaObject.category),
        evidence: qaObject.evidence,
        sessions,
        history_turn_count: 0,
      }));
      if (cases.length >= limit) return cases;
    }
  }
  return cases;
}

async function loadMemBenchCases(sourceRoot: string, limit: number, options: CliOptions): Promise<UnifiedCase[]> {
  const defaultFiles = [
    "MemData/FirstAgent/simple.json",
    "MemData/FirstAgent/conditional.json",
    "MemData/FirstAgent/highlevel.json",
    "MemData/ThirdAgent/simple.json",
    "MemData/ThirdAgent/highlevel.json",
  ];
  const files = (options.memBenchFiles ?? defaultFiles)
    .map((file) => path.join(sourceRoot, "Membench", file));
  const allowedCategories = new Set(options.memBenchCategories ?? []);
  const cases: UnifiedCase[] = [];
  for (const sourceFile of files) {
    const data = await readJsonObject(sourceFile);
    for (const [category, trajectories] of Object.entries(data)) {
      if (allowedCategories.size > 0 && !allowedCategories.has(category)) continue;
      for (const trajectory of asArray(trajectories)) {
        const value = asObject(trajectory);
        const qa = asObject(value.QA);
        cases.push(withHistoryCount({
          benchmark: "membench",
          case_id: `membench:${path.basename(path.dirname(sourceFile))}:${path.basename(sourceFile, ".json")}:${category}:${String(value.tid ?? cases.length)}`,
          source_file: sourceFile,
          question: String(qa.question ?? ""),
          answer: String(qa.answer ?? ""),
          question_type: `${path.basename(path.dirname(sourceFile))}/${path.basename(sourceFile, ".json")}/${category}`,
          question_date: optionalString(qa.time),
          choices: normalizeChoices(qa.choices),
          gold_choice: optionalString(qa.ground_truth),
          evidence: qa.target_step_id,
          sessions: normalizeMemBenchSessions(value.message_list),
          history_turn_count: 0,
        }));
        if (cases.length >= limit) return cases;
      }
    }
  }
  return cases;
}

function normalizeMemBenchSessions(messageList: unknown): UnifiedSession[] {
  const rawSessions = asArray(messageList);
  if (rawSessions.length === 0) return [];

  if (rawSessions.every((entry) => Array.isArray(entry))) {
    return rawSessions.map((session, sessionIndex) => ({
      session_id: `session_${sessionIndex}`,
      turns: asArray(session).flatMap((turn, turnIndex) => memBenchTurnPair(asObject(turn), sessionIndex, turnIndex)),
    }));
  }

  return [{
    session_id: "session_0",
    turns: rawSessions.flatMap((turn, turnIndex) => memBenchTurnPair(asObject(turn), 0, turnIndex)),
  }];
}

function memBenchTurnPair(turn: JsonObject, sessionIndex: number, turnIndex: number): UnifiedTurn[] {
  const timestamp = optionalString(turn.time);
  const sourceId = `${sessionIndex}:${turn.mid ?? turn.sid ?? turnIndex}`;
  if (typeof turn.message === "string") {
    return [{
      role: "user",
      content: withMeta(turn.message, turn.place, turn.time),
      timestamp,
      source_id: sourceId,
    }];
  }

  const user = String(turn.user_message ?? turn.user ?? "");
  const assistant = String(turn.assistant_message ?? turn.assistant ?? "");
  const result: UnifiedTurn[] = [];
  if (user) {
    result.push({
      role: "user",
      content: withMeta(user, turn.place, turn.time),
      timestamp,
      source_id: `${sourceId}:user`,
    });
  }
  if (assistant) {
    result.push({
      role: "assistant",
      content: withMeta(assistant, turn.place, turn.time),
      timestamp,
      source_id: `${sourceId}:assistant`,
    });
  }
  return result;
}

function withMeta(content: unknown, place: unknown, time: unknown): string {
  const suffix = [
    typeof place === "string" && place.trim() ? `place: ${place.trim()}` : "",
    typeof time === "string" && time.trim() ? `time: ${time.trim()}` : "",
  ].filter(Boolean).join("; ");
  return suffix ? `${String(content)} (${suffix})` : String(content);
}

function trimHistory(benchmarkCase: UnifiedCase, maxHistoryTurns: number): UnifiedCase {
  let remaining = maxHistoryTurns;
  const sessions: UnifiedSession[] = [];
  for (const session of benchmarkCase.sessions) {
    if (remaining <= 0) break;
    const turns = session.turns.slice(0, remaining);
    remaining -= turns.length;
    sessions.push({ ...session, turns });
  }
  return withHistoryCount({ ...benchmarkCase, sessions });
}

function buildPilotDeckSuite(cases: UnifiedCase[], projectRoot: string): BenchmarkSuiteSpec {
  return {
    name: "long-memory-benchmark-smoke-suite",
    cases: cases.map((benchmarkCase) => ({
      id: benchmarkCase.case_id,
      projectKey: path.resolve(projectRoot),
      sharedSessionId: `long-memory:${benchmarkCase.benchmark}:${benchmarkCase.case_id}`,
      turns: [{
        id: "qa",
        message: buildSingleTurnQaPrompt(benchmarkCase),
        maxTurns: 1,
      }],
    })),
  };
}

function buildSingleTurnQaPrompt(benchmarkCase: UnifiedCase): string {
  const history = benchmarkCase.sessions
    .map((session) => {
      const header = `Session ${session.session_id}${session.timestamp ? ` (${session.timestamp})` : ""}`;
      const turns = session.turns.map((turn) => {
        const speaker = turn.speaker ?? turn.role;
        const source = turn.source_id ? ` [${turn.source_id}]` : "";
        return `${speaker}${source}: ${turn.content}`;
      }).join("\n");
      return `${header}\n${turns}`;
    })
    .join("\n\n");

  const choices = benchmarkCase.choices
    ? `\nChoices:\n${Object.entries(benchmarkCase.choices).map(([key, value]) => `${key}. ${value}`).join("\n")}`
    : "";

  return [
    "You are evaluating long-term memory QA.",
    "Use only the history below to answer the question.",
    benchmarkCase.choices
      ? "Return only the single best option letter."
      : "Return a short answer.",
    "",
    "History:",
    history,
    "",
    `Question (${benchmarkCase.question_date ?? "unknown date"}): ${benchmarkCase.question}`,
    choices,
  ].join("\n");
}

function summarizeCases(cases: UnifiedCase[]): JsonObject {
  const byBenchmark: Record<string, number> = {};
  const byType: Record<string, number> = {};
  let totalTurns = 0;
  for (const benchmarkCase of cases) {
    byBenchmark[benchmarkCase.benchmark] = (byBenchmark[benchmarkCase.benchmark] ?? 0) + 1;
    const type = benchmarkCase.question_type ?? "unknown";
    byType[type] = (byType[type] ?? 0) + 1;
    totalTurns += benchmarkCase.history_turn_count;
  }
  return {
    caseCount: cases.length,
    byBenchmark,
    byType,
    totalHistoryTurns: totalTurns,
    meanHistoryTurns: cases.length === 0 ? 0 : totalTurns / cases.length,
  };
}

function withHistoryCount<T extends UnifiedCase>(benchmarkCase: T): T {
  return {
    ...benchmarkCase,
    history_turn_count: benchmarkCase.sessions.reduce((sum, session) => sum + session.turns.length, 0),
  };
}

async function readJsonArray<T>(filePath: string): Promise<T[]> {
  const value = JSON.parse(await readFile(filePath, "utf8"));
  if (!Array.isArray(value)) {
    throw new Error(`Expected JSON array at ${filePath}.`);
  }
  return value as T[];
}

async function readJsonObject(filePath: string): Promise<JsonObject> {
  const value = JSON.parse(await readFile(filePath, "utf8"));
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error(`Expected JSON object at ${filePath}.`);
  }
  return value as JsonObject;
}

function asArray(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}

function asObject(value: unknown): JsonObject {
  return value && typeof value === "object" && !Array.isArray(value) ? value as JsonObject : {};
}

function optionalString(value: unknown): string | undefined {
  if (typeof value === "string" && value.trim()) return value;
  if (typeof value === "number") return String(value);
  return undefined;
}

function normalizeRole(value: unknown): UnifiedTurn["role"] {
  return value === "assistant" ? "assistant" : "user";
}

function normalizeChoices(value: unknown): Record<string, string> | undefined {
  const object = asObject(value);
  const choices: Record<string, string> = {};
  for (const key of ["A", "B", "C", "D"]) {
    if (typeof object[key] === "string") choices[key] = object[key];
  }
  return Object.keys(choices).length > 0 ? choices : undefined;
}

main().catch((error) => {
  console.error(error instanceof Error ? error.stack || error.message : String(error));
  process.exit(1);
});
