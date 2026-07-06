import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import {
  buildStructuredMemoryStates,
  inferStructuredMemoryQuery,
  normalizeStructuredMemoryFacts,
  retrieveStructuredMemoryStates,
  type StructuredMemoryFact,
  type StructuredMemoryState,
} from "../src/context/index.js";

type CliOptions = {
  casesPath: string;
  tracesPath: string;
  outputDir: string;
  limit?: number;
  retrieveLimit: number;
};

type UnifiedCase = {
  benchmark: string;
  case_id: string;
  question: string;
  answer: string;
  gold_choice?: string;
  choices?: Record<string, string>;
};

type TraceRow = {
  case_id: string;
  structured_memory_build?: {
    snapshotPath?: string;
    goldInFacts?: boolean;
    goldInStates?: boolean;
  };
  memory_context?: {
    structured?: {
      goldInRetrieved?: boolean;
      goldInState?: boolean;
      querySubject?: string;
      queryAttribute?: string;
    };
  };
  prediction?: {
    correct?: boolean;
    value_correct?: boolean;
    structured_gold_in_state?: boolean;
    structured_gold_in_retrieved?: boolean;
  };
};

type SnapshotLike = {
  facts?: unknown[];
};

type ReplayRow = {
  case_id: string;
  answer: string;
  query_subject?: string;
  query_attribute?: string;
  old_correct: boolean;
  old_value_correct: boolean;
  old_gold_in_state: boolean;
  old_gold_in_retrieved: boolean;
  replay_gold_in_facts: boolean;
  replay_gold_in_state: boolean;
  replay_gold_in_retrieved: boolean;
  replay_fact_count: number;
  replay_state_count: number;
  replay_retrieved_count: number;
  selected: Array<{
    title: string;
    score: number;
    reasons: string[];
    values: string[];
  }>;
  rebuilt_snapshot_path?: string;
};

async function main(): Promise<void> {
  const options = parseArgs(process.argv.slice(2));
  const cases = await readJsonl<UnifiedCase>(path.resolve(options.casesPath), options.limit);
  const caseMap = new Map(cases.map((item) => [item.case_id, item]));
  const traces = await readJsonl<TraceRow>(path.resolve(options.tracesPath), options.limit);
  await mkdir(options.outputDir, { recursive: true });
  await mkdir(path.join(options.outputDir, "rebuilt_states"), { recursive: true });

  const rows: ReplayRow[] = [];
  for (const trace of traces) {
    const benchmarkCase = caseMap.get(trace.case_id);
    if (!benchmarkCase) continue;
    const snapshotPath = trace.structured_memory_build?.snapshotPath;
    if (!snapshotPath) continue;

    const snapshot = JSON.parse(await readFile(snapshotPath, "utf8")) as SnapshotLike;
    const facts = normalizeStructuredMemoryFacts((snapshot.facts ?? []).map(savedFactToRaw)) as StructuredMemoryFact[];
    const states = buildStructuredMemoryStates(facts);
    const query = inferStructuredMemoryQuery(benchmarkCase.question);
    const retrieved = retrieveStructuredMemoryStates(states, query, options.retrieveLimit);
    const rebuiltSnapshotPath = path.join(options.outputDir, "rebuilt_states", `${hashId(trace.case_id).slice(0, 16)}.json`);
    await writeFile(rebuiltSnapshotPath, `${JSON.stringify({
      version: 1,
      sourceSnapshotPath: snapshotPath,
      case_id: trace.case_id,
      facts,
      states,
      retrieved: retrieved.map((item) => ({
        score: item.score,
        reasons: item.reasons,
        state: item.state,
      })),
    }, null, 2)}\n`, "utf8");

    rows.push({
      case_id: trace.case_id,
      answer: benchmarkCase.answer,
      ...(query.subject ? { query_subject: query.subject } : {}),
      ...(query.attribute ? { query_attribute: query.attribute } : {}),
      old_correct: trace.prediction?.correct === true,
      old_value_correct: trace.prediction?.value_correct === true,
      old_gold_in_state: trace.prediction?.structured_gold_in_state === true
        || trace.memory_context?.structured?.goldInState === true
        || trace.structured_memory_build?.goldInStates === true,
      old_gold_in_retrieved: trace.prediction?.structured_gold_in_retrieved === true
        || trace.memory_context?.structured?.goldInRetrieved === true,
      replay_gold_in_facts: facts.some((fact) => factMatchesAnswer(fact, benchmarkCase.answer)),
      replay_gold_in_state: states.some((state) => stateMatchesAnswer(state, benchmarkCase.answer)),
      replay_gold_in_retrieved: retrieved.some((item) => stateMatchesAnswer(item.state, benchmarkCase.answer)),
      replay_fact_count: facts.length,
      replay_state_count: states.length,
      replay_retrieved_count: retrieved.length,
      selected: retrieved.map((item) => ({
        title: `${item.state.condition.subject}.${item.state.condition.attribute}`,
        score: item.score,
        reasons: item.reasons,
        values: stateValues(item.state).slice(0, 6),
      })),
      rebuilt_snapshot_path: rebuiltSnapshotPath,
    });
  }

  const summary = summarize(rows, options);
  await writeFile(path.join(options.outputDir, "replay_predictions.jsonl"), `${rows.map((row) => JSON.stringify(row)).join("\n")}\n`, "utf8");
  await writeFile(path.join(options.outputDir, "summary.json"), `${JSON.stringify(summary, null, 2)}\n`, "utf8");
  process.stdout.write(`${JSON.stringify({ status: "ok", outputDir: options.outputDir, summary }, null, 2)}\n`);
}

function parseArgs(argv: string[]): CliOptions {
  const options: Partial<CliOptions> = {
    outputDir: path.resolve(process.cwd(), "..", "long_memory_benchmark_runs", `structured_replay_${Date.now()}`),
    retrieveLimit: 6,
  };
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (arg === "--cases") {
      options.casesPath = argv[++index];
    } else if (arg.startsWith("--cases=")) {
      options.casesPath = arg.slice("--cases=".length);
    } else if (arg === "--traces") {
      options.tracesPath = argv[++index];
    } else if (arg.startsWith("--traces=")) {
      options.tracesPath = arg.slice("--traces=".length);
    } else if (arg === "--output-dir") {
      options.outputDir = path.resolve(argv[++index] ?? "");
    } else if (arg.startsWith("--output-dir=")) {
      options.outputDir = path.resolve(arg.slice("--output-dir=".length));
    } else if (arg === "--limit") {
      options.limit = Number(argv[++index]);
    } else if (arg.startsWith("--limit=")) {
      options.limit = Number(arg.slice("--limit=".length));
    } else if (arg === "--retrieve-limit") {
      options.retrieveLimit = Number(argv[++index]);
    } else if (arg.startsWith("--retrieve-limit=")) {
      options.retrieveLimit = Number(arg.slice("--retrieve-limit=".length));
    }
  }
  if (!options.casesPath) throw new Error("Missing required --cases <path>.");
  if (!options.tracesPath) throw new Error("Missing required --traces <path>.");
  if (!Number.isFinite(options.retrieveLimit) || (options.retrieveLimit ?? 0) < 1) {
    throw new Error("Invalid --retrieve-limit; expected a positive number.");
  }
  return options as CliOptions;
}

async function readJsonl<T>(filePath: string, limit?: number): Promise<T[]> {
  const lines = (await readFile(filePath, "utf8")).split(/\n/u).filter((line) => line.trim());
  const selected = limit ? lines.slice(0, limit) : lines;
  return selected.map((line) => JSON.parse(line) as T);
}

function savedFactToRaw(fact: unknown): Record<string, unknown> {
  if (!fact || typeof fact !== "object" || Array.isArray(fact)) return {};
  const item = fact as Record<string, unknown>;
  return {
    kind: item.kind,
    condition: item.condition,
    value: item.value,
    evidence: item.evidence,
    source_turn_id: item.sourceTurnId ?? item.source_turn_id,
    source_role: item.sourceRole ?? item.source_role,
    confidence: item.confidence,
    created_at: item.createdAt ?? item.created_at,
  };
}

function summarize(rows: ReplayRow[], options: CliOptions): Record<string, unknown> {
  const total = rows.length;
  const oldCorrect = rows.filter((row) => row.old_correct).length;
  const oldValueCorrect = rows.filter((row) => row.old_value_correct).length;
  const oldGoldInState = rows.filter((row) => row.old_gold_in_state).length;
  const oldGoldInRetrieved = rows.filter((row) => row.old_gold_in_retrieved).length;
  const replayGoldInFacts = rows.filter((row) => row.replay_gold_in_facts).length;
  const replayGoldInState = rows.filter((row) => row.replay_gold_in_state).length;
  const replayGoldInRetrieved = rows.filter((row) => row.replay_gold_in_retrieved).length;
  return {
    casesPath: path.resolve(options.casesPath),
    tracesPath: path.resolve(options.tracesPath),
    retrieveLimit: options.retrieveLimit,
    total,
    old: {
      correct: oldCorrect,
      accuracy: ratio(oldCorrect, total),
      valueCorrect: oldValueCorrect,
      valueAccuracy: ratio(oldValueCorrect, total),
      goldInState: oldGoldInState,
      goldInStateRate: ratio(oldGoldInState, total),
      goldInRetrieved: oldGoldInRetrieved,
      goldInRetrievedRate: ratio(oldGoldInRetrieved, total),
    },
    replay: {
      goldInFacts: replayGoldInFacts,
      goldInFactsRate: ratio(replayGoldInFacts, total),
      goldInState: replayGoldInState,
      goldInStateRate: ratio(replayGoldInState, total),
      goldInRetrieved: replayGoldInRetrieved,
      goldInRetrievedRate: ratio(replayGoldInRetrieved, total),
      meanFactCount: mean(rows.map((row) => row.replay_fact_count)),
      meanStateCount: mean(rows.map((row) => row.replay_state_count)),
      meanRetrievedCount: mean(rows.map((row) => row.replay_retrieved_count)),
    },
    delta: {
      goldInState: replayGoldInState - oldGoldInState,
      goldInRetrieved: replayGoldInRetrieved - oldGoldInRetrieved,
    },
  };
}

function factMatchesAnswer(fact: StructuredMemoryFact, answer: string): boolean {
  return memoryValueMatchesAnswer(fact.value, answer)
    || memoryValueMatchesAnswer(fact.canonicalValue, answer)
    || memoryValueMatchesAnswer(fact.evidence, answer);
}

function stateMatchesAnswer(state: StructuredMemoryState, answer: string): boolean {
  return stateValues(state).some((value) => memoryValueMatchesAnswer(value, answer));
}

function stateValues(state: StructuredMemoryState): string[] {
  const values = [
    state.value,
    state.canonicalValue,
    ...state.history.flatMap((item) => [item.value, item.canonicalValue, item.evidence]),
  ];
  return values.filter((value, index, all) => Boolean(value) && all.indexOf(value) === index);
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

function normalizeText(value: string): string {
  return value
    .trim()
    .toLowerCase()
    .normalize("NFKC")
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .replace(/\s+/gu, " ")
    .trim();
}

function ratio(count: number, total: number): number {
  return total === 0 ? 0 : count / total;
}

function mean(values: number[]): number {
  return values.length === 0 ? 0 : values.reduce((sum, value) => sum + value, 0) / values.length;
}

function hashId(value: string): string {
  return createHash("sha1").update(value).digest("hex");
}

await main();
