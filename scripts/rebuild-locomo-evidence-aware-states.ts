import { mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import {
  inferStructuredMemoryQuery,
  rebuildEvidenceAwareStructuredMemoryStates,
  retrieveStructuredMemoryStates,
  type StructuredMemoryFact,
  type StructuredMemoryState,
} from "../src/context/index.js";

type Json = Record<string, unknown>;

type Options = {
  casesRoot: string;
  runRoot: string;
  outputDir: string;
  label: string;
  retrieveLimit: number;
};

type LocomoCase = {
  case_id: string;
  memory_group_id: string;
  question: string;
  answer: string;
  question_type: string;
  sessions?: Array<{
    timestamp?: string;
    turns?: Array<{ source_id?: string; timestamp?: string }>;
  }>;
};

type Snapshot = {
  sessionId?: string;
  facts?: StructuredMemoryFact[];
  states?: StructuredMemoryState[];
};

const CATEGORY_NAMES: Record<string, string> = {
  "1": "multi_hop",
  "2": "temporal",
  "3": "open_domain",
  "4": "single_hop",
  "5": "adversarial",
};

async function main(): Promise<void> {
  const options = parseArgs(process.argv.slice(2));
  const cases = await loadCases(options.casesRoot);
  const snapshots = await loadSnapshots(options.runRoot);
  await mkdir(options.outputDir, { recursive: true });
  await mkdir(path.join(options.outputDir, "snapshots"), { recursive: true });

  const rows: Json[] = [];
  const conversationDiagnostics: Json[] = [];
  for (const [conversation, snapshot] of [...snapshots.entries()].sort(([left], [right]) => left.localeCompare(right))) {
    const conversationCases = cases.get(conversation) ?? [];
    const sourceTimestamps = sourceTimestampMap(conversationCases[0]);
    const sourceFacts = snapshot.facts ?? [];
    const legacyStates = snapshot.states ?? [];
    const rebuilt = rebuildEvidenceAwareStructuredMemoryStates(sourceFacts, {
      sourceTimestamps,
      preserveFullHistory: true,
    });
    const snapshotPath = path.join(options.outputDir, "snapshots", `${conversation}.json`);
    await writeFile(snapshotPath, `${JSON.stringify({
      version: 2,
      mode: "evidence_aware_offline",
      sourceSessionId: snapshot.sessionId,
      sourceFacts,
      derivedFacts: rebuilt.facts.slice(sourceFacts.length),
      states: rebuilt.states,
      diagnostics: rebuilt.diagnostics,
    }, null, 2)}\n`, "utf8");

    conversationDiagnostics.push({
      conversation,
      legacyFactCount: sourceFacts.length,
      legacyStateCount: legacyStates.length,
      rebuiltFactCount: rebuilt.facts.length,
      rebuiltStateCount: rebuilt.states.length,
      ...rebuilt.diagnostics,
      snapshotPath,
    });

    for (const benchmarkCase of conversationCases) {
      const query = inferStructuredMemoryQuery(benchmarkCase.question);
      const legacyRetrieved = retrieveStructuredMemoryStates(legacyStates, query, options.retrieveLimit);
      const rebuiltRetrieved = retrieveStructuredMemoryStates(rebuilt.states, query, options.retrieveLimit);
      rows.push({
        case_id: benchmarkCase.case_id,
        conversation,
        question_type: String(benchmarkCase.question_type),
        answer: benchmarkCase.answer,
        source_fact_match: sourceFacts.some((fact) => factMatchesAnswer(fact, benchmarkCase.answer)),
        derived_fact_match: rebuilt.facts.slice(sourceFacts.length).some((fact) => factMatchesAnswer(fact, benchmarkCase.answer)),
        legacy_state_match: legacyStates.some((state) => stateMatchesAnswer(state, benchmarkCase.answer)),
        rebuilt_state_match: rebuilt.states.some((state) => stateMatchesAnswer(state, benchmarkCase.answer)),
        legacy_retrieved_match: legacyRetrieved.some((item) => stateMatchesAnswer(item.state, benchmarkCase.answer)),
        rebuilt_retrieved_match: rebuiltRetrieved.some((item) => stateMatchesAnswer(item.state, benchmarkCase.answer)),
      });
    }
  }

  const summary = {
    evaluation: "locomo_existing_facts_evidence_aware_state_rebuild",
    label: options.label,
    modelCalls: 0,
    stateRegenerationFromExistingFacts: true,
    casesRoot: options.casesRoot,
    runRoot: options.runRoot,
    retrieveLimit: options.retrieveLimit,
    conversations: snapshots.size,
    questions: rows.length,
    structure: summarizeStructure(conversationDiagnostics),
    overall: summarizeRows(rows),
    withoutAdversarial: summarizeRows(rows.filter((row) => row.question_type !== "5")),
    byCategory: Object.fromEntries(
      Object.entries(groupBy(rows, (row) => String(row.question_type))).map(([category, categoryRows]) => [
        CATEGORY_NAMES[category] ?? category,
        summarizeRows(categoryRows),
      ]),
    ),
  };
  await writeFile(path.join(options.outputDir, "rows.jsonl"), `${rows.map((row) => JSON.stringify(row)).join("\n")}\n`, "utf8");
  await writeFile(path.join(options.outputDir, "conversation_diagnostics.json"), `${JSON.stringify(conversationDiagnostics, null, 2)}\n`, "utf8");
  await writeFile(path.join(options.outputDir, "summary.json"), `${JSON.stringify(summary, null, 2)}\n`, "utf8");
  process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
}

function parseArgs(argv: string[]): Options {
  const values = new Map<string, string>();
  for (let index = 0; index < argv.length; index += 1) {
    const argument = argv[index]!;
    if (!argument.startsWith("--")) continue;
    const [key, inline] = argument.split("=", 2);
    values.set(key, inline ?? argv[++index] ?? "");
  }
  const casesRoot = path.resolve(values.get("--cases-root") ?? "");
  const runRoot = path.resolve(values.get("--run-root") ?? "");
  const outputDir = path.resolve(values.get("--output-dir") ?? "");
  if (!values.get("--cases-root") || !values.get("--run-root") || !values.get("--output-dir")) {
    throw new Error("Required: --cases-root PATH --run-root PATH --output-dir PATH");
  }
  const retrieveLimit = Number(values.get("--retrieve-limit") ?? 10);
  if (!Number.isInteger(retrieveLimit) || retrieveLimit < 1) throw new Error("--retrieve-limit must be a positive integer");
  return {
    casesRoot,
    runRoot,
    outputDir,
    label: values.get("--label") || path.basename(runRoot),
    retrieveLimit,
  };
}

async function loadCases(root: string): Promise<Map<string, LocomoCase[]>> {
  const paths = (await recursiveFiles(root)).filter((file) => path.basename(file) === "long_memory_cases.sample.jsonl");
  const result = new Map<string, LocomoCase[]>();
  for (const file of paths) {
    const rows = await readJsonl<LocomoCase>(file);
    for (const row of rows) {
      const conversation = row.memory_group_id || row.case_id.split(":", 1)[0]!;
      const group = result.get(conversation) ?? [];
      group.push(row);
      result.set(conversation, group);
    }
  }
  return result;
}

async function loadSnapshots(root: string): Promise<Map<string, Snapshot>> {
  const paths = (await recursiveFiles(root)).filter((file) => path.basename(file) === "traces.jsonl");
  const result = new Map<string, Snapshot>();
  for (const file of paths.sort()) {
    const conversation = file.split(path.sep).find((part) => /^conv-/u.test(part));
    if (!conversation || result.has(conversation)) continue;
    const traces = await readJsonl<Json>(file);
    for (const trace of traces) {
      const build = trace.structured_memory_build as Json | undefined;
      const snapshotPath = typeof build?.snapshotPath === "string" ? build.snapshotPath : "";
      if (!snapshotPath) continue;
      result.set(conversation, JSON.parse(await readFile(snapshotPath, "utf8")) as Snapshot);
      break;
    }
  }
  return result;
}

function sourceTimestampMap(benchmarkCase: LocomoCase | undefined): Record<string, string> {
  const result: Record<string, string> = {};
  for (const session of benchmarkCase?.sessions ?? []) {
    for (const turn of session.turns ?? []) {
      if (turn.source_id) result[turn.source_id] = turn.timestamp || session.timestamp || "";
    }
  }
  return result;
}

function summarizeRows(rows: Json[]): Json {
  return {
    questions: rows.length,
    sourceFactCoverage: rate(rows, "source_fact_match"),
    derivedTemporalCoverage: rate(rows, "derived_fact_match"),
    legacyStateCoverage: rate(rows, "legacy_state_match"),
    rebuiltStateCoverage: rate(rows, "rebuilt_state_match"),
    stateCoverageDelta: rate(rows, "rebuilt_state_match") - rate(rows, "legacy_state_match"),
    legacyRetrievedAtK: rate(rows, "legacy_retrieved_match"),
    rebuiltRetrievedAtK: rate(rows, "rebuilt_retrieved_match"),
    retrievedAtKDelta: rate(rows, "rebuilt_retrieved_match") - rate(rows, "legacy_retrieved_match"),
  };
}

function summarizeStructure(rows: Json[]): Json {
  const legacyFacts = sum(rows, "legacyFactCount");
  const legacyStates = sum(rows, "legacyStateCount");
  const rebuiltFacts = sum(rows, "rebuiltFactCount");
  const rebuiltStates = sum(rows, "rebuiltStateCount");
  const conflicts = sum(rows, "conflictedStateCount");
  const transitions: Record<string, number> = {};
  for (const row of rows) {
    const counts = row.transitionCounts as Record<string, number> | undefined;
    for (const [operation, count] of Object.entries(counts ?? {})) {
      transitions[operation] = (transitions[operation] ?? 0) + count;
    }
  }
  return {
    legacyFacts,
    legacyStates,
    rebuiltFacts,
    rebuiltStates,
    derivedTemporalFacts: rebuiltFacts - legacyFacts,
    stateCountDelta: rebuiltStates - legacyStates,
    stateCompressionLegacy: legacyStates / Math.max(1, legacyFacts),
    stateCompressionRebuilt: rebuiltStates / Math.max(1, rebuiltFacts),
    rebuiltConflictedStates: conflicts,
    rebuiltConflictRate: conflicts / Math.max(1, rebuiltStates),
    transitions,
  };
}

function factMatchesAnswer(fact: StructuredMemoryFact, answer: string): boolean {
  return [fact.value, fact.canonicalValue, fact.evidence].some((value) => memoryValueMatchesAnswer(value, answer));
}

function stateMatchesAnswer(state: StructuredMemoryState, answer: string): boolean {
  return [
    state.value,
    state.canonicalValue,
    ...(state.previousValues ?? []).flatMap((item) => [item.value, item.canonicalValue, item.evidence]),
    ...state.history.flatMap((item) => [item.value, item.canonicalValue, item.evidence]),
  ].some((value) => memoryValueMatchesAnswer(value, answer));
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
  return value.toLowerCase().normalize("NFKC").replace(/[^\p{L}\p{N}]+/gu, " ").trim();
}

function rate(rows: Json[], key: string): number {
  return rows.filter((row) => row[key] === true).length / Math.max(1, rows.length);
}

function sum(rows: Json[], key: string): number {
  return rows.reduce((total, row) => total + Number(row[key] ?? 0), 0);
}

function groupBy<T>(rows: T[], key: (row: T) => string): Record<string, T[]> {
  const result: Record<string, T[]> = {};
  for (const row of rows) (result[key(row)] ??= []).push(row);
  return result;
}

async function recursiveFiles(root: string): Promise<string[]> {
  const entries = await readdir(root, { withFileTypes: true });
  const nested = await Promise.all(entries.map(async (entry) => {
    const value = path.join(root, entry.name);
    return entry.isDirectory() ? recursiveFiles(value) : [value];
  }));
  return nested.flat();
}

async function readJsonl<T>(file: string): Promise<T[]> {
  return (await readFile(file, "utf8"))
    .split(/\n/u)
    .filter((line) => line.trim())
    .map((line) => JSON.parse(line) as T);
}

await main();
