import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import process from "node:process";

type JsonObject = Record<string, unknown>;

type Args = {
  runDirs: string[];
  outputDir: string;
  k: number;
};

type SourceRecord = {
  sourceTurnId?: unknown;
};

type Snapshot = {
  facts?: Array<JsonObject & SourceRecord>;
  states?: Array<JsonObject & {
    stateKey?: unknown;
    history?: SourceRecord[];
    transitions?: SourceRecord[];
    sourceFactIds?: unknown;
    activeSourceFactIds?: unknown;
  }>;
};

type RecallRow = {
  case_id: string;
  gold_turn_ids: number[];
  retrieved_turn_ids: number[];
  retrieved_memory_count: number;
  mapped_memory_count: number;
  covered_gold_turn_ids: number[];
  recall_at_10: number;
  hit_at_10: boolean;
};

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  await mkdir(args.outputDir, { recursive: true });

  const summaries: JsonObject[] = [];
  for (const runDirValue of args.runDirs) {
    const runDir = path.resolve(runDirValue);
    const result = await evaluateRun(runDir, args.k);
    const name = path.basename(runDir);
    await writeJsonl(path.join(args.outputDir, `${name}.recall_at_${args.k}.jsonl`), result.rows);
    await writeFile(
      path.join(args.outputDir, `${name}.summary.json`),
      `${JSON.stringify(result.summary, null, 2)}\n`,
      "utf8",
    );
    summaries.push(result.summary);
    process.stdout.write(
      `[membench-recall@${args.k}] ${name}: macro=${formatRate(result.summary.macroRecallAt10)} `
      + `micro=${formatRate(result.summary.microRecallAt10)} rows=${String(result.summary.total)}\n`,
    );
  }

  const combined = summarizeCombined(summaries, args.k);
  await writeFile(path.join(args.outputDir, "summary.json"), `${JSON.stringify(combined, null, 2)}\n`, "utf8");
}

async function evaluateRun(runDir: string, k: number): Promise<{ rows: RecallRow[]; summary: JsonObject }> {
  const summaryPath = path.join(runDir, "summary.json");
  const runSummary = await readJson(summaryPath);
  const casesPath = requiredString(runSummary.casesPath, `${summaryPath}: casesPath`);
  const tracesPath = path.join(runDir, "traces.jsonl");
  const [cases, traces, snapshotTraceMaps] = await Promise.all([
    readJsonl(casesPath),
    readJsonl(tracesPath),
    readSnapshotTraceChain(summaryPath),
  ]);
  const caseById = new Map(cases.map((row) => [String(row.case_id ?? ""), row]));
  const snapshotCache = new Map<string, Promise<Snapshot>>();
  const rows: RecallRow[] = [];
  let missingSnapshots = 0;
  let unmappedMemories = 0;

  for (const trace of traces) {
    const caseId = String(trace.case_id ?? "");
    const benchmarkCase = caseById.get(caseId);
    if (!caseId || !benchmarkCase) continue;
    const goldTurnIds = collectIntegerIds(benchmarkCase.evidence);
    if (goldTurnIds.size === 0) continue;

    const selected = asObjects(asObject(trace.memory_context)?.selectedMemories).slice(0, k);
    const renderedEvidence = extractRenderedEvidence(String(asObject(trace.memory_context)?.context ?? "")).slice(0, k);
    const snapshotPath = findSnapshotPath(caseId, snapshotTraceMaps);
    let snapshot: Snapshot | undefined;
    if (snapshotPath) {
      let pending = snapshotCache.get(snapshotPath);
      if (!pending) {
        pending = readJson(snapshotPath) as Promise<Snapshot>;
        snapshotCache.set(snapshotPath, pending);
      }
      snapshot = await pending;
    } else {
      missingSnapshots += 1;
    }

    const retrievedTurnIds = new Set<number>();
    let mappedMemoryCount = 0;
    for (const [index, item] of selected.entries()) {
      const snapshotSources = snapshot ? sourceTurnIdsForMemory(item, snapshot) : [];
      const sources = snapshotSources.length > 0
        ? snapshotSources
        : sourceTurnIdsForEvidence(renderedEvidence[index] ?? "", benchmarkCase);
      if (sources.length > 0) mappedMemoryCount += 1;
      else unmappedMemories += 1;
      for (const source of sources) {
        const id = sourceTurnNumericId(source);
        if (id !== undefined) retrievedTurnIds.add(id);
      }
    }
    const covered = [...goldTurnIds].filter((id) => retrievedTurnIds.has(id)).sort((a, b) => a - b);
    rows.push({
      case_id: caseId,
      gold_turn_ids: [...goldTurnIds].sort((a, b) => a - b),
      retrieved_turn_ids: [...retrievedTurnIds].sort((a, b) => a - b),
      retrieved_memory_count: selected.length,
      mapped_memory_count: mappedMemoryCount,
      covered_gold_turn_ids: covered,
      recall_at_10: covered.length / goldTurnIds.size,
      hit_at_10: covered.length > 0,
    });
  }

  return {
    rows,
    summary: summarizeRows(path.basename(runDir), rows, k, missingSnapshots, unmappedMemories),
  };
}

function extractRenderedEvidence(context: string): string[] {
  const lines = context.split(/\r?\n/u).map((line) => line.trim());
  const markerIndex = lines.findIndex((line) => line === "Retrieved structured memory candidates:" || line === "Evidence:");
  if (markerIndex < 0) return [];
  const candidateLines: string[] = [];
  for (const line of lines.slice(markerIndex + 1)) {
    if (/^\d+\.\s/u.test(line)) {
      candidateLines.push(line);
      continue;
    }
    if (candidateLines.length > 0) break;
  }
  return candidateLines.map((line) => {
      for (const marker of ['evidence="', 'quote="']) {
        const start = line.indexOf(marker);
        if (start < 0) continue;
        const valueStart = start + marker.length;
        const end = line.lastIndexOf('"');
        if (end > valueStart) return line.slice(valueStart, end).replace(/\\"/gu, '"').trim();
      }
      return "";
    });
}

function sourceTurnIdsForEvidence(evidence: string, benchmarkCase: JsonObject): string[] {
  const needle = normalizeText(evidence);
  if (!needle) return [];
  const sessions = asObjects(benchmarkCase.sessions);
  const matches: string[] = [];
  for (const session of sessions) {
    for (const turn of asObjects(session.turns)) {
      const content = normalizeText(String(turn.content ?? ""));
      if (!content || (!content.includes(needle) && !needle.includes(content))) continue;
      const sourceId = String(turn.source_id ?? "");
      if (sourceId) matches.push(sourceId);
    }
  }
  return uniqueStrings(matches);
}

function sourceTurnIdsForMemory(item: JsonObject, snapshot: Snapshot): string[] {
  const id = String(item.id ?? "");
  const source = String(item.source ?? "");
  const facts = snapshot.facts ?? [];
  const factById = new Map(facts.map((fact) => [String(fact.factId ?? ""), fact]));
  if (source === "structured_reflective_evidence") {
    const fact = factById.get(id);
    return uniqueStrings([String(fact?.sourceTurnId ?? "")]);
  }

  const state = (snapshot.states ?? []).find((candidate) => String(candidate.stateKey ?? "") === id);
  if (!state) return [];
  const direct = [
    ...(state.history ?? []).map((entry) => String(entry.sourceTurnId ?? "")),
    ...(state.transitions ?? []).map((entry) => String(entry.sourceTurnId ?? "")),
  ];
  const factIds = uniqueStrings([
    ...asStrings(state.sourceFactIds),
    ...asStrings(state.activeSourceFactIds),
  ]);
  const factSources = factIds.map((factId) => String(factById.get(factId)?.sourceTurnId ?? ""));
  return uniqueStrings([...direct, ...factSources]);
}

async function readSnapshotTraceChain(initialSummaryPath: string): Promise<Array<Map<string, JsonObject>>> {
  const maps: Array<Map<string, JsonObject>> = [];
  const visited = new Set<string>();
  let summaryPath: string | undefined = initialSummaryPath;
  while (summaryPath && !visited.has(summaryPath)) {
    visited.add(summaryPath);
    const summary = await readJson(summaryPath);
    const reuseTracesPath = typeof summary.reuseTracesPath === "string" ? summary.reuseTracesPath : undefined;
    if (!reuseTracesPath) break;
    const traces = await readJsonl(reuseTracesPath);
    maps.push(new Map(traces.map((row) => [String(row.case_id ?? ""), row])));
    summaryPath = path.join(path.dirname(reuseTracesPath), "summary.json");
  }
  return maps;
}

function findSnapshotPath(caseId: string, maps: Array<Map<string, JsonObject>>): string | undefined {
  for (const map of maps) {
    const build = asObject(map.get(caseId)?.structured_memory_build);
    const snapshotPath = build?.snapshotPath;
    if (typeof snapshotPath === "string" && snapshotPath) return snapshotPath;
  }
  return undefined;
}

function summarizeRows(
  run: string,
  rows: RecallRow[],
  k: number,
  missingSnapshots: number,
  unmappedMemories: number,
): JsonObject {
  const totalGold = rows.reduce((sum, row) => sum + row.gold_turn_ids.length, 0);
  const coveredGold = rows.reduce((sum, row) => sum + row.covered_gold_turn_ids.length, 0);
  const retrievedMemories = rows.reduce((sum, row) => sum + row.retrieved_memory_count, 0);
  const mappedMemories = rows.reduce((sum, row) => sum + row.mapped_memory_count, 0);
  return {
    run,
    metric: `official_source_id_recall_at_${k}`,
    k,
    total: rows.length,
    macroRecallAt10: mean(rows.map((row) => row.recall_at_10)),
    microRecallAt10: totalGold > 0 ? coveredGold / totalGold : 0,
    hitRateAt10: rows.length > 0 ? rows.filter((row) => row.hit_at_10).length / rows.length : 0,
    totalGoldTurns: totalGold,
    coveredGoldTurns: coveredGold,
    meanRetrievedMemoryCount: rows.length > 0 ? retrievedMemories / rows.length : 0,
    mappedMemoryRate: retrievedMemories > 0 ? mappedMemories / retrievedMemories : 0,
    missingSnapshots,
    unmappedMemories,
  };
}

function summarizeCombined(summaries: JsonObject[], k: number): JsonObject {
  const total = sumNumbers(summaries, "total");
  const totalGold = sumNumbers(summaries, "totalGoldTurns");
  const coveredGold = sumNumbers(summaries, "coveredGoldTurns");
  return {
    metric: `official_source_id_recall_at_${k}`,
    k,
    runs: summaries,
    aggregate: {
      total,
      weightedMacroRecallAt10: total > 0
        ? summaries.reduce((sum, row) => sum + Number(row.macroRecallAt10 ?? 0) * Number(row.total ?? 0), 0) / total
        : 0,
      microRecallAt10: totalGold > 0 ? coveredGold / totalGold : 0,
      totalGoldTurns: totalGold,
      coveredGoldTurns: coveredGold,
    },
  };
}

function collectIntegerIds(value: unknown): Set<number> {
  const result = new Set<number>();
  const visit = (item: unknown): void => {
    if (typeof item === "number" && Number.isInteger(item)) result.add(item);
    else if (Array.isArray(item)) item.forEach(visit);
    else if (item && typeof item === "object") Object.values(item as JsonObject).forEach(visit);
  };
  visit(value);
  return result;
}

function sourceTurnNumericId(value: string): number | undefined {
  const match = value.match(/^[^:]+:(\d+)/u);
  return match?.[1] === undefined ? undefined : Number(match[1]);
}

function asObject(value: unknown): JsonObject | undefined {
  return value && typeof value === "object" && !Array.isArray(value) ? value as JsonObject : undefined;
}

function asObjects(value: unknown): JsonObject[] {
  return Array.isArray(value) ? value.filter((item): item is JsonObject => Boolean(asObject(item))) : [];
}

function asStrings(value: unknown): string[] {
  return Array.isArray(value) ? value.map(String).filter(Boolean) : [];
}

function uniqueStrings(values: string[]): string[] {
  return [...new Set(values.map((value) => value.trim()).filter(Boolean))];
}

function normalizeText(value: string): string {
  return value.toLowerCase().normalize("NFKC").replace(/[^\p{L}\p{N}]+/gu, " ").trim();
}

function mean(values: number[]): number {
  return values.length > 0 ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;
}

function sumNumbers(rows: JsonObject[], key: string): number {
  return rows.reduce((sum, row) => sum + Number(row[key] ?? 0), 0);
}

function formatRate(value: unknown): string {
  return `${(Number(value ?? 0) * 100).toFixed(2)}%`;
}

async function readJson(filePath: string): Promise<JsonObject> {
  return JSON.parse(await readFile(filePath, "utf8")) as JsonObject;
}

async function readJsonl(filePath: string): Promise<JsonObject[]> {
  return (await readFile(filePath, "utf8"))
    .split(/\r?\n/u)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => JSON.parse(line) as JsonObject);
}

async function writeJsonl(filePath: string, rows: RecallRow[]): Promise<void> {
  await writeFile(filePath, `${rows.map((row) => JSON.stringify(row)).join("\n")}\n`, "utf8");
}

function requiredString(value: unknown, label: string): string {
  if (typeof value !== "string" || !value) throw new Error(`Missing ${label}`);
  return value;
}

function parseArgs(argv: string[]): Args {
  const runDirs: string[] = [];
  let outputDir = "";
  let k = 10;
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index]!;
    if (arg === "--run-dir") runDirs.push(argv[++index] ?? "");
    else if (arg.startsWith("--run-dir=")) runDirs.push(arg.slice("--run-dir=".length));
    else if (arg === "--output-dir") outputDir = argv[++index] ?? "";
    else if (arg.startsWith("--output-dir=")) outputDir = arg.slice("--output-dir=".length);
    else if (arg === "--k") k = Number(argv[++index]);
    else if (arg.startsWith("--k=")) k = Number(arg.slice("--k=".length));
  }
  if (runDirs.length === 0 || !outputDir) {
    throw new Error("Required: one or more --run-dir values and --output-dir");
  }
  if (!Number.isInteger(k) || k <= 0) throw new Error("--k must be a positive integer");
  return { runDirs: runDirs.filter(Boolean), outputDir: path.resolve(outputDir), k };
}

await main();
