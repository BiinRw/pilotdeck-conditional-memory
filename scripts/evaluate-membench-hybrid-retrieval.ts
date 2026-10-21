import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import {
  buildStructuredMemoryStates,
  executeStructuredMemoryQueryPlan,
  inferStructuredMemoryQueryPlan,
  readStructuredMemorySnapshot,
  removeStructuredMemoryConditionalRepresentation,
  retrieveHybridStructuredMemoryStates,
  retrieveStructuredMemoryStatesForQueryPlan,
  structuredMemoryRetrievalBudget,
  type StructuredMemoryExecutionResult,
  type StructuredMemoryFact,
  type StructuredMemoryQueryOperation,
  type StructuredMemoryQueryPlan,
  type StructuredMemoryRetrievalResult,
  type StructuredMemoryState,
} from "../src/context/index.js";

type JsonObject = Record<string, unknown>;

type Args = {
  cases: string;
  traces: string;
  output: string;
  projectRoot: string;
  variant: "full" | "textual_conditional" | "conditional_no_evolution";
};

type CaseRow = {
  case_id: string;
  question: string;
  answer: string;
  choices?: Record<string, string>;
};

type TraceRow = {
  case_id: string;
  session_id: string;
  pilot_home: string;
};

type Aggregate = {
  total: number;
  snapshots: number;
  goldInState: number;
  baselineGoldRetrieved: number;
  baselineGeneralGoldRetrieved: number;
  hybridGoldCandidate: number;
  hybridGoldInjected: number;
  baselineCount: number;
  baselineGeneralCount: number;
  hybridCandidateCount: number;
  hybridInjectedCount: number;
};

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const cases = await readJsonl<CaseRow>(path.resolve(args.cases));
  const traces = await readJsonl<TraceRow>(path.resolve(args.traces));
  const traceById = new Map(traces.map((trace) => [trace.case_id, trace]));
  const rows: JsonObject[] = [];

  for (const benchmarkCase of cases) {
    const trace = traceById.get(benchmarkCase.case_id);
    if (!trace) continue;
    const snapshot = await readStructuredMemorySnapshot({
      pilotHome: trace.pilot_home,
      projectRoot: path.resolve(args.projectRoot),
      sessionId: trace.session_id,
    });
    if (!snapshot) continue;
    const states = statesForVariant(snapshot.facts, snapshot.states, args.variant);
    const plan = inferStructuredMemoryQueryPlan({
      question: benchmarkCase.question,
      choices: benchmarkCase.choices,
    });
    const baseline = retrieveStructuredMemoryStatesForQueryPlan(
      states,
      plan,
      plan.operation === "aggregate" ? 40 : 12,
      benchmarkCase.choices,
    );
    const baselineGeneral = retrieveStructuredMemoryStatesForQueryPlan(
      states,
      plan,
      plan.operation === "aggregate" ? 40 : 12,
    );
    const hybrid = retrieveHybridStructuredMemoryStates(
      states,
      plan,
      structuredMemoryRetrievalBudget(plan),
    );
    const execution = executeStructuredMemoryQueryPlan({
      states,
      plan,
      choices: benchmarkCase.choices,
    });
    const injected = selectInjectedStates(states, hybrid, execution, plan);
    rows.push({
      case_id: benchmarkCase.case_id,
      operation: plan.operation,
      variant: args.variant,
      gold_in_state: statesContainAnswer(states, benchmarkCase.answer),
      baseline_gold_retrieved: resultsContainAnswer(baseline, benchmarkCase.answer),
      baseline_general_gold_retrieved: resultsContainAnswer(baselineGeneral, benchmarkCase.answer),
      hybrid_gold_candidate: resultsContainAnswer(hybrid, benchmarkCase.answer),
      hybrid_gold_injected: resultsContainAnswer(injected, benchmarkCase.answer),
      baseline_count: baseline.length,
      baseline_general_count: baselineGeneral.length,
      hybrid_candidate_count: hybrid.length,
      hybrid_injected_count: injected.length,
      executor_answer_correct: execution ? valueMatchesAnswer(execution.answer, benchmarkCase.answer) : false,
    });
  }

  const summary = summarize(rows, cases.length, args.variant);
  const output = path.resolve(args.output);
  await mkdir(path.dirname(output), { recursive: true });
  await writeFile(output, `${JSON.stringify(summary, null, 2)}\n`, "utf8");
  await writeFile(
    output.replace(/\.json$/u, ".rows.jsonl"),
    `${rows.map((row) => JSON.stringify(row)).join("\n")}\n`,
    "utf8",
  );
  process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
}

function summarize(rows: JsonObject[], expectedRows: number, variant: Args["variant"]): JsonObject {
  const overall = aggregateRows(rows);
  const operations = [...new Set(rows.map((row) => String(row.operation ?? "unknown")))].sort();
  return {
    metric: "membench_hybrid_retrieval_replay",
    variant,
    expectedRows,
    evaluatedRows: rows.length,
    overall: renderAggregate(overall),
    byOperation: Object.fromEntries(operations.map((operation) => {
      return [operation, renderAggregate(aggregateRows(rows.filter((row) => row.operation === operation)))];
    })),
  };
}

function statesForVariant(
  facts: StructuredMemoryFact[],
  states: StructuredMemoryState[],
  variant: Args["variant"],
): StructuredMemoryState[] {
  if (variant === "full") return states;
  if (variant === "textual_conditional") {
    return buildStructuredMemoryStates(removeStructuredMemoryConditionalRepresentation(facts));
  }
  return facts.map((fact) => ({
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
}

function aggregateRows(rows: JsonObject[]): Aggregate {
  return rows.reduce<Aggregate>((acc, row) => {
    acc.total += 1;
    acc.snapshots += 1;
    acc.goldInState += row.gold_in_state ? 1 : 0;
    acc.baselineGoldRetrieved += row.baseline_gold_retrieved ? 1 : 0;
    acc.baselineGeneralGoldRetrieved += row.baseline_general_gold_retrieved ? 1 : 0;
    acc.hybridGoldCandidate += row.hybrid_gold_candidate ? 1 : 0;
    acc.hybridGoldInjected += row.hybrid_gold_injected ? 1 : 0;
    acc.baselineCount += Number(row.baseline_count ?? 0);
    acc.baselineGeneralCount += Number(row.baseline_general_count ?? 0);
    acc.hybridCandidateCount += Number(row.hybrid_candidate_count ?? 0);
    acc.hybridInjectedCount += Number(row.hybrid_injected_count ?? 0);
    return acc;
  }, {
    total: 0,
    snapshots: 0,
    goldInState: 0,
    baselineGoldRetrieved: 0,
    baselineGeneralGoldRetrieved: 0,
    hybridGoldCandidate: 0,
    hybridGoldInjected: 0,
    baselineCount: 0,
    baselineGeneralCount: 0,
    hybridCandidateCount: 0,
    hybridInjectedCount: 0,
  });
}

function renderAggregate(value: Aggregate): JsonObject {
  const denominator = Math.max(1, value.total);
  const stateDenominator = Math.max(1, value.goldInState);
  return {
    total: value.total,
    goldInState: value.goldInState,
    goldInStateRate: round(value.goldInState / denominator),
    baselineGoldRetrieved: value.baselineGoldRetrieved,
    baselineCoverage: round(value.baselineGoldRetrieved / denominator),
    baselineRecallGivenState: round(value.baselineGoldRetrieved / stateDenominator),
    baselineGeneralGoldRetrieved: value.baselineGeneralGoldRetrieved,
    baselineGeneralCoverage: round(value.baselineGeneralGoldRetrieved / denominator),
    baselineGeneralRecallGivenState: round(value.baselineGeneralGoldRetrieved / stateDenominator),
    hybridGoldCandidate: value.hybridGoldCandidate,
    hybridCandidateCoverage: round(value.hybridGoldCandidate / denominator),
    hybridCandidateRecallGivenState: round(value.hybridGoldCandidate / stateDenominator),
    hybridGoldInjected: value.hybridGoldInjected,
    hybridInjectionCoverage: round(value.hybridGoldInjected / denominator),
    hybridInjectionRecallGivenState: round(value.hybridGoldInjected / stateDenominator),
    meanBaselineCount: round(value.baselineCount / denominator),
    meanBaselineGeneralCount: round(value.baselineGeneralCount / denominator),
    meanHybridCandidateCount: round(value.hybridCandidateCount / denominator),
    meanHybridInjectedCount: round(value.hybridInjectedCount / denominator),
  };
}

function selectInjectedStates(
  states: StructuredMemoryState[],
  candidates: StructuredMemoryRetrievalResult[],
  execution: StructuredMemoryExecutionResult | undefined,
  plan: StructuredMemoryQueryPlan,
): StructuredMemoryRetrievalResult[] {
  const usedKeys = new Set(execution?.usedStateKeys ?? []);
  if (execution?.answer && usedKeys.size > 0) {
    const byKey = new Map(candidates.map((item) => [item.state.stateKey, item]));
    return states
      .filter((state) => usedKeys.has(state.stateKey))
      .map((state) => byKey.get(state.stateKey) ?? { state, score: 1_000, reasons: ["executor_evidence"] })
      .concat(candidates.filter((item) => !usedKeys.has(item.state.stateKey)))
      .slice(0, injectionBudget(plan.operation, true));
  }
  return candidates.slice(0, injectionBudget(plan.operation, false));
}

function injectionBudget(operation: StructuredMemoryQueryOperation, executed: boolean): number {
  if (operation === "direct_lookup") return executed ? 4 : 6;
  if (operation === "reverse_lookup") return executed ? 8 : 10;
  if (operation === "transform") return executed ? 4 : 6;
  if (operation === "compare") return executed ? 10 : 14;
  if (operation === "aggregate") return executed ? 12 : 20;
  if (operation === "recommendation") return executed ? 8 : 10;
  if (operation === "abstract") return 12;
  return 6;
}

function resultsContainAnswer(results: StructuredMemoryRetrievalResult[], answer: string): boolean {
  return statesContainAnswer(results.map((result) => result.state), answer);
}

function statesContainAnswer(states: StructuredMemoryState[], answer: string): boolean {
  return states.some((state) => valueMatchesAnswer(state.value, answer)
    || valueMatchesAnswer(state.canonicalValue, answer)
    || state.history.some((item) => valueMatchesAnswer(item.value, answer)
      || valueMatchesAnswer(item.canonicalValue, answer)
      || valueMatchesAnswer(item.evidence, answer)));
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

function normalize(value: string): string {
  return value.toLowerCase().normalize("NFKC").replace(/[^\p{L}\p{N}]+/gu, " ").trim();
}

function round(value: number): number {
  return Number(value.toFixed(6));
}

async function readJsonl<T>(input: string): Promise<T[]> {
  return (await readFile(input, "utf8"))
    .split(/\r?\n/u)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => JSON.parse(line) as T);
}

function parseArgs(argv: string[]): Args {
  const args: Partial<Args> = {
    projectRoot: "/home/wangbinrui/research_projects/agent_project/PilotDeck",
    variant: "full",
  };
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (arg === "--cases") args.cases = argv[++index];
    else if (arg.startsWith("--cases=")) args.cases = arg.slice("--cases=".length);
    else if (arg === "--traces") args.traces = argv[++index];
    else if (arg.startsWith("--traces=")) args.traces = arg.slice("--traces=".length);
    else if (arg === "--output") args.output = argv[++index];
    else if (arg.startsWith("--output=")) args.output = arg.slice("--output=".length);
    else if (arg === "--project-root") args.projectRoot = argv[++index];
    else if (arg.startsWith("--project-root=")) args.projectRoot = arg.slice("--project-root=".length);
    else if (arg === "--variant") args.variant = argv[++index] as Args["variant"];
    else if (arg.startsWith("--variant=")) args.variant = arg.slice("--variant=".length) as Args["variant"];
  }
  if (!args.cases || !args.traces || !args.output || !args.projectRoot) {
    throw new Error("Required: --cases <jsonl> --traces <jsonl> --output <json> [--project-root <path>]");
  }
  if (!args.variant || !new Set(["full", "textual_conditional", "conditional_no_evolution"]).has(args.variant)) {
    throw new Error("Invalid --variant; expected full, textual_conditional, or conditional_no_evolution");
  }
  return args as Args;
}

main().catch((error) => {
  process.stderr.write(`${error instanceof Error ? error.stack ?? error.message : String(error)}\n`);
  process.exitCode = 1;
});
