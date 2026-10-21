import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { getEncoding } from "js-tiktoken";
import {
  buildStructuredMemoryStates, createStructuredStateKey,
  executeStructuredMemoryQueryPlan, inferStructuredMemoryQueryPlan,
  readStructuredMemorySnapshot, retrieveHybridStructuredMemoryStates,
  type StructuredMemoryFact, type StructuredMemoryState,
} from "../src/context/memory/structuredFacts/index.js";

export const variants = ["unconditional", "condition_text", "key_only_removed", "full"] as const;
export type Variant = typeof variants[number];

export function projectFacts(facts: StructuredMemoryFact[], variant: Variant): StructuredMemoryFact[] {
  return facts.map((fact) => {
    const condition = variant === "full" || variant === "key_only_removed"
      ? { ...fact.condition }
      : { subject: fact.condition.subject, attribute: fact.condition.attribute, scope: "long_term" as const };
    return {
      ...fact, condition,
      stateKey: variant === "full" ? createStructuredStateKey(condition)
        : JSON.stringify([condition.subject, condition.attribute]),
    };
  });
}

export function hasAnswer(text: string, answer: string): boolean {
  const norm = (s: string) => s.normalize("NFKC").toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();
  const target = norm(answer);
  return target.length > 0 && (` ${norm(text)} `).includes(` ${target} `);
}

export function renderState(state: StructuredMemoryState, facts: Map<string, StructuredMemoryFact>, variant: Variant): string {
  const active = new Set(state.activeSourceFactIds ?? state.sourceFactIds);
  const evidence = state.history.filter((h) => h.effective !== false).slice(-1).map((h) => h.evidence);
  const conditions = [...new Set(state.sourceFactIds.filter((id) => active.has(id)).map((id) => {
    const c = facts.get(id)?.condition;
    return c ? `${c.scope}:${c.context ?? ""}` : "";
  }).filter(Boolean))];
  return JSON.stringify({
    subject: state.condition.subject, attribute: state.condition.attribute,
    value: state.value, status: state.status,
    ...(variant === "condition_text" ? { condition_text: conditions.join("; ") } : {}),
    ...(variant === "full" || variant === "key_only_removed" ? {
      scope: state.condition.scope, context: state.condition.context,
    } : {}),
    evidence,
  });
}

type Row = { group: string; case_id: string; session: string; variant: Variant;
  condition_collision: boolean; states: number; conflicts: number; updates: number;
  current_value_hit: boolean; candidate_hit: boolean; injected_hit: boolean;
  executor_answer_hit: boolean; tokens: number; context: string; fact_hash: string };
const hash = (s: string) => createHash("sha256").update(s).digest("hex");
async function jsonl<T>(p: string): Promise<T[]> {
  return (await readFile(p, "utf8")).split(/\r?\n/).filter((s) => s.trim()).map((s) => JSON.parse(s));
}
function summarize(rows: Row[]) {
  const avg = (key: keyof Row) => rows.length ? rows.reduce((s, r) => s + Number(r[key]), 0) / rows.length : null;
  return { n: rows.length, current_value_hit: avg("current_value_hit"), candidate_hit: avg("candidate_hit"),
    injected_hit: avg("injected_hit"), executor_answer_hit: avg("executor_answer_hit"),
    mean_tokens: avg("tokens"), mean_states: avg("states"), mean_conflicts: avg("conflicts"), mean_updates: avg("updates") };
}

function pairedInterval(pairs: Array<{session: string; delta: number}>) {
  const clusters = new Map<string, {sum: number; n: number}>();
  for (const p of pairs) {
    const c = clusters.get(p.session) ?? {sum: 0, n: 0};
    c.sum += p.delta; c.n++; clusters.set(p.session, c);
  }
  const blocks = [...clusters.values()];
  if (!blocks.length) throw Error("No paired samples");
  let seed = 20260908;
  const random = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
  const draws: number[] = [];
  for (let b = 0; b < 10000; b++) {
    let sum = 0, n = 0;
    for (let i = 0; i < blocks.length; i++) { const c = blocks[Math.floor(random()*blocks.length)]!; sum += c.sum; n += c.n; }
    draws.push(sum/n);
  }
  draws.sort((a,b) => a-b);
  return {unit: "group/session", clusters: blocks.length, draws: 10000, seed: 20260908,
    percentile95: [draws[249], draws[9749]]};
}

async function main() {
  const args = process.argv.slice(2);
  const option = (key: string, fallback: string) => args.includes(key) ? args[args.indexOf(key) + 1]! : fallback;
  const root = path.resolve(option("--root", ".."));
  const output = path.resolve(option("--output", "../experimental_results/2026-09-08_condition_identity"));
  const limit = Number(option("--limit-per-group", "0"));
  const budget = Number(option("--token-budget", "1024"));
  const topK = Number(option("--top-k", "10"));
  if (![limit, budget, topK].every(Number.isInteger) || limit < 0 || budget < 1 || topK < 1) throw Error("Invalid budget/limit");
  const encoder = getEncoding("cl100k_base");
  const runs = path.join(root, "long_memory_benchmark_runs");
  const specs = [
    ...["ps_fm", "ps_rm", "os_fm", "os_rm"].map((g) => [`s1_${g}`, `subdataset1_${g}`]),
    ...["ps_fm", "ps_rm", "os_fm", "os_rm"].map((g) => [`s2_${g}`, `subdataset2_${g}`]),
  ];
  await mkdir(output, { recursive: true });
  const rows: Row[] = [];
  const manifest: object[] = [];
  for (const [group, dataset] of specs) {
    const casesPath = path.join(root, `long_memory_benchmark_data_membench_paper_${dataset}`, "long_memory_cases.sample.jsonl");
    const tracesPath = path.join(runs, "membench_ablation_full_qwen_8groups_20260715_current", group!, "traces.jsonl");
    const allCases = await jsonl<{case_id: string; question: string; answer: string; choices?: Record<string, string>}>(casesPath);
    const cases = limit ? allCases.slice(0, limit) : allCases;
    const traces = new Map((await jsonl<{case_id: string; session_id: string; pilot_home: string}>(tracesPath)).map((t) => [t.case_id, t]));
    manifest.push({group, casesPath, tracesPath, casesHash: hash(await readFile(casesPath, "utf8")), n: cases.length});
    const groupRows: Row[] = [];
    for (const [i, c] of cases.entries()) {
      const trace = traces.get(c.case_id);
      if (!trace) throw Error(`Missing trace: ${c.case_id}`);
      const snapshot = await readStructuredMemorySnapshot({pilotHome: trace.pilot_home, projectRoot: path.join(root, "PilotDeck"), sessionId: trace.session_id});
      if (!snapshot) throw Error(`Missing snapshot: ${c.case_id}`);
      const facts = snapshot.facts;
      const factMap = new Map(facts.map((f) => [f.factId, f]));
      const keys = new Map<string, Set<string>>();
      for (const f of facts) {
        const k = JSON.stringify([f.condition.subject, f.condition.attribute]);
        const set = keys.get(k) ?? new Set<string>();
        set.add(JSON.stringify([f.condition.scope, f.condition.context ?? ""])); keys.set(k, set);
      }
      const collision = [...keys.values()].some((s) => s.size > 1);
      const plan = inferStructuredMemoryQueryPlan({question: c.question, choices: c.choices});
      for (const variant of variants) {
        // Every arm rebuilds from the same facts using the same controller.
        const states = buildStructuredMemoryStates(projectFacts(facts, variant));
        const candidates = retrieveHybridStructuredMemoryStates(states, plan, 40);
        const execution = executeStructuredMemoryQueryPlan({states, plan, choices: c.choices});
        const used = new Set(execution?.usedStateKeys ?? []);
        const selected = [...states.filter((s) => used.has(s.stateKey)), ...candidates.map((r) => r.state).filter((s) => !used.has(s.stateKey))].slice(0, topK);
        const contextBefore = [execution?.answer ? `Executor: ${execution.answer}` : "", ...selected.map((s) => renderState(s, factMap, variant))].filter(Boolean).join("\n");
        const tokens = encoder.encode(contextBefore);
        const context = encoder.decode(tokens.slice(0, budget));
        groupRows.push({group: group!, case_id: c.case_id, session: `${group}:${trace.session_id}`, variant,
          condition_collision: collision, states: states.length, conflicts: states.filter((s) => s.status === "conflicted").length,
          updates: states.reduce((n,s) => n + (s.transitions ?? []).filter((t) => t.operation === "update").length, 0),
          current_value_hit: states.some((s) => hasAnswer(s.value, c.answer)),
          candidate_hit: candidates.some((r) => hasAnswer(renderState(r.state, factMap, variant), c.answer)),
          injected_hit: hasAnswer(context, c.answer), executor_answer_hit: hasAnswer(execution?.answer ?? "", c.answer),
          tokens: Math.min(tokens.length, budget), context, fact_hash: hash(JSON.stringify(facts))});
      }
      if ((i + 1) % 10 === 0 || i + 1 === cases.length) console.log(`[condition-identity] ${group} ${i + 1}/${cases.length}`);
    }
    await writeFile(path.join(output, `${group}.rows.jsonl`), groupRows.map((r) => JSON.stringify(r)).join("\n") + "\n");
    rows.push(...groupRows);
  }
  const summaries = Object.fromEntries(variants.map((v) => [v, {
    all: summarize(rows.filter((r) => r.variant === v)),
    conditionCollision: summarize(rows.filter((r) => r.variant === v && r.condition_collision)),
    byGroup: Object.fromEntries(specs.map(([g]) => [g, summarize(rows.filter((r) => r.variant === v && r.group === g))])),
  }]));
  const contrasts = variants.filter((v) => v !== "full").map((v) => {
    const baseline = new Map(rows.filter((r) => r.variant === v).map((r) => [`${r.group}:${r.case_id}`,r]));
    let wins = 0, losses = 0, n = 0;
    const pairs: Array<{session: string; delta: number}> = [];
    for (const r of rows.filter((r) => r.variant === "full")) {
      const b = baseline.get(`${r.group}:${r.case_id}`)!;
      if (r.fact_hash !== b.fact_hash) throw Error("Mismatched input facts");
      wins += Number(r.injected_hit && !b.injected_hit); losses += Number(!r.injected_hit && b.injected_hit); n++;
      pairs.push({session: r.session, delta: Number(r.injected_hit) - Number(b.injected_hit)});
    }
    return {baseline: v, n, wins, losses, delta: (wins - losses) / n, bootstrap: pairedInterval(pairs)};
  });
  await writeFile(path.join(output, "summary.json"), JSON.stringify({createdAt: new Date().toISOString(),
    metric: "offline_normalized_answer_coverage_not_final_QA_accuracy", tokenizer: "cl100k_base", tokenBudget: budget,
    scriptHash: hash(await readFile(new URL(import.meta.url), "utf8")),
    topK, candidateK: 40, modelCalls: 0, limitPerGroup: limit, manifest, summaries, contrasts}, null, 2) + "\n");
  const pct = (v: number | null) => v === null ? "N/A" : `${(100*v).toFixed(2)}%`;
  const table = variants.map((v) => {const a = summaries[v]!.all; return `| ${v} | ${a.n} | ${pct(a.current_value_hit)} | ${pct(a.injected_hit)} | ${pct(summaries[v]!.conditionCollision.injected_hit)} | ${a.mean_tokens?.toFixed(1)} |`;}).join("\n");
  await writeFile(path.join(output, "report.md"), `# Condition identity controlled experiment\n\nOffline replay; no answer model. Fixed extracted facts, planner, hybrid retriever, controller algorithm, evidence policy, candidate K=40, injection K=${topK}, ${budget} cl100k_base tokens. This tokenizer measures a common experimental budget, not Qwen-native token usage.\n\n| Variant | N | Current-value coverage | Actual injection coverage | Collision-case injection coverage | Mean tokens |\n|---|---:|---:|---:|---:|---:|\n${table}\n\nOnly full versus key_only_removed isolates state identity while preserving structured conditions. The other arms also remove executable condition access. Scope/context may remain in original evidence in every arm. All arms rebuild states; stored full snapshots are not reused as one arm. Values in history are not counted as current values. Answer coverage uses one-way normalized whole-token containment; it is neither semantic correctness nor final-answer accuracy. Collision cases contain at least one subject/attribute with multiple scope/context identities; this does not guarantee the question targets that collision.\n\nResults and paired wins/losses: summary.json. Per-question rendered contexts and input fact hashes: *.rows.jsonl.\n`);
  console.log(JSON.stringify({output, summaries, contrasts}, null, 2));
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  main().catch((e) => { console.error(e); process.exitCode = 1; });
}
