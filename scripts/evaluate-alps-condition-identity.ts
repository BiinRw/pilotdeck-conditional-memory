import { createHash } from "node:crypto";
import { mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { getEncoding } from "js-tiktoken";
import { projectFacts, renderState, variants } from "./evaluate-condition-identity.js";
import {
  buildStructuredMemoryStates, createStructuredStateKey, inferStructuredMemoryQueryPlan,
  executeStructuredMemoryQueryPlan, retrieveHybridStructuredMemoryStates,
  type StructuredMemoryFact,
} from "../src/context/memory/structuredFacts/index.js";

type ObjectRow = Record<string, any>;
const hash = (s: string) => createHash("sha256").update(s).digest("hex");
const normalize = (s: string) => s.normalize("NFKC").toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();
const tokens = (s: string) => new Set(normalize(s).split(/\s+/).filter(Boolean));
export function tokenRecall(text: string, target: string): number {
  const expected = tokens(target), actual = tokens(text);
  return expected.size ? [...expected].filter(t => actual.has(t)).length / expected.size : 0;
}
const bestRecall = (values: string[], target: string) => Math.max(0, ...values.map(v => tokenRecall(v, target)));
const mean = (xs: number[]) => xs.length ? xs.reduce((a,b) => a+b, 0) / xs.length : null;
const objects = (x: unknown): ObjectRow[] => Array.isArray(x) ? x.filter(v => v && typeof v === "object") : [];

// Use the pre-filter, per-window facts; never manufacture a subject or condition from gold.
export function adaptFacts(trace: ObjectRow, session: string): StructuredMemoryFact[] {
  const windows = objects(trace.memoryReplay?.conditionalSeed?.turnExtractions);
  if (!windows.length) throw Error(`No saved extraction windows: ${session}`);
  return windows.flatMap((window, wi) => objects(window.facts).map((f, fi) => {
    if (typeof f.value !== "string" || !f.value.trim() || typeof f.dimension !== "string") {
      throw Error(`Malformed frozen fact: ${session}/${wi}/${fi}`);
    }
    const scope = ["long_term", "session", "task_local"].includes(f.memory_scope) ? f.memory_scope : "long_term";
    const condition = {
      subject: "user", attribute: f.dimension, scope,
      ...(f.condition ? {context: typeof f.condition === "string" ? f.condition : JSON.stringify(f.condition)} : {}),
    };
    const kind = f.memory_class === "preference" ? "preference" : f.source_kind === "user_goal" ? "goal"
      : f.source_kind === "user_constraint" ? "constraint" : "fact";
    return {
      factId: `${session}:${wi}:${fi}`, kind, condition, value: f.value,
      canonicalValue: normalize(f.value), evidence: String(f.source_text ?? ""),
      sourceTurnId: String(window.turnIndex ?? wi), sourceRole: "user", confidence: Number(f.score ?? 0.75),
      createdAt: new Date(wi * 100000 + fi).toISOString(), stateKey: createStructuredStateKey(condition),
    } as StructuredMemoryFact;
  }));
}

export function rankCandidates(query: string, candidates: ObjectRow[], stateValues: string[]) {
  return candidates.map((c, index) => ({index, value: String(c.value ?? ""), id: c.memory_id,
    score: 0.68 * tokenRecall(query, String(c.value ?? ""))
      + 0.32 * bestRecall(stateValues, String(c.value ?? "")),
  })).sort((a,b) => b.score-a.score || a.index-b.index);
}

function bootstrap(deltas: number[]) {
  let seed = 20260908;
  const draws: number[] = [];
  for (let b = 0; b < 10000; b++) {
    let sum = 0;
    for (let i = 0; i < deltas.length; i++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      sum += deltas[Math.floor(seed / 4294967296 * deltas.length)]!;
    }
    draws.push(sum/deltas.length);
  }
  draws.sort((a,b) => a-b);
  return {unit: "session", n: deltas.length, draws: 10000, seed: 20260908, delta: mean(deltas), ci95: [draws[249], draws[9749]]};
}

async function main() {
  const args = process.argv.slice(2);
  const option = (key: string, fallback: string) => args.includes(key) ? args[args.indexOf(key)+1]! : fallback;
  const root = path.resolve(option("--root", ".."));
  const source = path.resolve(option("--source", path.join(root, "AlpsBench/runs/manual/pilotdeck_gpt41mini_common100_interval5_broad_task123_20260714")));
  const dataset = path.join(root, "AlpsBench/benchmark_data/dev_common100");
  const output = path.resolve(option("--output", path.join(root, "experimental_results/2026-09-08_alps_condition_identity")));
  const limit = Number(option("--limit", "100")), topK = Number(option("--top-k", "10")), budget = Number(option("--token-budget", "1024"));
  if (![limit, topK, budget].every(n => Number.isInteger(n) && n > 0)) throw Error("Invalid numeric argument");
  const manifest: ObjectRow[] = [];
  async function readRows(name: string) {
    const filename = path.join(dataset, name), raw = await readFile(filename, "utf8");
    manifest.push({filename, sha256: hash(raw)});
    return raw.split(/\r?\n/).filter(s => s.trim()).map(s => JSON.parse(s) as ObjectRow);
  }
  const queries = (await readRows("task3/d100/model_input.jsonl")).slice(0, limit);
  const task1Gold = new Map((await readRows("task1/reference_output.jsonl")).map(r => [r.session_id, r]));
  const task3Gold = new Map((await readRows("task3/d100/reference_output.jsonl")).map(r => [r.session_id, r]));
  const traceDir = path.join(source, "task1/traces"), files = await readdir(traceDir);
  const encoder = getEncoding("cl100k_base"), rows: ObjectRow[] = [];
  await mkdir(output, {recursive: true});
  for (const [index, queryRow] of queries.entries()) {
    const session = queryRow.session_id;
    const matches = files.filter(f => f.startsWith(`${session}__`) && f.endsWith(".trace.json"));
    if (matches.length !== 1 || !task1Gold.has(session) || !task3Gold.has(session)) throw Error(`Unpaired session: ${session}`);
    const filename = path.join(traceDir, matches[0]!), raw = await readFile(filename, "utf8");
    manifest.push({session, filename, sha256: hash(raw)});
    const facts = adaptFacts(JSON.parse(raw), session), factMap = new Map(facts.map(f => [f.factId, f]));
    const goldValues = objects(task1Gold.get(session)!.gold.memory_items).map(g => String(g.value));
    const target = String(task3Gold.get(session)!.gold.selected_memory.value);
    const query = String(queryRow.input.query);
    const candidates = objects(queryRow.input.candidate_memories);
    if (!goldValues.length || !candidates.length || !query || !target) throw Error(`Incomplete case: ${session}`);
    const groups = new Map<string, StructuredMemoryFact[]>();
    for (const f of facts) {
      const key = JSON.stringify([f.condition.subject, f.condition.attribute]);
      groups.set(key, [...(groups.get(key) ?? []), f]);
    }
    const collisions = [...groups.values()].filter(fs => new Set(fs.map(f => JSON.stringify([f.condition.scope, f.condition.context]))).size > 1
      && new Set(fs.map(f => f.canonicalValue)).size > 1);
    const plan = inferStructuredMemoryQueryPlan({question: query});
    for (const variant of variants) {
      const states = buildStructuredMemoryStates(projectFacts(facts, variant));
      const retrieved = retrieveHybridStructuredMemoryStates(states, plan, 40);
      const execution = executeStructuredMemoryQueryPlan({states, plan});
      const used = new Set(execution?.usedStateKeys ?? []);
      const selected = [...states.filter(s => used.has(s.stateKey)), ...retrieved.map(r => r.state).filter(s => !used.has(s.stateKey))].slice(0, topK);
      const contextBefore = [execution?.answer ? `Executor: ${execution.answer}` : "", ...selected.map(s => renderState(s, factMap, variant))].filter(Boolean).join("\n");
      const encoded = encoder.encode(contextBefore), context = encoder.decode(encoded.slice(0,budget));
      const ranking = rankCandidates(query, candidates, selected.map(s => s.value));
      const targetRank = ranking.findIndex(c => normalize(c.value) === normalize(target));
      const current = states.map(s => s.value);
      rows.push({session, variant, fact_hash: hash(JSON.stringify(facts)), fact_count: facts.length,
        condition_collision: collisions.length > 0, collision_groups: collisions.length, state_count: states.length,
        conflicts: states.filter(s => s.status === "conflicted").length,
        task1_raw_token_recall: mean(goldValues.map(g => bestRecall(facts.map(f => f.value), g))),
        task1_state_token_recall: mean(goldValues.map(g => bestRecall(current, g))),
        task3_raw_token_recall: bestRecall(facts.map(f => f.value), target),
        task3_state_token_recall: bestRecall(current, target),
        task3_retrieved_token_recall: bestRecall(selected.map(s => s.value), target),
        task3_context_token_recall: tokenRecall(context, target),
        candidate_top1: targetRank === 0, candidate_top24: targetRank >= 0 && targetRank < 24,
        candidate_mrr: targetRank < 0 ? 0 : 1/(targetRank+1), target_present_in_candidates: targetRank >= 0,
        tokens: Math.min(encoded.length,budget), plan, context, ranking,
        selected_keys: selected.map(s => s.stateKey), states, gold_target: target,
      });
    }
    console.log(`[alps-condition-identity] ${index+1}/${queries.length} ${session} facts=${facts.length} collision_groups=${collisions.length}`);
  }
  const metrics = ["task1_raw_token_recall", "task1_state_token_recall", "task3_raw_token_recall", "task3_state_token_recall",
    "task3_retrieved_token_recall", "task3_context_token_recall", "candidate_top1", "candidate_top24", "candidate_mrr", "state_count", "conflicts", "tokens"];
  const summarize = (rs: ObjectRow[]) => ({n: rs.length, ...Object.fromEntries(metrics.map(m => [m, mean(rs.map(r => Number(r[m])))]))});
  const summaries = Object.fromEntries(variants.map(v => [v, {all: summarize(rows.filter(r => r.variant === v)),
    collision: summarize(rows.filter(r => r.variant === v && r.condition_collision))}]));
  const contrasts = variants.filter(v => v !== "full").map(v => {
    const bs = new Map(rows.filter(r => r.variant === v).map(r => [r.session,r]));
    const full = rows.filter(r => r.variant === "full");
    for (const r of full) if (r.fact_hash !== bs.get(r.session)!.fact_hash) throw Error("Unequal frozen facts");
    return {baseline: v, metrics: Object.fromEntries(["task1_state_token_recall", "task3_context_token_recall", "candidate_top1"].map(m => [m,
      bootstrap(full.map(r => Number(r[m])-Number(bs.get(r.session)![m])))]))};
  });
  const summary = {createdAt: new Date().toISOString(), source, dataset, n: queries.length, modelCalls: 0,
    topK, candidateK: 40, shortlistK: 24, tokenBudget: budget, tokenizer: "cl100k_base",
    protocol: "Frozen raw Alps facts adapted to the same structured-state controller used in the MemBench identity experiment; NOT historical native conditional lifecycle replay or final model accuracy.",
    task2: "Not evaluated: saved event diagnostics omit conditions; update accuracy cannot be reconstructed faithfully.",
    summaries, contrasts, manifest, scriptHash: hash(await readFile(new URL(import.meta.url), "utf8"))};
  await writeFile(path.join(output,"rows.jsonl"), rows.map(r => JSON.stringify(r)).join("\n")+"\n");
  await writeFile(path.join(output,"summary.json"), JSON.stringify(summary,null,2)+"\n");
  const table = variants.map(v => {const a = summaries[v]!.all as ObjectRow; return `| ${v} | ${a.n} | ${ (a.task1_state_token_recall*100).toFixed(2)} | ${(a.task3_state_token_recall*100).toFixed(2)} | ${(a.task3_context_token_recall*100).toFixed(2)} | ${(a.candidate_top1*100).toFixed(2)} |`;}).join("\n");
  await writeFile(path.join(output,"report.md"), `# AlpsBench condition identity comparison\n\n${queries.length} paired dev_common100 sessions; frozen GPT-4.1-mini extraction, interval 5. No new LLM calls.\n\n| Variant | N | Task1 state token recall (%) | Task3 state token recall (%) | Task3 context token recall (%) | Program candidate top1 (%) |\n|---|---:|---:|---:|---:|---:|\n${table}\n\nToken recall is unique normalized target-token coverage, not semantic recall, official AlpsBench F1, or final answer accuracy. State recall uses the best single current value; context recall uses the whole budgeted context and includes evidence. Candidate top1 uses normalized value equality, not non-unique memory IDs. Candidate ranking is a fixed lexical proxy (0.68 query + 0.32 selected-state support), not the previous final LLM selector.\n\nAll arms use the same generic structured-state adapter/controller, planner, retriever, executor and evidence policy. This is a representation transfer experiment, not a rerun of the native Alps conditional lifecycle. Subject defaults to user because the stored extraction schema has no independent subject; dimensions are preserved, not reinterpreted. Broad dimensions can collide without denoting a single-valued attribute. Synthetic timestamps preserve extraction-window order, not real temporal validity. No gold or Task2 reference memories enter state construction.\n\nTask2 is not scored because saved update events lack complete conditions. Cases with multiple conditions and values are reported separately but are not manually verified exception/update cases. This experiment alone cannot prove correct local exception selection or durable updates. Condition text appears in the text-only renderer, but is not re-parsed into executable fields. Original value/evidence text is unchanged in every arm. Only full versus key_only_removed holds structured condition availability fixed.\n\nBudget: top ${topK}, candidate 40, ${budget} cl100k_base tokens. Paired session bootstrap: 10,000, seed 20260908. Full per-session states, contexts and candidate ranks are in rows.jsonl; source hashes and contrasts in summary.json.\n`);
  console.log(`[complete] ${output}`);
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  main().catch(e => {console.error(e); process.exitCode = 1;});
}
