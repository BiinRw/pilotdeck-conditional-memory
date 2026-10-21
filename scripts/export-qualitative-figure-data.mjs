import { mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import path from "node:path";

const projectRoot = path.resolve(import.meta.dirname, "../..");
const pilotDeckRoot = path.join(projectRoot, "PilotDeck");
const outputRoot = path.join(pilotDeckRoot, "docs", "qualitative_figure_data_2026-10-10");

const membenchRun = path.join(
  projectRoot,
  "long_memory_benchmark_runs/membench_ablation_full_qwen_8groups_20260715_current",
);
const locomoRun = path.join(
  projectRoot,
  "long_memory_benchmark_runs/locomo_state_v2_state_evidence_fallback_finalqa_qwen_20260828",
);
const locomoSnapshotRoot = path.join(
  projectRoot,
  "long_memory_benchmark_runs/locomo_state_v2_qwen_offline_20260827/snapshots",
);
const alpsRun = path.join(
  projectRoot,
  "AlpsBench/runs/manual/pilotdeck_gpt41mini_common100_interval5_broad_task123_20260714",
);

const membenchGroups = {
  s1_ps_fm: "long_memory_benchmark_data_membench_paper_subdataset1_ps_fm/long_memory_cases.sample.jsonl",
  s1_ps_rm: "long_memory_benchmark_data_membench_paper_subdataset1_ps_rm/long_memory_cases.sample.jsonl",
  s1_os_fm: "long_memory_benchmark_data_membench_paper_subdataset1_os_fm/long_memory_cases.sample.jsonl",
  s1_os_rm: "long_memory_benchmark_data_membench_paper_subdataset1_os_rm/long_memory_cases.sample.jsonl",
  s2_ps_fm: "long_memory_benchmark_data_membench_paper_subdataset2_ps_fm/long_memory_cases.sample.jsonl",
  s2_ps_rm: "long_memory_benchmark_data_membench_paper_subdataset2_ps_rm/long_memory_cases.sample.jsonl",
  s2_os_fm: "long_memory_benchmark_data_membench_paper_subdataset2_os_fm/long_memory_cases.sample.jsonl",
  s2_os_rm: "long_memory_benchmark_data_membench_paper_subdataset2_os_rm/long_memory_cases.sample.jsonl",
};

function parseJsonLines(text) {
  return text.split(/\r?\n/u).filter(Boolean).map((line) => JSON.parse(line));
}

async function readJson(file) {
  return JSON.parse(await readFile(file, "utf8"));
}

async function readJsonl(file) {
  return parseJsonLines(await readFile(file, "utf8"));
}

async function walkFiles(root, predicate = () => true) {
  const result = [];
  async function visit(current) {
    for (const entry of await readdir(current, { withFileTypes: true })) {
      const file = path.join(current, entry.name);
      if (entry.isDirectory()) await visit(file);
      else if (predicate(file)) result.push(file);
    }
  }
  await visit(root);
  return result;
}

function lexicalTokens(text) {
  return String(text ?? "").match(/[\p{L}\p{N}_]+|[^\s\p{L}\p{N}_]/gu) ?? [];
}

function textStats(text) {
  const value = String(text ?? "");
  return {
    characters: value.length,
    lexical_tokens: lexicalTokens(value).length,
  };
}

function flattenTurns(sessions = []) {
  return sessions.flatMap((session) => (session.turns ?? []).map((turn, index) => ({
    session_id: session.session_id,
    turn_index: index,
    turn_id: turn.source_id ?? `${session.session_id}:${index}`,
    role: turn.speaker ?? turn.role ?? "unknown",
    timestamp: turn.timestamp ?? session.timestamp ?? null,
    content: turn.content ?? turn.text ?? "",
    has_answer: Boolean(turn.has_answer),
    ...textStats(turn.content ?? turn.text ?? ""),
  })));
}

function compactStateText(state) {
  const condition = state.condition ?? {};
  const context = condition.context ? ` | context=${condition.context}` : "";
  return `${condition.subject ?? "unknown"}.${condition.attribute ?? "unknown"} | scope=${condition.scope ?? "unknown"}${context} -> ${state.value ?? ""}`;
}

function operationCounts(states) {
  const counts = { create: 0, reinforce: 0, update: 0, exception: 0, conflict: 0 };
  for (const state of states) {
    for (const transition of state.transitions ?? []) {
      if (transition.operation in counts) counts[transition.operation] += 1;
    }
  }
  return counts;
}

function memoryDisposition(fact, state) {
  if (!state) return "unmapped_fact";
  if (state.status === "pending") return "pending";
  const history = [...(state.history ?? [])].reverse().find((item) =>
    item.sourceTurnId === fact.sourceTurnId && item.canonicalValue === fact.canonicalValue);
  if (history?.operation === "exception") return "local_exception";
  if (history?.operation === "reinforce") return "reinforcement";
  if (history?.operation === "conflict") return "conflict_candidate";
  if (history?.effective === false) return "previous_value";
  if (state.status === "conflicted") return "conflict_candidate";
  return "current_value";
}

function evidenceLinks(turns, facts, states) {
  const byTurn = new Map(turns.map((turn) => [turn.turn_id, turn]));
  const stateByFact = new Map();
  for (const state of states) {
    for (const factId of state.sourceFactIds ?? []) stateByFact.set(factId, state);
  }
  return facts.map((fact) => {
    const declaredTurn = byTurn.get(fact.sourceTurnId);
    const evidence = String(fact.evidence ?? "");
    const fallbackTurn = declaredTurn ?? turns.find((candidate) =>
      candidate.content.toLocaleLowerCase().includes(evidence.toLocaleLowerCase()));
    const content = fallbackTurn?.content ?? "";
    const exactStart = content.toLocaleLowerCase().indexOf(String(fact.evidence ?? "").toLocaleLowerCase());
    const state = stateByFact.get(fact.factId) ?? states.find((candidate) => candidate.stateKey === fact.stateKey);
    return {
      fact_id: fact.factId,
      declared_source_turn_id: fact.sourceTurnId,
      source_turn_id: fallbackTurn?.turn_id ?? fact.sourceTurnId,
      state_key: state?.stateKey ?? fact.stateKey,
      kind: fact.kind,
      subject: fact.condition?.subject ?? "",
      attribute: fact.condition?.attribute ?? "",
      scope: fact.condition?.scope ?? "",
      context: fact.condition?.context ?? "",
      value: fact.value,
      evidence: fact.evidence,
      exact_span_found: exactStart >= 0,
      evidence_start: exactStart >= 0 ? exactStart : null,
      evidence_end: exactStart >= 0 ? exactStart + String(fact.evidence ?? "").length : null,
      disposition: memoryDisposition(fact, state),
    };
  });
}

function caseMetrics(rawTurns, facts, states, memoryContext) {
  const rawText = rawTurns.map((turn) => turn.content).join("\n");
  const compactState = states.map(compactStateText).join("\n");
  const evidenceText = facts.map((fact) => fact.evidence ?? "").join("\n");
  const raw = textStats(rawText);
  const compact = textStats(compactState);
  const injected = textStats(memoryContext);
  const evidence = textStats(evidenceText);
  return {
    raw_history: raw,
    extracted_evidence: evidence,
    compact_state_view: compact,
    injected_memory_context: injected,
    compact_state_character_reduction: raw.characters > 0
      ? Number((1 - compact.characters / raw.characters).toFixed(6))
      : null,
    injection_character_reduction: raw.characters > 0
      ? Number((1 - injected.characters / raw.characters).toFixed(6))
      : null,
    fact_count: facts.length,
    state_count: states.length,
    status_counts: Object.fromEntries(["active", "pending", "conflicted"].map((status) => [
      status,
      states.filter((state) => state.status === status).length,
    ])),
    transition_counts: operationCounts(states),
  };
}

function csv(rows) {
  if (rows.length === 0) return "";
  const columns = [...new Set(rows.flatMap((row) => Object.keys(row)))];
  const escape = (value) => {
    const text = value === null || value === undefined
      ? ""
      : typeof value === "object" ? JSON.stringify(value) : String(value);
    return /[",\n\r]/u.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
  };
  return `${columns.map(escape).join(",")}\n${rows.map((row) => columns.map((column) => escape(row[column])).join(",")).join("\n")}\n`;
}

async function findSnapshotForSession(pilotHome, sessionId) {
  const root = path.join(pilotHome, "structured-memory");
  const files = await walkFiles(root, (file) => file.endsWith("states.json"));
  for (const file of files) {
    const snapshot = await readJson(file);
    if (snapshot.sessionId === sessionId) return { file, snapshot };
  }
  return undefined;
}

function retrievalRowsFromTrace(trace) {
  return (trace.memory_context?.selectedMemories ?? []).map((item, index) => ({
    rank: index + 1,
    state_key: item.id,
    title: item.title,
    score: item.score,
    reasons: item.reasons ?? [],
    source: item.source,
  }));
}

async function loadMembenchCases() {
  const rows = [];
  for (const [group, relativeData] of Object.entries(membenchGroups)) {
    const traces = await readJsonl(path.join(membenchRun, group, "traces.jsonl"));
    const sourceCases = new Map((await readJsonl(path.join(projectRoot, relativeData))).map((item) => [item.case_id, item]));
    for (const trace of traces) {
      rows.push({ group, trace, source: sourceCases.get(trace.case_id) });
    }
  }
  rows.sort((a, b) => a.trace.case_id.localeCompare(b.trace.case_id));

  const selectors = [
    {
      label: "complex_executor_success",
      find: (row) => row.group === "s1_ps_fm"
        && row.trace.prediction?.value_correct
        && /(aggregative|comparative|conditional|post_processing)/u.test(row.trace.prediction?.question_type ?? "")
        && row.trace.memory_context?.structured?.executor?.answer,
    },
    {
      label: "state_update_success",
      find: (row) => row.group === "s1_ps_fm"
        && row.trace.prediction?.value_correct
        && /knowledge_update/u.test(row.trace.prediction?.question_type ?? ""),
    },
    {
      label: "retrieval_bottleneck_failure",
      find: (row) => row.trace.prediction?.structured_gold_in_state === true
        && row.trace.prediction?.structured_gold_in_retrieved === false,
    },
  ];

  const selected = [];
  for (const selector of selectors) {
    const candidates = rows.filter(selector.find);
    let chosen;
    for (const candidate of candidates) {
      const located = await findSnapshotForSession(candidate.trace.pilot_home, candidate.trace.session_id);
      if (!located) continue;
      if (selector.label === "state_update_success") {
        const hasEvolution = located.snapshot.states.some((state) =>
          (state.transitions ?? []).some((transition) => ["update", "exception", "conflict"].includes(transition.operation)));
        if (!hasEvolution) continue;
      }
      chosen = { ...candidate, located };
      break;
    }
    if (!chosen) continue;
    const turns = flattenTurns(chosen.source?.sessions ?? []);
    const facts = chosen.located.snapshot.facts ?? [];
    const states = chosen.located.snapshot.states ?? [];
    const context = chosen.trace.memory_context?.context ?? "";
    selected.push({
      dataset: "MemBench",
      selection_label: selector.label,
      case_id: chosen.trace.case_id,
      group: chosen.group,
      source_run: path.relative(projectRoot, membenchRun),
      source_snapshot: path.relative(projectRoot, chosen.located.file),
      question: chosen.source?.question,
      question_type: chosen.trace.prediction?.question_type,
      gold_answer: chosen.source?.answer,
      gold_choice: chosen.source?.gold_choice,
      prediction: chosen.trace.prediction,
      raw_turns: turns,
      facts,
      states,
      evidence_links: evidenceLinks(turns, facts, states),
      query_plan: chosen.trace.memory_context?.structured?.queryPlan ?? null,
      query_planner: chosen.trace.memory_context?.structured?.queryPlanner ?? null,
      executor: chosen.trace.memory_context?.structured?.executor ?? null,
      retrieval: retrievalRowsFromTrace(chosen.trace),
      memory_context: context,
      metrics: caseMetrics(turns, facts, states, context),
    });
  }
  return selected;
}

function approximateTokenF1(answer, hypothesis) {
  const left = lexicalTokens(String(answer ?? "").toLocaleLowerCase());
  const right = lexicalTokens(String(hypothesis ?? "").toLocaleLowerCase());
  if (left.length === 0 || right.length === 0) return left.length === right.length ? 1 : 0;
  const counts = new Map();
  for (const token of left) counts.set(token, (counts.get(token) ?? 0) + 1);
  let overlap = 0;
  for (const token of right) {
    const count = counts.get(token) ?? 0;
    if (count > 0) {
      overlap += 1;
      counts.set(token, count - 1);
    }
  }
  const precision = overlap / right.length;
  const recall = overlap / left.length;
  return precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
}

async function loadLocomoCases() {
  const contexts = await readJsonl(path.join(locomoRun, "contexts.jsonl"));
  const predictions = new Map((await readJsonl(path.join(locomoRun, "predictions.jsonl"))).map((item) => [item.case_id, item]));
  const sourceCache = new Map();
  async function sourceFor(caseId) {
    const conversation = caseId.split(":")[0];
    if (!sourceCache.has(conversation)) {
      const file = path.join(projectRoot, `long_memory_benchmark_data_locomo_cpmem/${conversation}/long_memory_cases.sample.jsonl`);
      sourceCache.set(conversation, new Map((await readJsonl(file)).map((item) => [item.case_id, item])));
    }
    return sourceCache.get(conversation).get(caseId);
  }
  const joined = [];
  for (const context of contexts) {
    const prediction = predictions.get(context.case_id);
    if (!prediction) continue;
    joined.push({
      context,
      prediction,
      approxF1: approximateTokenF1(prediction.answer, prediction.hypothesis),
    });
  }
  joined.sort((a, b) => a.context.case_id.localeCompare(b.context.case_id));
  const selectors = [
    {
      label: "temporal_success",
      find: (row) => String(row.context.question_type) === "2" && row.context.retrieval_answer_hit && row.approxF1 >= 0.5,
    },
    {
      label: "multi_hop_success",
      find: (row) => String(row.context.question_type) === "3" && row.context.retrieval_answer_hit && row.approxF1 >= 0.5,
    },
    {
      label: "retrieval_bottleneck_failure",
      find: (row) => !["5", "adversarial"].includes(String(row.context.question_type))
        && !row.context.retrieval_answer_hit && row.approxF1 < 0.2,
    },
  ];
  const selected = [];
  for (const selector of selectors) {
    const chosen = joined.find(selector.find);
    if (!chosen) continue;
    const source = await sourceFor(chosen.context.case_id);
    const conversation = chosen.context.case_id.split(":")[0];
    const snapshotFile = path.join(locomoSnapshotRoot, `${conversation}.json`);
    const snapshot = await readJson(snapshotFile);
    const facts = [...(snapshot.sourceFacts ?? []), ...(snapshot.derivedFacts ?? [])];
    const states = snapshot.states ?? [];
    const turns = flattenTurns(source.sessions ?? []);
    selected.push({
      dataset: "LoCoMo",
      selection_label: selector.label,
      case_id: chosen.context.case_id,
      conversation_id: conversation,
      source_run: path.relative(projectRoot, locomoRun),
      source_snapshot: path.relative(projectRoot, snapshotFile),
      question: chosen.context.question,
      question_type: chosen.context.question_type,
      gold_answer: source.answer,
      gold_evidence_ids: source.evidence,
      prediction: chosen.prediction,
      selection_only_approx_token_f1: Number(chosen.approxF1.toFixed(6)),
      raw_turns: turns,
      facts,
      states,
      evidence_links: evidenceLinks(turns, facts, states),
      retrieval: (chosen.context.retrieved_item_ids ?? []).map((id, index) => ({ rank: index + 1, state_key: id })),
      retrieved_evidence_ids: chosen.context.retrieved_evidence_ids ?? [],
      retrieval_answer_hit: chosen.context.retrieval_answer_hit,
      retrieval_evidence_recall: chosen.context.retrieval_evidence_recall,
      memory_context: chosen.context.memory_context,
      reported_input_tokens: chosen.context.input_tokens,
      metrics: caseMetrics(turns, facts, states, chosen.context.memory_context),
    });
  }
  return selected;
}

function alpsMemoryItemsAsStates(items) {
  return items.map((item) => ({
    stateKey: item.memory_id,
    kind: item.memory_class === "preference" ? "preference" : "fact",
    condition: {
      subject: "user",
      attribute: item.dimension ?? item.label_suggestion ?? "memory",
      scope: item.memory_scope ?? item.time_scope ?? "long_term",
      ...(item.condition && item.condition !== "general" ? { context: item.condition } : {}),
    },
    value: item.value,
    canonicalValue: item.value,
    status: "active",
    confidence: item.confidence ?? item.score ?? 0,
    evidenceCount: 1,
    sourceFactIds: [item.memory_id],
    activeSourceFactIds: [item.memory_id],
    lastSeenAt: item.updated_at ?? "",
    transitions: [],
    history: [{
      value: item.value,
      canonicalValue: item.value,
      evidence: typeof item.evidence === "string" ? item.evidence : item.evidence?.text ?? "",
      sourceTurnId: typeof item.evidence === "object" ? String(item.evidence?.utterance_index ?? item.memory_id) : item.memory_id,
      confidence: item.confidence ?? item.score ?? 0,
      createdAt: item.updated_at ?? "",
      operation: "create",
      effective: true,
    }],
  }));
}

async function loadAlpsCases() {
  const scoreRows = await readJsonl(path.join(alpsRun, "task1/eval_soft030/scores.soft.jsonl"));
  const scores = new Map(scoreRows.map((item) => [item.benchmark_id, item]));
  const traceFiles = await walkFiles(path.join(alpsRun, "task1/traces"), (file) => file.endsWith(".trace.json"));
  const traces = [];
  for (const file of traceFiles) {
    const trace = await readJson(file);
    traces.push({ file, trace, score: scores.get(trace.benchmark_id) });
  }
  traces.sort((a, b) => a.trace.benchmark_id.localeCompare(b.trace.benchmark_id));
  const high = [...traces].filter((row) => row.score).sort((a, b) => b.score.f1 - a.score.f1 || a.trace.benchmark_id.localeCompare(b.trace.benchmark_id))[0];
  const low = [...traces].filter((row) => row.score).sort((a, b) => a.score.f1 - b.score.f1 || a.trace.benchmark_id.localeCompare(b.trace.benchmark_id))[0];
  const diagnostics = await readJsonl(path.join(alpsRun, "task23/diagnostics.jsonl"));
  const updateDiagnostic = diagnostics.find((row) => (row.state_transitions ?? []).some((item) => item.operation === "update"))
    ?? diagnostics.find((row) => (row.state_transitions ?? []).length > 0);
  const updateTrace = updateDiagnostic
    ? traces.find((row) => row.trace.row?.session_id === updateDiagnostic.session_id || row.trace.sessionKey?.includes(updateDiagnostic.session_id))
    : undefined;

  const selections = [
    { label: "high_coverage_extraction", row: high },
    { label: "low_coverage_extraction", row: low },
    { label: "state_update_case", row: updateTrace, diagnostic: updateDiagnostic },
  ].filter((item) => item.row);

  return selections.map(({ label, row, diagnostic }) => {
    const dialogue = row.trace.row?.input?.dialogue ?? [];
    const turns = dialogue.map((turn, index) => ({
      session_id: row.trace.row?.session_id,
      turn_index: index,
      turn_id: `${row.trace.row?.session_id}:${index}`,
      role: turn.role ?? "unknown",
      timestamp: turn.timestamp ?? null,
      content: turn.text ?? turn.content ?? "",
      ...textStats(turn.text ?? turn.content ?? ""),
    }));
    const candidates = row.trace.predictionDiagnostics?.candidateItems ?? [];
    const finalItems = row.trace.predictionDiagnostics?.finalItems ?? row.trace.prediction?.memory_items ?? [];
    const states = alpsMemoryItemsAsStates(candidates);
    const facts = candidates.map((item, index) => ({
      factId: item.memory_id ?? `candidate_${index + 1}`,
      kind: item.memory_class === "preference" ? "preference" : "fact",
      condition: states[index].condition,
      value: item.value,
      canonicalValue: item.value,
      evidence: typeof item.evidence === "string" ? item.evidence : item.evidence?.text ?? "",
      sourceTurnId: typeof item.evidence === "object"
        ? `${row.trace.row?.session_id}:${item.evidence?.utterance_index ?? index}`
        : item.memory_id ?? `candidate_${index + 1}`,
      sourceRole: "user",
      confidence: item.confidence ?? item.score ?? 0,
      createdAt: item.updated_at ?? "",
      stateKey: item.memory_id ?? `candidate_${index + 1}`,
    }));
    const selectedIds = new Set(finalItems.map((item) => item.memory_id));
    const context = finalItems.map((item, index) => `${index + 1}. ${item.condition ?? "general"} -> ${item.value}`).join("\n");
    const links = evidenceLinks(turns, facts, states).map((link) => ({
      ...link,
      disposition: selectedIds.has(link.fact_id) ? "selected_for_injection" : "candidate_not_injected",
    }));
    return {
      dataset: "AlpsBench",
      selection_label: label,
      case_id: row.trace.benchmark_id,
      source_run: path.relative(projectRoot, alpsRun),
      source_trace: path.relative(projectRoot, row.file),
      task: diagnostic ? "task1_to_task2" : "task1",
      evaluation: row.score ?? null,
      raw_turns: turns,
      facts,
      states,
      candidate_items: candidates,
      selected_items: finalItems,
      excluded_items: candidates.filter((item) => !selectedIds.has(item.memory_id)),
      state_update_diagnostic: diagnostic ?? null,
      evidence_links: links,
      memory_context: context,
      metrics: caseMetrics(turns, facts, states, context),
    };
  });
}

function transitionRows(cases) {
  return cases.flatMap((item) => {
    const stateRows = item.states.flatMap((state) => (state.transitions ?? []).map((transition, index) => ({
      dataset: item.dataset,
      selection_label: item.selection_label,
      case_id: item.case_id,
      transition_source: "structured_state",
      state_key: state.stateKey,
      subject: state.condition?.subject,
      attribute: state.condition?.attribute,
      scope: state.condition?.scope,
      context: state.condition?.context,
      state_status: state.status,
      transition_index: index,
      operation: transition.operation,
      from_value: transition.fromValue,
      to_value: transition.toValue,
      evidence: transition.evidence,
      source_turn_id: transition.sourceTurnId,
      created_at: transition.createdAt,
      reason: transition.reason,
    })));
    const diagnosticRows = (item.state_update_diagnostic?.state_transitions ?? []).map((transition, index) => ({
      dataset: item.dataset,
      selection_label: item.selection_label,
      case_id: item.case_id,
      transition_source: "task2_diagnostic",
      state_key: transition.state_id,
      transition_index: index,
      operation: transition.operation,
      to_value: transition.value,
      reason: transition.reason,
      replaced_state_ids: transition.replaced_state_ids ?? [],
    }));
    return [...stateRows, ...diagnosticRows];
  });
}

function retrievalRows(cases) {
  return cases.flatMap((item) => (item.retrieval ?? []).map((row) => ({
    dataset: item.dataset,
    selection_label: item.selection_label,
    case_id: item.case_id,
    rank: row.rank,
    state_key: row.state_key,
    title: row.title,
    score: row.score,
    source: row.source,
    reasons: row.reasons,
  })));
}

function evidenceRows(cases) {
  return cases.flatMap((item) => item.evidence_links.map((row) => ({
    dataset: item.dataset,
    selection_label: item.selection_label,
    case_id: item.case_id,
    ...row,
  })));
}

function compressionRows(cases) {
  return cases.map((item) => ({
    dataset: item.dataset,
    selection_label: item.selection_label,
    case_id: item.case_id,
    question_type: item.question_type,
    raw_history_characters: item.metrics.raw_history.characters,
    raw_history_lexical_tokens: item.metrics.raw_history.lexical_tokens,
    evidence_characters: item.metrics.extracted_evidence.characters,
    compact_state_characters: item.metrics.compact_state_view.characters,
    injected_context_characters: item.metrics.injected_memory_context.characters,
    compact_state_character_reduction: item.metrics.compact_state_character_reduction,
    injection_character_reduction: item.metrics.injection_character_reduction,
    fact_count: item.metrics.fact_count,
    state_count: item.metrics.state_count,
    active_states: item.metrics.status_counts.active,
    pending_states: item.metrics.status_counts.pending,
    conflicted_states: item.metrics.status_counts.conflicted,
    create_transitions: item.metrics.transition_counts.create,
    reinforce_transitions: item.metrics.transition_counts.reinforce,
    update_transitions: item.metrics.transition_counts.update,
    exception_transitions: item.metrics.transition_counts.exception,
    conflict_transitions: item.metrics.transition_counts.conflict,
    reported_model_input_tokens: item.reported_input_tokens,
  }));
}

function flowRows(cases) {
  return cases.flatMap((item) => {
    const disposition = {};
    for (const link of item.evidence_links) disposition[link.disposition] = (disposition[link.disposition] ?? 0) + 1;
    return Object.entries(disposition).map(([target, value]) => ({
      dataset: item.dataset,
      selection_label: item.selection_label,
      case_id: item.case_id,
      source: "extracted_facts",
      target,
      value,
      unit: "fact_count",
    }));
  });
}

async function main() {
  await mkdir(outputRoot, { recursive: true });
  const cases = [
    ...(await loadMembenchCases()),
    ...(await loadLocomoCases()),
    ...(await loadAlpsCases()),
  ];
  await writeFile(path.join(outputRoot, "qualitative_cases.jsonl"), `${cases.map((item) => JSON.stringify(item)).join("\n")}\n`);
  await writeFile(path.join(outputRoot, "compression_summary.csv"), csv(compressionRows(cases)));
  await writeFile(path.join(outputRoot, "information_flow_edges.csv"), csv(flowRows(cases)));
  await writeFile(path.join(outputRoot, "state_transitions.csv"), csv(transitionRows(cases)));
  await writeFile(path.join(outputRoot, "retrieval_paths.csv"), csv(retrievalRows(cases)));
  await writeFile(path.join(outputRoot, "evidence_links.csv"), csv(evidenceRows(cases)));
  await writeFile(path.join(outputRoot, "manifest.json"), `${JSON.stringify({
    generated_at: new Date().toISOString(),
    selection_policy: {
      MemBench: ["first sorted Subdataset-1 PS-FM complex executor success", "first sorted Subdataset-1 PS-FM state-update success with an evolving state", "first sorted gold-in-state retrieval miss"],
      LoCoMo: ["first sorted temporal hit with approximate token F1 >= 0.5", "first sorted multi-hop hit with approximate token F1 >= 0.5", "first sorted non-adversarial retrieval miss with approximate token F1 < 0.2"],
      AlpsBench: ["highest Task-1 soft F1", "lowest Task-1 soft F1", "first Task-2 diagnostic containing an update transition"],
    },
    cautions: [
      "lexical_tokens are deterministic display tokens, not model tokenizer tokens",
      "selection_only_approx_token_f1 is used only to select LoCoMo examples and is not a reported benchmark metric",
      "not represented raw text is not automatically classified as irrelevant noise",
      "AlpsBench candidate items are adapted into a common state-shaped view for visualization; the original candidate_items and selected_items are retained",
    ],
    cases: cases.map((item) => ({ dataset: item.dataset, selection_label: item.selection_label, case_id: item.case_id })),
  }, null, 2)}\n`);
  process.stdout.write(`wrote ${cases.length} qualitative cases to ${outputRoot}\n`);
}

await main();
