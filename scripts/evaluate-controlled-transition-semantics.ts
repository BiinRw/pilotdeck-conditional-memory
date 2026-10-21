import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import {
  buildStructuredMemoryStates,
  executeStructuredMemoryQueryPlan,
  inferStructuredMemoryQueryPlan,
  type StructuredMemoryFact,
  type StructuredMemoryScope,
} from "../src/context/index.js";

type Check = {
  name: string;
  passed: boolean;
  observed: unknown;
  expected: string;
};

function fact(input: {
  id: string;
  value: string;
  evidence: string;
  createdAt: string;
  kind?: StructuredMemoryFact["kind"];
  subject?: string;
  attribute?: string;
  scope?: StructuredMemoryScope;
  context?: string;
}): StructuredMemoryFact {
  const subject = input.subject ?? "user";
  const attribute = input.attribute ?? "response_style";
  const scope = input.scope ?? "long_term";
  const context = input.context ?? "technical_explanation";
  return {
    factId: input.id,
    kind: input.kind ?? "preference",
    condition: { subject, attribute, scope, ...(context ? { context } : {}) },
    value: input.value,
    canonicalValue: input.value.toLowerCase().replace(/[^a-z0-9]+/gu, "_").replace(/^_|_$/gu, ""),
    evidence: input.evidence,
    sourceTurnId: input.id,
    sourceRole: "user",
    confidence: 0.9,
    createdAt: input.createdAt,
    stateKey: `${subject}::${attribute}::${scope}${context ? `::${context}` : ""}`,
  };
}

async function main(): Promise<void> {
  const output = path.resolve(process.argv[2] ?? "../experimental_results/2026-09-04_controlled_transition_semantics/summary.json");
  const checks: Check[] = [];

  const durable = buildStructuredMemoryStates([
    fact({ id: "d1", kind: "fact", attribute: "location", context: "", value: "Paris", evidence: "I live in Paris.", createdAt: "2026-01-01T00:00:00Z" }),
    fact({ id: "d2", kind: "fact", attribute: "location", context: "", value: "Berlin", evidence: "I live in Berlin.", createdAt: "2026-02-01T00:00:00Z" }),
  ])[0]!;
  checks.push({
    name: "durable_update",
    passed: durable.value === "Berlin" && durable.previousValues?.some((item) => item.value === "Paris") === true,
    observed: { current: durable.value, previous: durable.previousValues?.map((item) => item.value), status: durable.status },
    expected: "new value active and old value retained as previous",
  });

  const exception = buildStructuredMemoryStates([
    fact({ id: "e1", value: "detailed", evidence: "I prefer detailed explanations.", createdAt: "2026-01-01T00:00:00Z" }),
    fact({ id: "e2", value: "concise", evidence: "Today, keep this explanation concise.", createdAt: "2026-01-02T00:00:00Z" }),
  ])[0]!;
  const exceptionRecorded = exception.transitions?.at(-1)?.operation === "exception";
  const localExceptionPlan = inferStructuredMemoryQueryPlan({
    question: "What response style should the user use for technical explanations today?",
  });
  const localExceptionExecution = executeStructuredMemoryQueryPlan({ states: [exception], plan: localExceptionPlan });
  const restoredDefaultPlan = inferStructuredMemoryQueryPlan({
    question: "What response style should the user normally use for technical explanations?",
  });
  const restoredDefaultExecution = executeStructuredMemoryQueryPlan({ states: [exception], plan: restoredDefaultPlan });
  checks.push({
    name: "local_exception_detection",
    passed: exceptionRecorded,
    observed: { transition: exception.transitions?.at(-1), current: exception.value },
    expected: "local evidence classified as exception",
  });
  checks.push({
    name: "local_exception_override",
    passed: localExceptionExecution?.answer === "concise",
    observed: { plan: localExceptionPlan, answer: localExceptionExecution?.answer ?? null },
    expected: "local exception remains an effective state under its local condition",
  });
  checks.push({
    name: "global_restore_after_exception",
    passed: restoredDefaultExecution?.answer === "detailed" && exception.status === "active",
    observed: { plan: restoredDefaultPlan, answer: restoredDefaultExecution?.answer ?? null, status: exception.status },
    expected: "global default remains active outside the local condition",
  });

  const conflict = buildStructuredMemoryStates([
    fact({ id: "c1", value: "detailed", evidence: "I prefer detailed explanations.", createdAt: "2026-01-01T00:00:00Z" }),
    fact({ id: "c2", value: "concise", evidence: "Concise explanations work well for me.", createdAt: "2026-01-02T00:00:00Z" }),
  ])[0]!;
  checks.push({
    name: "unresolved_conflict_detection",
    passed: conflict.status === "conflicted" && conflict.transitions?.at(-1)?.operation === "conflict",
    observed: { status: conflict.status, transition: conflict.transitions?.at(-1)?.operation, activeFacts: conflict.activeSourceFactIds },
    expected: "distinct preference values without an update cue produce conflicted state",
  });

  const resolved = buildStructuredMemoryStates([
    fact({ id: "r1", value: "detailed", evidence: "I prefer detailed explanations.", createdAt: "2026-01-01T00:00:00Z" }),
    fact({ id: "r2", value: "concise", evidence: "Concise explanations work well for me.", createdAt: "2026-01-02T00:00:00Z" }),
    fact({ id: "r3", value: "structured", evidence: "Actually, from now on use structured explanations.", createdAt: "2026-01-03T00:00:00Z" }),
  ])[0]!;
  checks.push({
    name: "later_evidence_resolves_conflict",
    passed: resolved.status === "active" && resolved.value === "structured" && resolved.activeSourceFactIds?.length === 1,
    observed: { status: resolved.status, current: resolved.value, activeFacts: resolved.activeSourceFactIds, transitions: resolved.transitions?.map((item) => item.operation) },
    expected: "explicit later update resolves conflict to one active value",
  });

  const scoped = buildStructuredMemoryStates([
    fact({ id: "s1", value: "detailed", evidence: "Normally use detailed explanations.", createdAt: "2026-01-01T00:00:00Z" }),
    fact({ id: "s2", context: "mobile_session", scope: "session", value: "concise", evidence: "On mobile, keep explanations concise.", createdAt: "2026-01-02T00:00:00Z" }),
  ]);
  checks.push({
    name: "condition_identity_separates_default_and_exception",
    passed: scoped.length === 2 && scoped.every((state) => state.status === "active"),
    observed: scoped.map((state) => ({ stateKey: state.stateKey, value: state.value, status: state.status })),
    expected: "different condition identity creates independently active states",
  });

  const historicalPlan = inferStructuredMemoryQueryPlan({ question: "Where did the user live before moving to Berlin?" });
  const historicalExecution = executeStructuredMemoryQueryPlan({ states: [durable], plan: historicalPlan });
  checks.push({
    name: "historical_version_selection",
    passed: historicalExecution?.answer === "Paris",
    observed: { plan: historicalPlan, answer: historicalExecution?.answer ?? null, previousValues: durable.previousValues },
    expected: "historical query selects the value valid before the latest update",
  });

  const passed = checks.filter((check) => check.passed).length;
  const summary = {
    metric: "controlled_state_transition_semantics",
    cases: checks.length,
    passed,
    pass_rate: passed / checks.length,
    checks,
    note: "Deterministic controller/executor checks; no language-model calls.",
  };
  await mkdir(path.dirname(output), { recursive: true });
  await writeFile(output, `${JSON.stringify(summary, null, 2)}\n`, "utf8");
  process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
}

main().catch((error) => {
  process.stderr.write(`${error instanceof Error ? error.stack ?? error.message : String(error)}\n`);
  process.exitCode = 1;
});
