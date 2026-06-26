import { readFile } from "node:fs/promises";
import type { Gateway, GatewayEvent, GatewayMode } from "../../src/gateway/index.js";

export type BenchmarkTurnExpectation = {
  equals?: string;
  includes?: string[];
};

export type BenchmarkTurnSpec = {
  id: string;
  message: string;
  sessionId?: string;
  mode?: GatewayMode;
  maxTurns?: number;
  expectation?: BenchmarkTurnExpectation;
};

export type BenchmarkCaseSpec = {
  id: string;
  projectKey: string;
  channelKey?: string;
  sharedSessionId?: string;
  turns: BenchmarkTurnSpec[];
};

export type BenchmarkSuiteSpec = {
  name: string;
  cases: BenchmarkCaseSpec[];
};

export type BenchmarkTurnResult = {
  id: string;
  sessionId: string;
  assistantText: string;
  thinkingText: string;
  finishReason?: string;
  usage?: Record<string, unknown>;
  events: GatewayEvent[];
};

export type BenchmarkCaseResult = {
  id: string;
  turns: BenchmarkTurnResult[];
};

export type BenchmarkSuiteResult = {
  name: string;
  cases: BenchmarkCaseResult[];
};

export async function loadBenchmarkSuite(path: string): Promise<BenchmarkSuiteSpec> {
  const raw = await readFile(path, "utf8");
  return JSON.parse(raw) as BenchmarkSuiteSpec;
}

export async function runBenchmarkSuite(
  gateway: Gateway,
  suite: BenchmarkSuiteSpec,
): Promise<BenchmarkSuiteResult> {
  const caseResults: BenchmarkCaseResult[] = [];

  for (const benchmarkCase of suite.cases) {
    const turns: BenchmarkTurnResult[] = [];
    let sharedSessionId = benchmarkCase.sharedSessionId;

    for (const turn of benchmarkCase.turns) {
      const sessionId = turn.sessionId || sharedSessionId || `${benchmarkCase.id}:${turn.id}`;
      const result = await runGatewayTurn(gateway, {
        sessionId,
        channelKey: benchmarkCase.channelKey ?? "test",
        projectKey: benchmarkCase.projectKey,
        message: turn.message,
        mode: turn.mode,
        maxTurns: turn.maxTurns,
      });
      if (!sharedSessionId && !turn.sessionId) {
        sharedSessionId = result.sessionId;
      }
      assertTurnExpectation(result, turn.expectation);
      turns.push({
        id: turn.id,
        ...result,
      });
    }

    caseResults.push({
      id: benchmarkCase.id,
      turns,
    });
  }

  return {
    name: suite.name,
    cases: caseResults,
  };
}

type RunGatewayTurnInput = {
  sessionId: string;
  channelKey: string;
  projectKey: string;
  message: string;
  mode?: GatewayMode;
  maxTurns?: number;
};

async function runGatewayTurn(
  gateway: Gateway,
  input: RunGatewayTurnInput,
): Promise<Omit<BenchmarkTurnResult, "id">> {
  const assistantChunks: string[] = [];
  const thinkingChunks: string[] = [];
  const events: GatewayEvent[] = [];
  let finishReason: string | undefined;
  let usage: Record<string, unknown> | undefined;

  for await (const event of gateway.submitTurn({
    sessionKey: input.sessionId,
    channelKey: input.channelKey,
    projectKey: input.projectKey,
    message: input.message,
    ...(input.mode ? { mode: input.mode } : {}),
    ...(typeof input.maxTurns === "number" ? { maxTurns: input.maxTurns } : {}),
  })) {
    events.push(event);
    if (event.type === "assistant_text_delta") {
      assistantChunks.push(event.text);
    } else if (event.type === "assistant_thinking_delta") {
      thinkingChunks.push(event.text);
    } else if (event.type === "turn_completed") {
      finishReason = event.finishReason;
      usage = event.usage as Record<string, unknown>;
    }
  }

  return {
    sessionId: input.sessionId,
    assistantText: assistantChunks.join(""),
    thinkingText: thinkingChunks.join(""),
    finishReason,
    usage,
    events,
  };
}

function assertTurnExpectation(
  result: Omit<BenchmarkTurnResult, "id">,
  expectation?: BenchmarkTurnExpectation,
): void {
  if (!expectation) return;
  if (typeof expectation.equals === "string" && result.assistantText !== expectation.equals) {
    throw new Error(
      `Assistant text mismatch.\nExpected: ${expectation.equals}\nActual: ${result.assistantText}`,
    );
  }
  for (const fragment of expectation.includes ?? []) {
    if (!result.assistantText.includes(fragment)) {
      throw new Error(
        `Assistant text missing expected fragment.\nExpected fragment: ${fragment}\nActual: ${result.assistantText}`,
      );
    }
  }
}
