import assert from "node:assert/strict";
import test from "node:test";
import {
  StructuredMemoryVectorRetriever,
  type StructuredMemoryEmbeddingProvider,
} from "../../src/context/memory/StructuredMemoryVectorRetriever.js";
import {
  inferStructuredMemoryQueryPlan,
  renderStructuredQueryPlanContext,
  type StructuredMemoryState,
} from "../../src/context/memory/structuredFacts/index.js";

class SemanticFixtureEmbeddingProvider implements StructuredMemoryEmbeddingProvider {
  readonly id = "semantic-fixture";

  async embed(texts: string[]): Promise<number[][]> {
    return texts.map((text) => {
      const normalized = text.toLowerCase();
      if (/trekking|hiking|mountain|outdoor/u.test(normalized)) return [1, 0, 0];
      if (/cooking|recipe|kitchen/u.test(normalized)) return [0, 1, 0];
      if (/birthday|birth date/u.test(normalized)) return [0, 0, 1];
      return [0.1, 0.1, 0.1];
    });
  }
}

test("vector retrieval recalls a semantically related state without token overlap", async () => {
  const states = [
    state("outdoor", "hobby", "mountain hiking"),
    state("food", "hobby", "home cooking"),
  ];
  const plan = inferStructuredMemoryQueryPlan({ question: "What does the user enjoy when trekking?" });
  const retriever = new StructuredMemoryVectorRetriever({
    provider: new SemanticFixtureEmbeddingProvider(),
    minimumSimilarity: 0,
  });

  const results = await retriever.retrieve(states, plan, 2);

  assert.equal(results[0]?.state.stateKey, "outdoor");
  assert.match(results[0]?.reasons.join(" ") ?? "", /vector_similarity/u);
});

test("hybrid retrieval keeps exact structured matches ahead of vector-only candidates", async () => {
  const states = [
    state("birthday", "birthday", "June 11th", "nora_whitfield"),
    state("hiking", "hobby", "mountain hiking", "user"),
  ];
  const plan = inferStructuredMemoryQueryPlan({ question: "What is Nora Whitfield's birthday?" });
  const retriever = new StructuredMemoryVectorRetriever({
    provider: new SemanticFixtureEmbeddingProvider(),
    minimumSimilarity: 0,
  });

  const results = await retriever.retrieveHybrid(states, plan, 2);

  assert.equal(results[0]?.state.stateKey, "birthday");
  assert.match(results[0]?.reasons.join(" ") ?? "", /retrieval_channel:structured/u);
});

test("structured context can omit raw evidence while retaining the conditional state", () => {
  const memory = state("style", "answer_style", "direct and concise");
  memory.history[0]!.evidence = "The original private conversation evidence.";
  const plan = inferStructuredMemoryQueryPlan({ question: "How should you answer me?" });
  const context = renderStructuredQueryPlanContext(
    plan,
    [{ state: memory, score: 1, reasons: ["vector_similarity:0.9"] }],
    { includeEvidence: false },
  );

  assert.match(context, /direct and concise/u);
  assert.doesNotMatch(context, /private conversation evidence/u);
});

function state(
  stateKey: string,
  attribute: string,
  value: string,
  subject = "user",
): StructuredMemoryState {
  return {
    stateKey,
    kind: "fact",
    condition: {
      subject,
      attribute,
      context: "general",
      scope: "long_term",
    },
    value,
    canonicalValue: value.toLowerCase(),
    status: "active",
    confidence: 0.9,
    evidenceCount: 1,
    sourceFactIds: [`fact-${stateKey}`],
    activeSourceFactIds: [`fact-${stateKey}`],
    lastSeenAt: "2026-01-01T00:00:00.000Z",
    history: [{
      value,
      canonicalValue: value.toLowerCase(),
      evidence: value,
      sourceTurnId: `turn-${stateKey}`,
      sourceRole: "user",
      confidence: 0.9,
      createdAt: "2026-01-01T00:00:00.000Z",
      operation: "create",
      effective: true,
    }],
  };
}
