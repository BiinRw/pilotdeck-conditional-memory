import test from "node:test";
import assert from "node:assert/strict";
import {
  buildStructuredReflectiveEvidenceBundle,
  renderStructuredReflectiveEvidenceBundle,
  type StructuredMemoryFact,
  type StructuredMemoryQueryPlan,
} from "../../src/context/memory/structuredFacts/index.js";

test("reflective evidence uses source facts and includes affinity evidence near a domain anchor", () => {
  const bundle = buildStructuredReflectiveEvidenceBundle({
    facts: [
      fact({
        factId: "politics",
        sourceTurnId: "0:10",
        attribute: "hobby",
        value: "following elections",
        evidence: "I like following how elections develop.",
      }),
      fact({
        factId: "title",
        sourceTurnId: "0:216",
        attribute: "hobby",
        value: "The Hunt for Red October",
        evidence: "I'm really into The Hunt for Red October and its submarine tension.",
      }),
      fact({
        factId: "anchor",
        sourceTurnId: "0:217",
        attribute: "favorite_movie_genre",
        value: "tense military stories",
        evidence: "I really enjoy movies with a tense military setting.",
      }),
      fact({
        factId: "recommendation",
        sourceTurnId: "0:230:assistant",
        sourceRole: "assistant",
        attribute: "recommendation",
        value: "Apollo 13",
        evidence: "I'm really into Apollo 13; it is a powerful film.",
      }),
    ],
    plan: abstractionPlan("movie"),
  });

  assert.ok(bundle);
  assert.deepEqual(bundle.evidence.map((item) => item.factId), ["title", "anchor", "recommendation"]);
  assert.match(bundle.evidence[0]!.reasons.join(" "), /neighbor_of_domain_anchor/);
  assert.doesNotMatch(renderStructuredReflectiveEvidenceBundle(bundle), /following elections/);
  assert.match(renderStructuredReflectiveEvidenceBundle(bundle), /source-grounded episodes/);
});

test("reflective evidence deduplicates repeated extraction claims", () => {
  const evidence = "I love books about courtroom investigations.";
  const bundle = buildStructuredReflectiveEvidenceBundle({
    facts: [
      fact({ factId: "a", sourceTurnId: "0:4", attribute: "favorite_books", value: "courtroom investigations", evidence }),
      fact({ factId: "b", sourceTurnId: "0:4", attribute: "interest", value: "legal stories", evidence }),
    ],
    plan: abstractionPlan("book"),
  });

  assert.equal(bundle?.evidence.length, 1);
});

function abstractionPlan(domain: "movie" | "book" | "food"): StructuredMemoryQueryPlan {
  return {
    operation: "abstract",
    shouldExecute: true,
    confidence: 0.8,
    query: { rawText: "What might I prefer?", tokens: new Set(["prefer"]) },
    reasons: ["abstraction_query"],
    abstraction: { domain, output: "genre" },
  };
}

function fact(input: {
  factId: string;
  sourceTurnId: string;
  attribute: string;
  value: string;
  evidence: string;
  sourceRole?: string;
}): StructuredMemoryFact {
  return {
    factId: input.factId,
    kind: "fact",
    condition: { subject: "user", attribute: input.attribute, scope: "long_term" },
    value: input.value,
    canonicalValue: input.value.toLowerCase(),
    evidence: input.evidence,
    sourceTurnId: input.sourceTurnId,
    sourceRole: input.sourceRole ?? "user",
    confidence: 0.9,
    createdAt: "2026-07-10T00:00:00.000Z",
    stateKey: `user::${input.attribute}::long_term`,
  };
}
