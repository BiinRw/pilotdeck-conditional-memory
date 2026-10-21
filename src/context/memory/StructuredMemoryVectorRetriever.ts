import {
  retrieveStructuredMemoryStatesForQueryPlan,
  structuredMemoryRetrievalBudget,
  type StructuredMemoryQueryPlan,
  type StructuredMemoryRetrievalResult,
  type StructuredMemoryState,
} from "./structuredFacts/index.js";

export interface StructuredMemoryEmbeddingProvider {
  readonly id?: string;
  embed(texts: string[]): Promise<number[][]>;
}

export type OpenAICompatibleEmbeddingProviderOptions = {
  endpoint: string;
  model: string;
  apiKey?: string;
  dimensions?: number;
  fetch?: typeof fetch;
};

export class OpenAICompatibleEmbeddingProvider implements StructuredMemoryEmbeddingProvider {
  readonly id: string;
  private readonly transport: typeof fetch;

  constructor(private readonly options: OpenAICompatibleEmbeddingProviderOptions) {
    this.id = `openai-compatible:${options.endpoint}:${options.model}`;
    this.transport = options.fetch ?? fetch;
  }

  async embed(texts: string[]): Promise<number[][]> {
    if (texts.length === 0) return [];
    const response = await this.transport(embeddingEndpoint(this.options.endpoint), {
      method: "POST",
      headers: {
        "content-type": "application/json",
        ...(this.options.apiKey ? { authorization: `Bearer ${this.options.apiKey}` } : {}),
      },
      body: JSON.stringify({
        model: this.options.model,
        input: texts,
        encoding_format: "float",
        ...(this.options.dimensions ? { dimensions: this.options.dimensions } : {}),
      }),
    });
    if (!response.ok) {
      const detail = await response.text().catch(() => "");
      throw new Error(`embedding request failed (${response.status}): ${detail.slice(0, 300)}`);
    }
    const payload = await response.json() as {
      data?: Array<{ index?: number; embedding?: unknown }>;
    };
    const rows = [...(payload.data ?? [])].sort((a, b) => (a.index ?? 0) - (b.index ?? 0));
    if (rows.length !== texts.length) {
      throw new Error(`embedding response count mismatch: expected ${texts.length}, got ${rows.length}`);
    }
    return rows.map((row, index) => validateEmbedding(row.embedding, index));
  }
}

export type StructuredMemoryVectorRetrieverOptions = {
  provider: StructuredMemoryEmbeddingProvider;
  minimumSimilarity?: number;
  candidatePoolMultiplier?: number;
};

/**
 * Dense retrieval over the compact conditional state representation. Raw
 * evidence is intentionally excluded from the embedding document so retrieval
 * quality measures the state representation rather than history concatenation.
 */
export class StructuredMemoryVectorRetriever {
  private readonly cache = new Map<string, { fingerprint: string; vector: number[] }>();
  private readonly minimumSimilarity: number;
  private readonly candidatePoolMultiplier: number;

  constructor(private readonly options: StructuredMemoryVectorRetrieverOptions) {
    this.minimumSimilarity = options.minimumSimilarity ?? 0.1;
    this.candidatePoolMultiplier = Math.max(1, options.candidatePoolMultiplier ?? 3);
  }

  async retrieve(
    states: StructuredMemoryState[],
    plan: StructuredMemoryQueryPlan,
    limit = structuredMemoryRetrievalBudget(plan),
  ): Promise<StructuredMemoryRetrievalResult[]> {
    const activeStates = states.filter((state) => state.status !== "pending");
    if (activeStates.length === 0 || limit <= 0) return [];

    const stateVectors = await this.stateVectors(activeStates);
    const [queryVectorRaw] = await this.options.provider.embed([
      renderStructuredMemoryEmbeddingQuery(plan),
    ]);
    if (!queryVectorRaw) return [];
    const queryVector = normalizeVector(queryVectorRaw);

    return activeStates
      .map((state, index) => {
        const similarity = dotProduct(queryVector, stateVectors[index] ?? []);
        return {
          state,
          score: Number(similarity.toFixed(6)),
          reasons: [`vector_similarity:${similarity.toFixed(6)}`],
        };
      })
      .filter((result) => result.score >= this.minimumSimilarity)
      .sort((a, b) => b.score - a.score || b.state.confidence - a.state.confidence)
      .slice(0, limit);
  }

  async retrieveHybrid(
    states: StructuredMemoryState[],
    plan: StructuredMemoryQueryPlan,
    limit = structuredMemoryRetrievalBudget(plan),
  ): Promise<StructuredMemoryRetrievalResult[]> {
    const poolLimit = Math.max(24, limit * this.candidatePoolMultiplier);
    const structured = retrieveStructuredMemoryStatesForQueryPlan(states, plan, poolLimit);
    const vector = await this.retrieve(states, plan, poolLimit);
    return fuseStructuredAndVectorResults(structured, vector, plan, limit);
  }

  clear(): void {
    this.cache.clear();
  }

  private async stateVectors(states: StructuredMemoryState[]): Promise<number[][]> {
    const missing: Array<{ state: StructuredMemoryState; fingerprint: string }> = [];
    for (const state of states) {
      const fingerprint = stateEmbeddingFingerprint(state);
      const cached = this.cache.get(state.stateKey);
      if (!cached || cached.fingerprint !== fingerprint) missing.push({ state, fingerprint });
    }
    if (missing.length > 0) {
      const vectors = await this.options.provider.embed(
        missing.map((item) => renderStructuredMemoryEmbeddingDocument(item.state)),
      );
      if (vectors.length !== missing.length) {
        throw new Error(`state embedding count mismatch: expected ${missing.length}, got ${vectors.length}`);
      }
      missing.forEach((item, index) => {
        this.cache.set(item.state.stateKey, {
          fingerprint: item.fingerprint,
          vector: normalizeVector(vectors[index] ?? []),
        });
      });
    }
    return states.map((state) => this.cache.get(state.stateKey)?.vector ?? []);
  }
}

export function renderStructuredMemoryEmbeddingDocument(state: StructuredMemoryState): string {
  return [
    `memory kind: ${state.kind}`,
    `subject: ${humanize(state.condition.subject)}`,
    `attribute: ${humanize(state.condition.attribute)}`,
    `condition: ${humanize(state.condition.context ?? "general")}`,
    `scope: ${humanize(state.condition.scope)}`,
    `current value: ${state.value}`,
    state.canonicalValue !== state.value ? `canonical value: ${state.canonicalValue}` : "",
  ].filter(Boolean).join(" | ");
}

export function renderStructuredMemoryEmbeddingQuery(plan: StructuredMemoryQueryPlan): string {
  return [
    `query operation: ${humanize(plan.operation)}`,
    plan.query.rawText ? `question: ${plan.query.rawText}` : "",
    plan.query.subject ? `subject: ${humanize(plan.query.subject)}` : "",
    (plan.targetAttribute ?? plan.query.attribute)
      ? `target attribute: ${humanize(plan.targetAttribute ?? plan.query.attribute ?? "")}`
      : "",
    plan.query.condition
      ? `condition: ${humanize(plan.query.condition.attribute)} equals ${plan.query.condition.value}`
      : "",
    ...(plan.entities ?? []).map((entity) => `entity: ${humanize(entity)}`),
  ].filter(Boolean).join(" | ");
}

function fuseStructuredAndVectorResults(
  structured: StructuredMemoryRetrievalResult[],
  vector: StructuredMemoryRetrievalResult[],
  plan: StructuredMemoryQueryPlan,
  limit: number,
): StructuredMemoryRetrievalResult[] {
  const fused = new Map<string, {
    state: StructuredMemoryState;
    score: number;
    structuralPriority: number;
    reasons: string[];
  }>();
  const channels = [
    { name: "structured", weight: 2, rows: structured },
    { name: "vector", weight: 1.2, rows: vector },
  ];
  for (const channel of channels) {
    channel.rows.forEach((row, index) => {
      const previous = fused.get(row.state.stateKey) ?? {
        state: row.state,
        score: 0,
        structuralPriority: 0,
        reasons: [],
      };
      previous.score += channel.weight / (20 + index + 1);
      previous.structuralPriority = Math.max(previous.structuralPriority, structuralPriority(row, plan));
      previous.reasons.push(`retrieval_channel:${channel.name}`, ...row.reasons);
      fused.set(row.state.stateKey, previous);
    });
  }
  return [...fused.values()]
    .sort((a, b) => b.structuralPriority - a.structuralPriority
      || b.score - a.score
      || b.state.confidence - a.state.confidence)
    .slice(0, limit)
    .map((item) => ({
      state: item.state,
      score: Number((item.score * 1_000).toFixed(4)),
      reasons: uniqueStrings(["structured_vector_rrf", ...item.reasons]),
    }));
}

function structuralPriority(
  result: StructuredMemoryRetrievalResult,
  plan: StructuredMemoryQueryPlan,
): number {
  if (result.reasons.includes("reverse_target")) return 5;
  const targetAttribute = plan.targetAttribute ?? plan.query.attribute;
  if (targetAttribute && result.state.condition.attribute === targetAttribute) return 4;
  if (result.reasons.some((reason) => reason.startsWith("condition_value_exact"))) return 3;
  if (result.reasons.some((reason) => reason.startsWith("condition:"))) return 2;
  if (result.reasons.some((reason) => reason.startsWith("planned_"))) return 1;
  return 0;
}

function stateEmbeddingFingerprint(state: StructuredMemoryState): string {
  return JSON.stringify([
    state.stateKey,
    state.kind,
    state.condition,
    state.value,
    state.canonicalValue,
    state.status,
    state.lastSeenAt,
  ]);
}

function embeddingEndpoint(value: string): string {
  const normalized = value.replace(/\/+$/u, "");
  return normalized.endsWith("/embeddings") ? normalized : `${normalized}/embeddings`;
}

function validateEmbedding(value: unknown, index: number): number[] {
  if (!Array.isArray(value) || value.length === 0 || value.some((item) => typeof item !== "number" || !Number.isFinite(item))) {
    throw new Error(`invalid embedding at index ${index}`);
  }
  return value as number[];
}

function normalizeVector(vector: number[]): number[] {
  const norm = Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0));
  if (!Number.isFinite(norm) || norm <= 0) throw new Error("embedding vector has zero norm");
  return vector.map((value) => value / norm);
}

function dotProduct(left: number[], right: number[]): number {
  if (left.length === 0 || left.length !== right.length) return -1;
  let score = 0;
  for (let index = 0; index < left.length; index += 1) {
    score += (left[index] ?? 0) * (right[index] ?? 0);
  }
  return score;
}

function humanize(value: string): string {
  return value.replace(/[_|]+/gu, " ").replace(/\s+/gu, " ").trim();
}

function uniqueStrings(values: string[]): string[] {
  return values.filter((value, index, all) => value && all.indexOf(value) === index);
}
