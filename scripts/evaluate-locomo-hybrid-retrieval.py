#!/usr/bin/env python3
"""Offline hybrid retrieval evaluation over persisted LoCoMo CPMem states."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


Json = dict[str, Any]
CATEGORY_NAMES = {
    "1": "multi_hop",
    "2": "temporal",
    "3": "open_domain",
    "4": "single_hop",
    "5": "adversarial",
}
STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "at", "for",
    "is", "was", "were", "did", "does", "do", "what", "when", "where", "who",
    "why", "how", "has", "have", "had", "with", "from", "that", "this", "it",
}


class DenseEncoder:
    def __init__(self, model_name: str, device: str, batch_size: int, max_length: int) -> None:
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        batches: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                tokens = self.tokenizer(
                    texts[start : start + self.batch_size],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                hidden = self.model(**tokens).last_hidden_state
                mask = tokens["attention_mask"].unsqueeze(-1).type_as(hidden)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                pooled = torch.nn.functional.normalize(pooled, dim=-1)
                batches.append(pooled.cpu().numpy())
        return np.concatenate(batches, axis=0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases-root", required=True)
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--planner-root", required=True)
    parser.add_argument("--snapshot-root")
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--dense-k", type=int, default=20)
    parser.add_argument("--lexical-k", type=int, default=20)
    parser.add_argument("--seed-k", type=int, default=8)
    parser.add_argument("--k", default="5,10,20")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--include-evidence-in-state-text", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ks = sorted({int(value) for value in args.k.split(",") if int(value) > 0})
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = load_cases(Path(args.cases_root))
    baseline_traces = load_traces(Path(args.baseline_root))
    planner_traces = load_traces(Path(args.planner_root))
    legacy_snapshots = load_snapshots(baseline_traces)
    snapshots = (
        load_offline_snapshots(Path(args.snapshot_root))
        if args.snapshot_root
        else load_snapshots(baseline_traces)
    )
    encoder = DenseEncoder(args.model, args.device, args.batch_size, args.max_length)

    cases_by_conversation: dict[str, list[Json]] = defaultdict(list)
    for case in cases.values():
        cases_by_conversation[str(case["case_id"]).split(":", 1)[0]].append(case)

    all_rows: list[Json] = []
    for conversation, conversation_cases in sorted(cases_by_conversation.items()):
        snapshot = snapshots.get(conversation)
        if not snapshot:
            continue
        states = snapshot.get("states") or []
        if not states:
            continue
        documents = [
            linearize_state(state, include_evidence=args.include_evidence_in_state_text)
            for state in states
        ]
        questions = [str(case.get("question", "")) for case in conversation_cases]
        vectors = encoder.encode(documents + questions)
        state_vectors = vectors[: len(states)]
        query_vectors = vectors[len(states) :]
        bm25 = Bm25Index(documents)
        state_index = {str(state.get("stateKey", "")): index for index, state in enumerate(states)}
        graph = build_state_graph(states, snapshot)

        for offset, case in enumerate(conversation_cases):
            case_id = str(case["case_id"])
            question = str(case.get("question", ""))
            dense_ranking = rank_scores(state_vectors @ query_vectors[offset])[: args.dense_k]
            lexical_ranking = rank_scores(bm25.scores(question))[: args.lexical_k]
            program_ranking = remapped_trace_state_indices(
                baseline_traces.get(case_id),
                state_index,
                states,
                legacy_snapshots.get(conversation),
            )
            planner_ranking = remapped_trace_state_indices(
                planner_traces.get(case_id),
                state_index,
                states,
                legacy_snapshots.get(conversation),
            )
            branch_scores = reciprocal_rank_scores(
                len(states),
                [
                    (program_ranking, 1.0),
                    (dense_ranking, 1.0),
                    (lexical_ranking, 0.8),
                    (planner_ranking, 0.35),
                ],
            )
            hybrid_ranking = rank_scores(branch_scores)
            expanded_scores = expand_one_hop(
                branch_scores,
                hybrid_ranking[: args.seed_k],
                graph,
            )
            expanded_ranking = rank_scores(expanded_scores)
            answer = str(case.get("answer", ""))
            evidence_ids = normalized_source_ids(case.get("evidence"))
            gold_indices = [
                index for index, state in enumerate(states)
                if state_matches_answer(state, answer)
            ]
            row = {
                "case_id": case_id,
                "question_type": str(case.get("question_type", "unknown")),
                "state_count": len(states),
                "gold_in_state": bool(gold_indices),
                "gold_state_count": len(gold_indices),
                "dense": retrieval_metrics(dense_ranking, states, snapshot, gold_indices, evidence_ids, ks),
                "lexical": retrieval_metrics(lexical_ranking, states, snapshot, gold_indices, evidence_ids, ks),
                "program": retrieval_metrics(program_ranking, states, snapshot, gold_indices, evidence_ids, ks),
                "planner": retrieval_metrics(planner_ranking, states, snapshot, gold_indices, evidence_ids, ks),
                "hybrid": retrieval_metrics(hybrid_ranking, states, snapshot, gold_indices, evidence_ids, ks),
                "hybrid_one_hop": retrieval_metrics(expanded_ranking, states, snapshot, gold_indices, evidence_ids, ks),
            }
            all_rows.append(row)
        print(
            f"[locomo-hybrid] {conversation} questions={len(conversation_cases)} states={len(states)}",
            flush=True,
        )

    summary = {
        "metric": "locomo_offline_hybrid_state_retrieval",
        "dataset": "LoCoMo full QA",
        "conversations": len(cases_by_conversation),
        "questions": len(all_rows),
        "model": args.model,
        "device": args.device,
        "model_calls": 0,
        "state_regeneration": False,
        "k": ks,
        "retrieval": {
            "dense_k": args.dense_k,
            "lexical_k": args.lexical_k,
            "one_hop_seed_k": args.seed_k,
            "state_text": "state_and_evidence" if args.include_evidence_in_state_text else "state_only",
        },
        "overall": summarize(all_rows, ks),
        "without_adversarial": summarize(
            [row for row in all_rows if row["question_type"] != "5"],
            ks,
        ),
        "by_category": {
            CATEGORY_NAMES.get(category, category): summarize(category_rows, ks)
            for category, category_rows in sorted(group_rows(all_rows).items())
        },
    }
    write_jsonl(output_dir / "rows.jsonl", all_rows)
    write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


class Bm25Index:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.documents = [retrieval_tokens(document) for document in documents]
        self.lengths = np.asarray([len(document) for document in self.documents], dtype=np.float32)
        self.average_length = float(self.lengths.mean()) if len(self.lengths) else 1.0
        self.term_counts = [Counter(document) for document in self.documents]
        document_frequency: Counter[str] = Counter()
        for document in self.documents:
            document_frequency.update(set(document))
        count = max(1, len(documents))
        self.idf = {
            term: math.log(1 + (count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.documents), dtype=np.float32)
        for term in retrieval_tokens(query):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for index, counts in enumerate(self.term_counts):
                frequency = counts.get(term, 0)
                if frequency == 0:
                    continue
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * self.lengths[index] / max(self.average_length, 1)
                )
                scores[index] += idf * frequency * (self.k1 + 1) / denominator
        return scores


def reciprocal_rank_scores(
    size: int,
    branches: list[tuple[list[int], float]],
    constant: int = 60,
) -> np.ndarray:
    scores = np.zeros(size, dtype=np.float32)
    for ranking, weight in branches:
        for rank, index in enumerate(ranking, start=1):
            if 0 <= index < size:
                scores[index] += weight / (constant + rank)
    return scores


def expand_one_hop(
    base_scores: np.ndarray,
    seeds: list[int],
    graph: list[dict[int, float]],
) -> np.ndarray:
    scores = base_scores.copy()
    for seed_rank, seed in enumerate(seeds, start=1):
        seed_weight = 1 / (60 + seed_rank)
        for neighbor, relation_weight in graph[seed].items():
            scores[neighbor] += relation_weight * seed_weight
    return scores


def build_state_graph(states: list[Json], snapshot: Json) -> list[dict[int, float]]:
    graph: list[dict[int, float]] = [dict() for _ in states]
    by_subject: dict[str, list[int]] = defaultdict(list)
    by_source: dict[str, list[int]] = defaultdict(list)
    subject_tokens: list[set[str]] = []
    value_tokens: list[set[str]] = []
    for index, state in enumerate(states):
        condition = state.get("condition") or {}
        subject = normalize(str(condition.get("subject", "")))
        by_subject[subject].append(index)
        for source_id in state_source_ids([state], snapshot):
            by_source[source_id].append(index)
        subject_tokens.append(set(retrieval_tokens(
            f"{condition.get('subject', '')} {condition.get('context', '')}"
        )))
        value_tokens.append(set(retrieval_tokens(
            f"{state.get('value', '')} {state.get('canonicalValue', '')}"
        )))

    for indices in by_subject.values():
        if not indices or len(indices) > 80:
            continue
        connect_group(graph, indices, 0.22)
    for indices in by_source.values():
        if 1 < len(indices) <= 30:
            connect_group(graph, indices, 0.55)
    for left in range(len(states)):
        if not value_tokens[left]:
            continue
        for right in range(len(states)):
            if left == right or not subject_tokens[right]:
                continue
            overlap = value_tokens[left] & subject_tokens[right]
            if overlap:
                graph[left][right] = max(graph[left].get(right, 0), 0.35)
                graph[right][left] = max(graph[right].get(left, 0), 0.35)
    return graph


def connect_group(graph: list[dict[int, float]], indices: list[int], weight: float) -> None:
    for left in indices:
        for right in indices:
            if left != right:
                graph[left][right] = max(graph[left].get(right, 0), weight)


def retrieval_metrics(
    ranking: list[int],
    states: list[Json],
    snapshot: Json,
    gold_indices: list[int],
    evidence_ids: set[str],
    ks: list[int],
) -> Json:
    gold = set(gold_indices)
    first_rank = next((rank + 1 for rank, index in enumerate(ranking) if index in gold), None)
    result: Json = {"mrr": 1 / first_rank if first_rank else 0, "gold_rank": first_rank}
    for k in ks:
        selected = [states[index] for index in ranking[:k]]
        selected_sources = state_source_ids(selected, snapshot)
        covered = selected_sources & evidence_ids
        result[f"answer_hit_at_{k}"] = any(index in gold for index in ranking[:k])
        result[f"evidence_recall_at_{k}"] = len(covered) / len(evidence_ids) if evidence_ids else None
        result[f"evidence_hit_at_{k}"] = bool(covered) if evidence_ids else None
    return result


def summarize(rows: list[Json], ks: list[int]) -> Json:
    methods = ["dense", "lexical", "program", "planner", "hybrid", "hybrid_one_hop"]
    result: Json = {
        "total": len(rows),
        "gold_in_state": sum(bool(row["gold_in_state"]) for row in rows) / max(1, len(rows)),
    }
    for method in methods:
        result[method] = {"mrr": mean_number(rows, method, "mrr")}
        state_rows = [row for row in rows if row["gold_in_state"]]
        for k in ks:
            result[method][f"answer_hit_at_{k}"] = mean_bool(rows, method, f"answer_hit_at_{k}")
            result[method][f"answer_recall_given_state_at_{k}"] = mean_bool(
                state_rows, method, f"answer_hit_at_{k}"
            )
            result[method][f"evidence_recall_at_{k}"] = mean_number(
                rows, method, f"evidence_recall_at_{k}"
            )
            result[method][f"evidence_hit_at_{k}"] = mean_bool(
                rows, method, f"evidence_hit_at_{k}"
            )
    return result


def load_cases(root: Path) -> dict[str, Json]:
    result: dict[str, Json] = {}
    for path in sorted(root.glob("conv-*/long_memory_cases.sample.jsonl")):
        for row in read_jsonl(path):
            result[str(row["case_id"])] = row
    return result


def load_traces(root: Path) -> dict[str, Json]:
    result: dict[str, Json] = {}
    for path in sorted(root.rglob("traces.jsonl")):
        for row in read_jsonl(path):
            result[str(row["case_id"])] = row
    return result


def load_snapshots(traces: dict[str, Json]) -> dict[str, Json]:
    result: dict[str, Json] = {}
    for case_id, trace in traces.items():
        path_value = (trace.get("structured_memory_build") or {}).get("snapshotPath")
        if not path_value:
            continue
        path = Path(path_value)
        if path.exists():
            result[case_id.split(":", 1)[0]] = read_json(path)
    return result


def load_offline_snapshots(root: Path) -> dict[str, Json]:
    result: dict[str, Json] = {}
    for path in sorted(root.rglob("conv-*.json")):
        snapshot = read_json(path)
        if not snapshot.get("facts"):
            snapshot["facts"] = [
                *(snapshot.get("sourceFacts") or []),
                *(snapshot.get("derivedFacts") or []),
            ]
        result[path.stem] = snapshot
    if not result:
        raise RuntimeError(f"No conv-*.json snapshots found in {root}")
    return result


def selected_state_indices(trace: Json | None, state_index: dict[str, int]) -> list[int]:
    if not trace:
        return []
    selected = (trace.get("memory_context") or {}).get("selectedMemories") or []
    result: list[int] = []
    seen: set[int] = set()
    for item in selected:
        if item.get("source") != "structured_memory_state":
            continue
        index = state_index.get(str(item.get("id", "")))
        if index is None or index in seen:
            continue
        seen.add(index)
        result.append(index)
    return result


def remapped_trace_state_indices(
    trace: Json | None,
    state_index: dict[str, int],
    states: list[Json],
    legacy_snapshot: Json | None,
) -> list[int]:
    direct = selected_state_indices(trace, state_index)
    if not trace or not legacy_snapshot:
        return direct
    selected = (trace.get("memory_context") or {}).get("selectedMemories") or []
    selected_keys = [
        str(item.get("id", ""))
        for item in selected
        if item.get("source") == "structured_memory_state" and item.get("id")
    ]
    legacy_states = {
        str(state.get("stateKey", "")): state
        for state in legacy_snapshot.get("states") or []
    }
    current_sources = [set(map(str, state.get("sourceFactIds") or [])) for state in states]
    result = list(direct)
    seen = set(result)
    for selected_key in selected_keys:
        legacy_state = legacy_states.get(selected_key)
        if not legacy_state:
            continue
        source_ids = set(map(str, legacy_state.get("sourceFactIds") or []))
        if not source_ids:
            continue
        matches = sorted(
            (
                (len(source_ids & candidate_sources), index)
                for index, candidate_sources in enumerate(current_sources)
                if source_ids & candidate_sources
            ),
            key=lambda item: (-item[0], item[1]),
        )
        for _, index in matches:
            if index in seen:
                continue
            seen.add(index)
            result.append(index)
    return result


def linearize_state(state: Json, include_evidence: bool = True) -> str:
    condition = state.get("condition") or {}
    history = state.get("history") or []
    evidence = " ".join(str(item.get("evidence", "")) for item in history[-3:]) if include_evidence else ""
    timestamps = " ".join(str(item.get("createdAt", "")) for item in history[-3:]) if include_evidence else ""
    sources = " ".join(str(item.get("sourceTurnId", "")) for item in history[-3:]) if include_evidence else ""
    return " | ".join(filter(None, [
        f"subject: {condition.get('subject', '')}",
        f"attribute: {condition.get('attribute', '')}",
        f"condition: {condition.get('context', '')}",
        f"scope: {condition.get('scope', '')}",
        f"value: {state.get('value', '')}",
        f"canonical value: {state.get('canonicalValue', '')}",
        f"evidence: {evidence}",
        f"time: {timestamps}",
        f"source: {sources}",
    ]))


def state_matches_answer(state: Json, answer: str) -> bool:
    values = [state.get("value"), state.get("canonicalValue"), state.get("evidence")]
    for item in state.get("history") or []:
        values.extend((item.get("value"), item.get("canonicalValue"), item.get("evidence")))
    return any(value_matches_answer(str(value or ""), answer) for value in values)


def value_matches_answer(value: str, answer: str) -> bool:
    left, right = normalize(value), normalize(answer)
    if not left or not right:
        return False
    if left == right or left in right or right in left:
        return True
    left_digits = "".join(char for char in left if char.isdigit())
    right_digits = "".join(char for char in right if char.isdigit())
    return len(left_digits) >= 5 and left_digits == right_digits


def state_source_ids(states: Iterable[Json], snapshot: Json) -> set[str]:
    facts = snapshot.get("facts") or []
    fact_by_id = {str(fact.get("factId", "")): fact for fact in facts}
    values: set[str] = set()
    for state in states:
        add_source_variants(values, str(state.get("sourceTurnId", "")))
        for item in (state.get("history") or []) + (state.get("transitions") or []):
            add_source_variants(values, str(item.get("sourceTurnId", "")))
        for fact_id in (state.get("sourceFactIds") or []) + (state.get("activeSourceFactIds") or []):
            fact = fact_by_id.get(str(fact_id), {})
            add_source_variants(values, str(fact.get("sourceTurnId", "")))
    return values


def normalized_source_ids(value: Any) -> set[str]:
    values: set[str] = set()
    raw = value if isinstance(value, list) else [value]
    for item in raw:
        add_source_variants(values, str(item if item is not None else ""))
    return values


def add_source_variants(target: set[str], value: str) -> None:
    value = value.strip()
    if not value:
        return
    target.add(value)
    target.add(value.lstrip("D"))


def retrieval_tokens(value: str) -> list[str]:
    return [
        token for token in re.findall(r"[a-z0-9]+", value.lower())
        if len(token) > 1 and token not in STOPWORDS
    ]


def normalize(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9\u00c0-\u024f\u0400-\u04ff\u4e00-\u9fff]+", value.lower()))


def rank_scores(scores: np.ndarray) -> list[int]:
    return np.argsort(-scores, kind="stable").tolist()


def group_rows(rows: list[Json]) -> dict[str, list[Json]]:
    result: dict[str, list[Json]] = defaultdict(list)
    for row in rows:
        result[str(row["question_type"])].append(row)
    return result


def mean_bool(rows: list[Json], group: str, key: str) -> float:
    values = [
        bool((row.get(group) or {}).get(key))
        for row in rows
        if (row.get(group) or {}).get(key) is not None
    ]
    return sum(values) / max(1, len(values))


def mean_number(rows: list[Json], group: str, key: str) -> float:
    values = [(row.get(group) or {}).get(key) for row in rows]
    numbers = [
        float(value)
        for value in values
        if isinstance(value, (int, float)) and math.isfinite(float(value))
    ]
    return sum(numbers) / max(1, len(numbers))


def read_json(path: Path) -> Json:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> list[Json]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[Json]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
