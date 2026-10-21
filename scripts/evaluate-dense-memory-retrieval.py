#!/usr/bin/env python3
"""Offline dense-retrieval baselines for persisted MemBench and AlpsBench memories."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


Json = dict[str, Any]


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="facebook/contriever")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=512)
    subparsers = parser.add_subparsers(dest="command", required=True)

    membench = subparsers.add_parser("membench")
    membench.add_argument("--run-dir", action="append", required=True)
    membench.add_argument("--output-dir", required=True)
    membench.add_argument("--k", default="5,10")

    alps = subparsers.add_parser("alpsbench")
    alps.add_argument("--task3-input", required=True)
    alps.add_argument("--task3-reference", required=True)
    alps.add_argument("--task3-predictions")
    alps.add_argument("--task1-trace-dir")
    alps.add_argument("--output-dir", required=True)
    alps.add_argument("--k", default="1,5,10")
    alps.add_argument("--state-k", type=int, default=5)

    args = parser.parse_args()
    ks = sorted({int(value) for value in args.k.split(",") if int(value) > 0})
    encoder = DenseEncoder(args.model, args.device, args.batch_size, args.max_length)
    if args.command == "membench":
        evaluate_membench(args, encoder, ks)
    else:
        evaluate_alpsbench(args, encoder, ks)


def evaluate_membench(args: argparse.Namespace, encoder: DenseEncoder, ks: list[int]) -> None:
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    combined_rows: list[Json] = []
    run_summaries: list[Json] = []
    for run_value in args.run_dir:
        run_dir = Path(run_value).resolve()
        summary = read_json(run_dir / "summary.json")
        cases = {str(row["case_id"]): row for row in read_jsonl(Path(summary["casesPath"]))}
        traces = read_jsonl(run_dir / "traces.jsonl")
        trace_chain = read_reuse_trace_chain(run_dir / "summary.json")
        rows: list[Json] = []
        for index, trace in enumerate(traces):
            case_id = str(trace.get("case_id", ""))
            case = cases.get(case_id)
            if case is None:
                continue
            snapshot_path = find_snapshot_path(case_id, trace, trace_chain, str(summary.get("projectRoot", "")))
            if snapshot_path is None or not snapshot_path.exists():
                continue
            snapshot = read_json(snapshot_path)
            states = snapshot.get("states") or []
            if not states:
                continue
            documents = [linearize_structured_state(state) for state in states]
            raw_documents, raw_records = linearize_raw_turns(case)
            query = str(case.get("question", ""))
            expanded_query = expand_query_from_trace(query, trace)
            embeddings = encoder.encode(documents + raw_documents + [query, expanded_query])
            state_vectors = embeddings[: len(documents)]
            raw_vectors = embeddings[len(documents) : len(documents) + len(raw_documents)]
            raw_query_vector = embeddings[-2]
            state_ranking = rank_vectors(state_vectors, raw_query_vector)
            expanded_ranking = rank_vectors(state_vectors, embeddings[-1])
            raw_turn_ranking = rank_vectors(raw_vectors, raw_query_vector)
            gold_answer = str(case.get("answer", ""))
            gold_indices = [i for i, state in enumerate(states) if state_matches_answer(state, gold_answer)]
            raw_gold_indices = [i for i, record in enumerate(raw_records) if state_matches_answer(record, gold_answer)]
            evidence_ids = normalized_evidence_ids(case.get("evidence"))
            state_row = retrieval_metrics(state_ranking, states, snapshot, gold_indices, evidence_ids, ks)
            expanded_row = retrieval_metrics(expanded_ranking, states, snapshot, gold_indices, evidence_ids, ks)
            raw_turn_row = retrieval_metrics(raw_turn_ranking, raw_records, snapshot, raw_gold_indices, evidence_ids, ks)
            cpmem_states = selected_documents_from_trace(trace, states, snapshot.get("facts") or [])
            row: Json = {
                "case_id": case_id,
                "question_type": case.get("question_type"),
                "state_count": len(states),
                "gold_state_count": len(gold_indices),
                "gold_in_state": bool(gold_indices),
                "dense_raw": raw_turn_row,
                "dense_state": state_row,
                "dense_state_condition_query": expanded_row,
                "cpmem_trace": metrics_for_selected_states(cpmem_states, snapshot, gold_answer, evidence_ids, ks),
            }
            rows.append(row)
            if (index + 1) % 25 == 0:
                print(f"[dense-membench] {run_dir.name} {index + 1}/{len(traces)}", flush=True)
        run_summary = summarize_membench_rows(run_dir.name, rows, ks)
        write_jsonl(output_dir / f"{run_dir.name}.rows.jsonl", rows)
        write_json(output_dir / f"{run_dir.name}.summary.json", run_summary)
        run_summaries.append(run_summary)
        combined_rows.extend(rows)
    combined = {
        "metric": "offline_dense_state_retrieval",
        "model": args.model,
        "k": ks,
        "runs": run_summaries,
        "combined": summarize_membench_rows("combined", combined_rows, ks),
    }
    write_json(output_dir / "summary.json", combined)
    print(json.dumps(combined, indent=2, ensure_ascii=False))


def evaluate_alpsbench(args: argparse.Namespace, encoder: DenseEncoder, ks: list[int]) -> None:
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    inputs = {str(row["benchmark_id"]): row for row in read_jsonl(Path(args.task3_input))}
    references = {str(row["benchmark_id"]): row for row in read_jsonl(Path(args.task3_reference))}
    predictions = (
        {str(row["benchmark_id"]): row for row in read_jsonl(Path(args.task3_predictions))}
        if args.task3_predictions else {}
    )
    state_entries = load_alps_state_entries(Path(args.task1_trace_dir)) if args.task1_trace_dir else {}
    rows: list[Json] = []
    for index, (benchmark_id, row) in enumerate(inputs.items()):
        reference = references.get(benchmark_id)
        if reference is None:
            continue
        payload = row.get("input") or {}
        query = str(payload.get("query", ""))
        candidates = payload.get("candidate_memories") or []
        gold = (reference.get("gold") or {}).get("selected_memory") or {}
        gold_value = normalize(str(gold.get("value", "")))
        gold_indices = [
            i for i, candidate in enumerate(candidates)
            if normalize(str(candidate.get("value", ""))) == gold_value
        ]
        candidate_texts = [linearize_alps_candidate(candidate) for candidate in candidates]
        states = state_entries.get(benchmark_id, [])
        state_texts = [linearize_alps_state(state) for state in states]
        all_texts = candidate_texts + state_texts + [query]
        embeddings = encoder.encode(all_texts)
        candidate_vectors = embeddings[: len(candidate_texts)]
        query_vector = embeddings[-1]
        dense_ranking = rank_vectors(candidate_vectors, query_vector)
        conditional_ranking = dense_ranking
        selected_state_values: list[str] = []
        if state_texts:
            state_start = len(candidate_texts)
            state_vectors = embeddings[state_start : state_start + len(state_texts)]
            state_ranking = rank_vectors(state_vectors, query_vector)[: args.state_k]
            selected_state_values = [str(states[i].get("value", "")) for i in state_ranking]
            expanded_query = query + "\nRelevant conditional memory states:\n" + "\n".join(selected_state_values)
            expanded_vector = encoder.encode([expanded_query])[0]
            conditional_ranking = rank_vectors(candidate_vectors, expanded_vector)
        prediction = predictions.get(benchmark_id, {})
        selected_value = predicted_candidate_value(prediction, candidates)
        rows.append({
            "benchmark_id": benchmark_id,
            "candidate_count": len(candidates),
            "state_count": len(states),
            "gold_value": str(gold.get("value", "")),
            "dense_candidate": ranking_metrics(dense_ranking, gold_indices, ks),
            "conditional_dense_candidate": ranking_metrics(conditional_ranking, gold_indices, ks),
            "condition_state_values": selected_state_values,
            "cpmem_prediction_correct": normalize(selected_value) == gold_value if selected_value else False,
        })
        if (index + 1) % 25 == 0:
            print(f"[dense-alpsbench] {index + 1}/{len(inputs)}", flush=True)
    summary = {
        "metric": "alpsbench_task3_offline_dense_retrieval",
        "model": args.model,
        "k": ks,
        "state_k": args.state_k,
        **summarize_alps_rows(rows, ks),
    }
    write_jsonl(output_dir / "rows.jsonl", rows)
    write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def retrieval_metrics(
    ranking: list[int],
    states: list[Json],
    snapshot: Json,
    gold_indices: list[int],
    evidence_ids: set[str],
    ks: list[int],
) -> Json:
    result = ranking_metrics(ranking, gold_indices, ks)
    for k in ks:
        selected = [states[i] for i in ranking[:k]]
        selected_evidence = state_source_ids(selected, snapshot)
        covered = evidence_ids & selected_evidence
        result[f"evidence_recall_at_{k}"] = len(covered) / len(evidence_ids) if evidence_ids else None
        result[f"evidence_hit_at_{k}"] = bool(covered) if evidence_ids else None
    return result


def metrics_for_selected_states(
    states: list[Json], snapshot: Json, answer: str, evidence_ids: set[str], ks: list[int]
) -> Json:
    result: Json = {}
    for k in ks:
        selected = states[:k]
        result[f"hit_at_{k}"] = any(state_matches_answer(state, answer) for state in selected)
        sources = state_source_ids(selected, snapshot)
        covered = sources & evidence_ids
        result[f"evidence_recall_at_{k}"] = len(covered) / len(evidence_ids) if evidence_ids else None
        result[f"evidence_hit_at_{k}"] = bool(covered) if evidence_ids else None
    return result


def ranking_metrics(ranking: list[int], gold_indices: list[int], ks: list[int]) -> Json:
    gold = set(gold_indices)
    first_rank = next((rank + 1 for rank, index in enumerate(ranking) if index in gold), None)
    result: Json = {
        "gold_rank": first_rank,
        "mrr": 1 / first_rank if first_rank else 0,
    }
    for k in ks:
        result[f"hit_at_{k}"] = any(index in gold for index in ranking[:k])
    return result


def summarize_membench_rows(name: str, rows: list[Json], ks: list[int]) -> Json:
    summary: Json = {"run": name, "total": len(rows)}
    for method in ("dense_raw", "dense_state", "dense_state_condition_query", "cpmem_trace"):
        values: Json = {}
        for k in ks:
            values[f"hit_at_{k}"] = mean_bool(rows, method, f"hit_at_{k}")
            values[f"evidence_recall_at_{k}"] = mean_number(rows, method, f"evidence_recall_at_{k}")
            values[f"evidence_hit_at_{k}"] = mean_bool(rows, method, f"evidence_hit_at_{k}")
        if method != "cpmem_trace":
            values["mrr"] = mean_number(rows, method, "mrr")
            state_rows = [row for row in rows if row.get("gold_in_state")]
            for k in ks:
                values[f"recall_given_state_at_{k}"] = mean_bool(state_rows, method, f"hit_at_{k}")
        summary[method] = values
    summary["gold_in_state"] = sum(bool(row.get("gold_in_state")) for row in rows) / max(1, len(rows))
    return summary


def summarize_alps_rows(rows: list[Json], ks: list[int]) -> Json:
    result: Json = {"total": len(rows)}
    for method in ("dense_candidate", "conditional_dense_candidate"):
        result[method] = {"mrr": mean_number(rows, method, "mrr")}
        for k in ks:
            result[method][f"hit_at_{k}"] = mean_bool(rows, method, f"hit_at_{k}")
    result["cpmem_task3_accuracy"] = sum(bool(row["cpmem_prediction_correct"]) for row in rows) / max(1, len(rows))
    return result


def linearize_structured_state(state: Json) -> str:
    condition = state.get("condition") or {}
    history = state.get("history") or []
    evidence = " ".join(str(item.get("evidence", "")) for item in history[-3:])
    return " | ".join(filter(None, [
        f"subject: {condition.get('subject', '')}",
        f"attribute: {condition.get('attribute', '')}",
        f"condition: {condition.get('context', '')}",
        f"scope: {condition.get('scope', '')}",
        f"value: {state.get('value', '')}",
        f"canonical value: {state.get('canonicalValue', '')}",
        f"evidence: {evidence}",
    ]))


def linearize_raw_turns(case: Json) -> tuple[list[str], list[Json]]:
    texts: list[str] = []
    records: list[Json] = []
    for session in case.get("sessions") or []:
        for turn in session.get("turns") or []:
            content = str(turn.get("content", ""))
            texts.append(" | ".join(filter(None, [
                f"speaker: {turn.get('speaker') or turn.get('role', '')}",
                f"session: {session.get('session_id', '')}",
                f"time: {turn.get('timestamp') or session.get('timestamp', '')}",
                f"content: {content}",
            ])))
            records.append({
                "value": content,
                "evidence": content,
                "sourceTurnId": turn.get("source_id", ""),
            })
    return texts, records


def linearize_alps_candidate(candidate: Json) -> str:
    return f"label: {candidate.get('label', '')} | value: {candidate.get('value', '')}"


def linearize_alps_state(state: Json) -> str:
    return " | ".join([
        f"condition: {state.get('conditionSignature', '')}",
        f"axis: {state.get('axis', '')}",
        f"scope: {state.get('scope', '')}",
        f"value: {state.get('value', '')}",
        f"evidence: {state.get('evidence', '')}",
    ])


def expand_query_from_trace(query: str, trace: Json) -> str:
    structured = ((trace.get("memory_context") or {}).get("structured") or {})
    plan = structured.get("queryPlan") or {}
    additions = [
        str(structured.get("querySubject", "")),
        str(structured.get("queryAttribute", "")),
        str(plan.get("operation", "")),
        str(plan.get("targetAttribute", "")),
    ]
    return query + "\nStructured query conditions: " + " ".join(value for value in additions if value)


def selected_documents_from_trace(trace: Json, states: list[Json], facts: list[Json]) -> list[Json]:
    selected = (trace.get("memory_context") or {}).get("selectedMemories") or []
    by_key = {str(state.get("stateKey", "")): state for state in states}
    fact_by_id = {str(fact.get("factId", "")): fact for fact in facts}
    documents: list[Json] = []
    for item in selected:
        item_id = str(item.get("id", ""))
        document = by_key.get(item_id) or fact_by_id.get(item_id)
        if document is not None:
            documents.append(document)
    return documents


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
            add_source_variants(values, str(fact_by_id.get(str(fact_id), {}).get("sourceTurnId", "")))
    return values


def normalized_evidence_ids(value: Any) -> set[str]:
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
    if re.fullmatch(r"D\d+:\d+", value, flags=re.IGNORECASE):
        return
    for part in value.split(":"):
        if part.isdigit():
            target.add(part)


def rank_vectors(documents: np.ndarray, query: np.ndarray) -> list[int]:
    if len(documents) == 0:
        return []
    scores = documents @ query
    return np.argsort(-scores, kind="stable").tolist()


def load_alps_state_entries(trace_dir: Path) -> dict[str, list[Json]]:
    result: dict[str, list[Json]] = {}
    for path in trace_dir.glob("*.trace.json"):
        trace = read_json(path)
        session = str((trace.get("row") or {}).get("session_id") or trace.get("benchmark_id") or "")
        seed = (trace.get("memoryReplay") or {}).get("conditionalSeed") or {}
        result[session] = seed.get("stateEntries") or []
    return result


def predicted_candidate_value(prediction: Json, candidates: list[Json]) -> str:
    selected_id = str(prediction.get("selected_memory_id", ""))
    answer = normalize(str(prediction.get("answer", "")))
    matches = [candidate for candidate in candidates if str(candidate.get("memory_id", "")) == selected_id]
    if len(matches) == 1:
        return str(matches[0].get("value", ""))
    if answer:
        ranked = sorted(matches, key=lambda candidate: token_overlap(answer, normalize(str(candidate.get("value", "")))), reverse=True)
        if ranked:
            return str(ranked[0].get("value", ""))
    return ""


def token_overlap(left: str, right: str) -> int:
    return len(set(left.split()) & set(right.split()))


def read_reuse_trace_chain(summary_path: Path) -> list[dict[str, Json]]:
    maps: list[dict[str, Json]] = []
    visited: set[Path] = set()
    current: Path | None = summary_path
    while current and current not in visited and current.exists():
        visited.add(current)
        summary = read_json(current)
        reuse_path = summary.get("reuseTracesPath")
        if not reuse_path:
            break
        traces_path = Path(reuse_path)
        traces = read_jsonl(traces_path)
        maps.append({str(row.get("case_id", "")): row for row in traces})
        current = traces_path.parent / "summary.json"
    return maps


def find_snapshot_path(
    case_id: str,
    trace: Json,
    chain: list[dict[str, Json]],
    project_root: str,
) -> Path | None:
    candidates = [trace] + [mapping.get(case_id, {}) for mapping in chain]
    for candidate in candidates:
        path = (candidate.get("structured_memory_build") or {}).get("snapshotPath")
        if path:
            return Path(path)
    pilot_home = str(trace.get("pilot_home", ""))
    session_id = str(trace.get("session_id", ""))
    if pilot_home and session_id and project_root:
        project_hash = hashlib.sha1(project_root.encode("utf-8")).hexdigest()[:16]
        session_hash = hashlib.sha1(session_id.encode("utf-8")).hexdigest()[:16]
        return Path(pilot_home) / "structured-memory" / project_hash / session_hash / "states.json"
    return None


def normalize(value: str) -> str:
    return " ".join("".join(char.lower() if char.isalnum() else " " for char in value).split())


def mean_bool(rows: list[Json], group: str, key: str) -> float:
    values = [bool((row.get(group) or {}).get(key)) for row in rows if (row.get(group) or {}).get(key) is not None]
    return sum(values) / max(1, len(values))


def mean_number(rows: list[Json], group: str, key: str) -> float:
    values = [(row.get(group) or {}).get(key) for row in rows]
    numbers = [float(value) for value in values if isinstance(value, (int, float)) and math.isfinite(float(value))]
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
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
