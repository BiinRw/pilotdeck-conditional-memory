#!/usr/bin/env python3
"""Replay LoCoMo final QA from persisted CPMem states using dense retrieval."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import re
import string
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from urllib import error, request

import numpy as np
from transformers import AutoTokenizer


Json = dict[str, Any]
CATEGORY_NAMES = {
    "1": "multi_hop",
    "2": "temporal",
    "3": "open_domain",
    "4": "single_hop",
    "5": "adversarial",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases-root", required=True)
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument(
        "--snapshot-root",
        help="Optional directory containing offline rebuilt conv-*.json snapshots.",
    )
    parser.add_argument("--planner-root")
    parser.add_argument("--retriever-model", required=True)
    parser.add_argument("--retriever-device", default="cpu")
    parser.add_argument("--retriever-batch-size", type=int, default=16)
    parser.add_argument("--retriever-max-length", type=int, default=384)
    parser.add_argument(
        "--retrieval-mode",
        choices=[
            "dense_state",
            "fielded_state",
            "raw_turn",
            "state_bm25",
            "raw_turn_bm25",
            "hybrid_state",
            "state_evidence",
            "state_evidence_neighbor",
            "state_evidence_fallback",
            "query_executor",
        ],
        default="dense_state",
    )
    parser.add_argument("--field-candidate-k", type=int, default=50)
    parser.add_argument("--dense-k", type=int, default=20)
    parser.add_argument("--lexical-k", type=int, default=20)
    parser.add_argument("--fallback-k", type=int, default=50)
    parser.add_argument("--input-token-budget", type=int, default=1024)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--answer-tokenizer-model")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-output-tokens", type=int, default=96)
    parser.add_argument("--timeout-seconds", type=int, default=180)
    parser.add_argument("--conversation-limit", type=int)
    parser.add_argument("--question-limit-per-conversation", type=int)
    parser.add_argument("--case-id-file")
    parser.add_argument("--contexts-from")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def load_retrieval_module() -> Any:
    path = Path(__file__).with_name("evaluate-locomo-hybrid-retrieval.py")
    spec = importlib.util.spec_from_file_location("locomo_hybrid_retrieval", path)
    if not spec or not spec.loader:
        raise RuntimeError(f"Unable to load retrieval module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_memory_context(states: list[Json]) -> str:
    lines = ["Retrieved long-term memory states:"]
    for index, state in enumerate(states, start=1):
        condition = state.get("condition") or {}
        history = state.get("history") or []
        evidence = str(state.get("evidence") or "")
        if not evidence and history:
            evidence = str(history[-1].get("evidence") or "")
        created_at = ""
        source_id = str(state.get("sourceTurnId") or "")
        if history:
            created_at = str(history[-1].get("createdAt") or "")
            source_id = source_id or str(history[-1].get("sourceTurnId") or "")
        fields = [
            f"{condition.get('subject', 'unknown')}.{condition.get('attribute', 'unknown')}",
            f"value={state.get('value', '')}",
        ]
        context = str(condition.get("context") or "")
        if context:
            fields.append(f"condition={context}")
        if created_at:
            fields.append(f"time={created_at}")
        if source_id:
            fields.append(f"source={source_id}")
        if evidence:
            fields.append(f'evidence="{evidence}"')
        lines.append(f"{index}. " + "; ".join(fields))
    return "\n".join(lines)


def build_raw_context(turns: list[Json]) -> str:
    lines = ["Retrieved long-term conversation records:"]
    for index, turn in enumerate(turns, start=1):
        metadata = ", ".join(filter(None, [
            str(turn.get("timestamp") or ""),
            str(turn.get("source_id") or ""),
        ]))
        prefix = f"[{metadata}] " if metadata else ""
        lines.append(
            f"{index}. {prefix}{turn.get('speaker', turn.get('role', 'speaker'))}: "
            f"{turn.get('content', '')}"
        )
    return "\n".join(lines)


def build_messages(row: Json) -> list[Json]:
    return [
        {
            "role": "system",
            "content": (
                "Answer the question using only the supplied long-term memory states. "
                "Return only a concise answer phrase. For multiple requested facts, "
                "separate items with commas. If the memory does not support an answer, "
                "reply exactly: No information available."
            ),
        },
        {
            "role": "user",
            "content": f"{row['memory_context']}\n\nQuestion: {row['question']}",
        },
    ]


def call_chat_completion(
    endpoint: str,
    model: str,
    messages: list[Json],
    max_output_tokens: int,
    timeout_seconds: int,
    api_key: str,
) -> tuple[str, float]:
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_output_tokens,
        "stream": False,
    }).encode("utf-8")
    api_request = request.Request(
        f"{endpoint.rstrip('/')}/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "PilotDeck-LoCoMo-Eval/1.0",
        },
        method="POST",
    )
    started = time.perf_counter()
    try:
        with request.urlopen(api_request, timeout=timeout_seconds) as response:
            result = json.loads(response.read().decode("utf-8"))
    except error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:1000]
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc
    elapsed = time.perf_counter() - started
    text = str(result["choices"][0]["message"]["content"]).strip()
    return text, elapsed


async def answer_one(
    args: argparse.Namespace,
    row: Json,
    endpoint: str,
    semaphore: asyncio.Semaphore,
) -> Json:
    async with semaphore:
        last_error = ""
        for attempt in range(1, 4):
            try:
                answer, elapsed = await asyncio.to_thread(
                    call_chat_completion,
                    endpoint,
                    args.model,
                    build_messages(row),
                    args.max_output_tokens,
                    args.timeout_seconds,
                    os.environ.get(args.api_key_env, "EMPTY").strip() or "EMPTY",
                )
                return {
                    **row,
                    "hypothesis": answer,
                    "answer_endpoint": endpoint,
                    "answer_time_seconds": elapsed,
                    "attempts": attempt,
                }
            except (error.URLError, TimeoutError, KeyError, ValueError, RuntimeError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                await asyncio.sleep(min(2 ** attempt, 8))
        return {
            **row,
            "hypothesis": "",
            "answer_endpoint": endpoint,
            "answer_time_seconds": 0,
            "attempts": 3,
            "error": last_error,
        }


async def run_answers(args: argparse.Namespace, rows: list[Json], output_path: Path) -> list[Json]:
    completed = {
        str(row["case_id"]): row
        for row in read_jsonl(output_path)
        if row.get("hypothesis") and not row.get("error")
    }
    pending = [row for row in rows if str(row["case_id"]) not in completed]
    endpoints = [value.strip() for value in args.endpoint.split(",") if value.strip()]
    if not endpoints:
        raise ValueError("At least one --endpoint is required")
    per_endpoint_concurrency = max(1, args.concurrency // len(endpoints))
    semaphores = {
        endpoint: asyncio.Semaphore(per_endpoint_concurrency)
        for endpoint in endpoints
    }
    tasks = [
        asyncio.create_task(answer_one(
            args,
            row,
            endpoints[index % len(endpoints)],
            semaphores[endpoints[index % len(endpoints)]],
        ))
        for index, row in enumerate(pending)
    ]
    finished = len(completed)
    with output_path.open("a", encoding="utf-8") as handle:
        for task in asyncio.as_completed(tasks):
            result = await task
            completed[str(result["case_id"])] = result
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            finished += 1
            print(
                f"[locomo-dense-answer] {finished}/{len(rows)} "
                f"{result['case_id']} answer={result.get('hypothesis', '')!r}",
                flush=True,
            )
    return [completed[str(row["case_id"])] for row in rows if str(row["case_id"]) in completed]


def normalize_answer(text: str) -> str:
    text = text.replace(",", "").lower()
    text = "".join(character for character in text if character not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the|and)\b", " ", text)
    return " ".join(text.split())


def stem_tokens(text: str) -> list[str]:
    try:
        from nltk.stem import PorterStemmer
        stemmer = PorterStemmer()
        return [stemmer.stem(token) for token in normalize_answer(text).split()]
    except ImportError:
        return normalize_answer(text).split()


def token_f1(prediction: str, ground_truth: str) -> float:
    prediction_tokens = stem_tokens(prediction)
    ground_truth_tokens = stem_tokens(ground_truth)
    if not prediction_tokens or not ground_truth_tokens:
        return 0.0
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision = same / len(prediction_tokens)
    recall = same / len(ground_truth_tokens)
    return 2 * precision * recall / (precision + recall)


def official_score(row: Json) -> float:
    category = str(row.get("question_type", ""))
    prediction = str(row.get("hypothesis", ""))
    answer = str(row.get("answer", ""))
    if category == "1":
        predictions = [item.strip() for item in prediction.split(",")]
        answers = [item.strip() for item in answer.split(",")]
        return float(np.mean([
            max(token_f1(candidate, gold) for candidate in predictions)
            for gold in answers
        ]))
    if category == "3":
        answer = answer.split(";", 1)[0].strip()
    if category in {"2", "3", "4"}:
        return token_f1(prediction, answer)
    if category == "5":
        normalized = prediction.lower()
        return float(
            "no information available" in normalized
            or "not mentioned" in normalized
        )
    raise ValueError(f"Unknown LoCoMo category: {category}")


def summarize(rows: list[Json]) -> Json:
    groups: dict[str, list[Json]] = defaultdict(list)
    scored: list[Json] = []
    for row in rows:
        score = official_score(row)
        item = {**row, "official_f1": score}
        scored.append(item)
        groups[str(row.get("question_type", ""))].append(item)
    valid_times = [float(row.get("answer_time_seconds", 0)) for row in scored if not row.get("error")]
    answer_hit_rows = [row for row in scored if row.get("retrieval_answer_hit")]
    return {
        "dataset": "LoCoMo full QA",
        "questions": len(scored),
        "metric": "official_category_aware_qa_f1",
        "mean_f1": float(np.mean([row["official_f1"] for row in scored])) if scored else 0,
        "retrieval_answer_hit_rate": float(np.mean([
            bool(row.get("retrieval_answer_hit")) for row in scored
        ])) if scored else 0,
        "retrieval_evidence_recall": float(np.mean([
            float(row.get("retrieval_evidence_recall", 0)) for row in scored
        ])) if scored else 0,
        "mean_f1_given_answer_hit": float(np.mean([
            row["official_f1"] for row in answer_hit_rows
        ])) if answer_hit_rows else 0,
        "answer_utilization_at_f1_0_5": float(np.mean([
            row["official_f1"] >= 0.5 for row in answer_hit_rows
        ])) if answer_hit_rows else 0,
        "mean_input_tokens": float(np.mean([
            float(row.get("input_tokens", 0)) for row in scored
        ])) if any(row.get("input_tokens") for row in scored) else None,
        "mean_answer_time_seconds": float(np.mean(valid_times)) if valid_times else 0,
        "errors": sum(bool(row.get("error")) for row in scored),
        "by_category": {
            CATEGORY_NAMES.get(category, category): {
                "questions": len(items),
                "mean_f1": float(np.mean([item["official_f1"] for item in items])),
                "retrieval_answer_hit_rate": float(np.mean([
                    bool(item.get("retrieval_answer_hit")) for item in items
                ])),
                "retrieval_evidence_recall": float(np.mean([
                    float(item.get("retrieval_evidence_recall", 0)) for item in items
                ])),
            }
            for category, items in sorted(groups.items())
        },
    }


def condition_text(state: Json) -> str:
    condition = state.get("condition") or {}
    return " | ".join([
        f"subject: {condition.get('subject', '')}",
        f"attribute: {condition.get('attribute', '')}",
        f"condition: {condition.get('context', '')}",
        f"scope: {condition.get('scope', '')}",
    ])


def proposition_text(state: Json) -> str:
    condition = state.get("condition") or {}
    return " | ".join([
        f"subject: {condition.get('subject', '')}",
        f"attribute: {condition.get('attribute', '')}",
        f"value: {state.get('value', '')}",
        f"canonical value: {state.get('canonicalValue', '')}",
    ])


def evidence_text(state: Json) -> str:
    history = state.get("history") or []
    return " | ".join(filter(None, [
        " ".join(str(item.get("evidence", "")) for item in history[-3:]),
        " ".join(str(item.get("createdAt", "")) for item in history[-3:]),
        " ".join(str(item.get("sourceTurnId", "")) for item in history[-3:]),
    ]))


def raw_turns(case: Json) -> list[Json]:
    return [
        turn
        for session in case.get("sessions") or []
        for turn in session.get("turns") or []
    ]


def raw_turn_index(case: Json) -> tuple[list[Json], dict[str, int], dict[int, list[int]]]:
    records: list[Json] = []
    source_index: dict[str, int] = {}
    neighbors: dict[int, list[int]] = {}
    for session in case.get("sessions") or []:
        session_indices: list[int] = []
        for turn in session.get("turns") or []:
            index = len(records)
            records.append(turn)
            session_indices.append(index)
            source_id = str(turn.get("source_id") or "")
            if source_id:
                source_index[source_id] = index
                source_index[source_id.lstrip("D")] = index
        for local_index, global_index in enumerate(session_indices):
            neighbors[global_index] = session_indices[
                max(0, local_index - 1):min(len(session_indices), local_index + 2)
            ]
    return records, source_index, neighbors


def compact_state_line(state: Json, index: int, question: str = "") -> str:
    condition = state.get("condition") or {}
    fields = [
        f"{condition.get('subject', 'unknown')}.{condition.get('attribute', 'unknown')}",
        f"value={state.get('value', '')}",
    ]
    context = str(condition.get("context") or "")
    if context:
        fields.append(f"condition={context}")
    if is_historical_query(question):
        timeline = compact_state_timeline(state)
        if timeline:
            fields.append(f"history={timeline}")
    return f"{index}. " + "; ".join(fields)


def is_historical_query(question: str) -> bool:
    normalized = normalize_answer(question)
    return bool(re.search(
        r"\b(before|after|previously|earlier|formerly|used to|at that time|"
        r"first|last|most recent|originally|prior to|back then)\b",
        normalized,
    ))


def compact_state_timeline(state: Json) -> str:
    rows: list[str] = []
    seen: set[tuple[str, str]] = set()
    for item in state.get("history") or []:
        value = str(item.get("value") or "").strip()
        if not value:
            continue
        created_at = str(item.get("createdAt") or "").strip()
        key = (normalize_answer(value), created_at)
        if key in seen:
            continue
        seen.add(key)
        rows.append(f"[{created_at or 'time_unknown'}] {value}")
    return " -> ".join(rows[-8:])


def raw_evidence_line(turn: Json, index: int) -> str:
    metadata = ", ".join(filter(None, [
        str(turn.get("timestamp") or ""),
        str(turn.get("source_id") or ""),
    ]))
    prefix = f"[{metadata}] " if metadata else ""
    return (
        f"{index}. {prefix}{turn.get('speaker', turn.get('role', 'speaker'))}: "
        f"{turn.get('content', '')}"
    )


def prompt_token_count(tokenizer: Any, question: str, context: str) -> int:
    messages = build_messages({"question": question, "memory_context": context})
    return len(tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
    ))


def fit_hydrated_context(
    tokenizer: Any,
    question: str,
    states: list[Json],
    evidence_turns: list[Json],
    token_budget: int,
) -> tuple[str, list[Json], list[Json], int]:
    state_header = "Retrieved conditional memory states:"
    evidence_header = "Source conversation evidence:"
    state_lines: list[str] = []
    included_states: list[Json] = []
    for state in states:
        candidate_lines = state_lines + [compact_state_line(state, len(state_lines) + 1, question)]
        context = "\n".join([state_header, *candidate_lines])
        if prompt_token_count(tokenizer, question, context) > token_budget:
            break
        state_lines = candidate_lines
        included_states.append(state)

    evidence_lines: list[str] = []
    included_evidence: list[Json] = []
    for turn in evidence_turns:
        candidate_lines = evidence_lines + [raw_evidence_line(turn, len(evidence_lines) + 1)]
        sections = [state_header, *state_lines, "", evidence_header, *candidate_lines]
        context = "\n".join(sections)
        if prompt_token_count(tokenizer, question, context) > token_budget:
            continue
        evidence_lines = candidate_lines
        included_evidence.append(turn)

    sections = [state_header, *state_lines]
    if evidence_lines:
        sections.extend(["", evidence_header, *evidence_lines])
    context = "\n".join(sections)
    return (
        context,
        included_states,
        included_evidence,
        prompt_token_count(tokenizer, question, context),
    )


def hydrated_retrieval_quality(
    retrieval: Any,
    states: list[Json],
    evidence_turns: list[Json],
    snapshot: Json,
    case: Json,
    memory_context: str,
) -> tuple[bool, float]:
    answer = str(case.get("answer", ""))
    answer_hit = retrieval.value_matches_answer(memory_context, answer)
    selected_sources = {
        str(turn.get("source_id", ""))
        for turn in evidence_turns
        if turn.get("source_id")
    }
    selected_sources.update(
        str(turn.get("source_id", "")).lstrip("D")
        for turn in evidence_turns
        if turn.get("source_id")
    )
    evidence_ids = retrieval.normalized_source_ids(case.get("evidence"))
    evidence_recall = (
        len(evidence_ids & selected_sources) / len(evidence_ids)
        if evidence_ids else 1.0
    )
    return answer_hit, evidence_recall


def retrieval_quality(
    retrieval: Any,
    selected: list[Json],
    snapshot: Json | None,
    case: Json,
    mode: str,
) -> tuple[bool, float]:
    answer = str(case.get("answer", ""))
    evidence_ids = retrieval.normalized_source_ids(case.get("evidence"))
    if mode == "raw_turn":
        answer_hit = any(
            retrieval.value_matches_answer(str(item.get("content", "")), answer)
            for item in selected
        )
        selected_sources = {
            str(item.get("source_id", ""))
            for item in selected
            if item.get("source_id")
        }
    else:
        answer_hit = any(retrieval.state_matches_answer(item, answer) for item in selected)
        selected_sources = retrieval.state_source_ids(selected, snapshot or {})
    evidence_recall = (
        len(evidence_ids & selected_sources) / len(evidence_ids)
        if evidence_ids else 1.0
    )
    return answer_hit, evidence_recall


def remapped_trace_state_indices(
    retrieval: Any,
    trace: Json | None,
    state_index: dict[str, int],
    states: list[Json],
    legacy_snapshot: Json | None,
) -> list[int]:
    direct = retrieval.selected_state_indices(trace, state_index)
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


def prepare_rows(args: argparse.Namespace, retrieval: Any) -> list[Json]:
    hydrated_modes = {
        "state_evidence",
        "state_evidence_neighbor",
        "state_evidence_fallback",
    }
    cases = retrieval.load_cases(Path(args.cases_root))
    if args.case_id_file:
        selected_ids = {
            line.strip()
            for line in Path(args.case_id_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        cases = {case_id: case for case_id, case in cases.items() if case_id in selected_ids}
        missing = selected_ids - set(cases)
        if missing:
            raise RuntimeError(f"Case ID file contains {len(missing)} IDs absent from cases root")
    traces = retrieval.load_traces(Path(args.baseline_root))
    planner_traces = (
        retrieval.load_traces(Path(args.planner_root))
        if args.planner_root else {}
    )
    legacy_snapshots = retrieval.load_snapshots(traces)
    snapshots = (
        load_offline_snapshots(Path(args.snapshot_root))
        if args.snapshot_root else legacy_snapshots
    )
    encoder = None
    if args.retrieval_mode not in {"state_bm25", "raw_turn_bm25"}:
        encoder = retrieval.DenseEncoder(
            args.retriever_model,
            args.retriever_device,
            args.retriever_batch_size,
            args.retriever_max_length,
        )
    answer_tokenizer = (
        AutoTokenizer.from_pretrained(
            args.answer_tokenizer_model or args.model,
            local_files_only=True,
        )
        if args.retrieval_mode in hydrated_modes else None
    )
    grouped: dict[str, list[Json]] = defaultdict(list)
    for case in cases.values():
        grouped[str(case["case_id"]).split(":", 1)[0]].append(case)
    rows: list[Json] = []
    conversations = sorted(grouped.items())
    if args.conversation_limit:
        conversations = conversations[:args.conversation_limit]
    for conversation, conversation_cases in conversations:
        if args.question_limit_per_conversation:
            conversation_cases = conversation_cases[:args.question_limit_per_conversation]
        snapshot = snapshots.get(conversation)
        if not snapshot:
            raise RuntimeError(f"Missing persisted state snapshot for {conversation}")
        states = snapshot.get("states") or []
        legacy_snapshot = legacy_snapshots.get(conversation)
        questions = [str(case.get("question", "")) for case in conversation_cases]
        if args.retrieval_mode in {"raw_turn", "raw_turn_bm25"}:
            records = raw_turns(conversation_cases[0])
            documents = [
                " | ".join(filter(None, [
                    f"speaker: {turn.get('speaker', turn.get('role', ''))}",
                    f"time: {turn.get('timestamp', '')}",
                    f"source: {turn.get('source_id', '')}",
                    f"content: {turn.get('content', '')}",
                ]))
                for turn in records
            ]
            if args.retrieval_mode == "raw_turn_bm25":
                bm25 = retrieval.Bm25Index(documents)
            else:
                if encoder is None:
                    raise RuntimeError("Dense encoder was not initialized")
                vectors = encoder.encode(documents + questions)
                item_vectors = vectors[: len(records)]
                query_vectors = vectors[len(records):]
        elif args.retrieval_mode == "fielded_state":
            condition_documents = [condition_text(state) for state in states]
            proposition_documents = [proposition_text(state) for state in states]
            evidence_documents = [evidence_text(state) for state in states]
            if encoder is None:
                raise RuntimeError("Dense encoder was not initialized")
            vectors = encoder.encode(
                condition_documents + proposition_documents + evidence_documents + questions
            )
            state_count = len(states)
            condition_vectors = vectors[:state_count]
            proposition_vectors = vectors[state_count:state_count * 2]
            evidence_vectors = vectors[state_count * 2:state_count * 3]
            query_vectors = vectors[state_count * 3:]
        else:
            documents = [retrieval.linearize_state(state) for state in states]
            if args.retrieval_mode == "state_bm25":
                bm25 = retrieval.Bm25Index(documents)
            else:
                if encoder is None:
                    raise RuntimeError("Dense encoder was not initialized")
                vectors = encoder.encode(documents + questions)
                item_vectors = vectors[: len(states)]
                query_vectors = vectors[len(states):]
                if args.retrieval_mode == "hybrid_state" or args.retrieval_mode in hydrated_modes:
                    bm25 = retrieval.Bm25Index(documents)
                    state_index = {
                        str(state.get("stateKey", "")): index
                        for index, state in enumerate(states)
                    }
                if args.retrieval_mode in hydrated_modes:
                    records, source_index, neighbors = raw_turn_index(conversation_cases[0])
                    raw_documents = [
                        " | ".join(filter(None, [
                            f"speaker: {turn.get('speaker', turn.get('role', ''))}",
                            f"time: {turn.get('timestamp', '')}",
                            f"source: {turn.get('source_id', '')}",
                            f"content: {turn.get('content', '')}",
                        ]))
                        for turn in records
                    ]
                    raw_bm25 = retrieval.Bm25Index(raw_documents)
        for offset, case in enumerate(conversation_cases):
            input_tokens: int | None = None
            included_evidence_ids: list[str] = []
            hydrated_quality_computed = False
            if args.retrieval_mode == "fielded_state":
                candidate_k = min(args.field_candidate_k, len(states))
                branches = [
                    (retrieval.rank_scores(vectors_ @ query_vectors[offset])[:candidate_k], 1.0)
                    for vectors_ in (condition_vectors, proposition_vectors, evidence_vectors)
                ]
                fused = retrieval.reciprocal_rank_scores(len(states), branches)
                ranking = retrieval.rank_scores(fused)
                selected = [states[index] for index in ranking[: args.top_k]]
                memory_context = build_memory_context(selected)
                selected_ids = [str(state.get("stateKey", "")) for state in selected]
            elif args.retrieval_mode == "raw_turn":
                ranking = retrieval.rank_scores(item_vectors @ query_vectors[offset])
                selected = [records[index] for index in ranking[: args.top_k]]
                memory_context = build_raw_context(selected)
                selected_ids = [str(turn.get("source_id", "")) for turn in selected]
            elif args.retrieval_mode == "raw_turn_bm25":
                ranking = retrieval.rank_scores(
                    bm25.scores(str(case.get("question", "")))
                )
                selected = [records[index] for index in ranking[: args.top_k]]
                memory_context = build_raw_context(selected)
                selected_ids = [str(turn.get("source_id", "")) for turn in selected]
            elif args.retrieval_mode == "state_bm25":
                ranking = retrieval.rank_scores(
                    bm25.scores(str(case.get("question", "")))
                )
                selected = [states[index] for index in ranking[: args.top_k]]
                memory_context = build_memory_context(selected)
                selected_ids = [str(state.get("stateKey", "")) for state in selected]
            elif args.retrieval_mode in hydrated_modes:
                dense_ranking = retrieval.rank_scores(
                    item_vectors @ query_vectors[offset]
                )[: args.dense_k]
                lexical_ranking = retrieval.rank_scores(
                    bm25.scores(str(case.get("question", "")))
                )[: args.lexical_k]
                case_id = str(case.get("case_id", ""))
                program_ranking = remapped_trace_state_indices(
                    retrieval,
                    traces.get(case_id),
                    state_index,
                    states,
                    legacy_snapshot,
                )
                planner_ranking = remapped_trace_state_indices(
                    retrieval,
                    planner_traces.get(case_id),
                    state_index,
                    states,
                    legacy_snapshot,
                )
                fused_scores = retrieval.reciprocal_rank_scores(
                    len(states),
                    [
                        (program_ranking, 1.0),
                        (dense_ranking, 1.0),
                        (lexical_ranking, 0.8),
                        (planner_ranking, 0.35),
                    ],
                )
                state_ranking = retrieval.rank_scores(fused_scores)
                selected_states = [
                    states[index] for index in state_ranking[: args.top_k]
                ]

                raw_scores = raw_bm25.scores(str(case.get("question", "")))
                source_ids = retrieval.state_source_ids(selected_states, snapshot)
                direct_indices = {
                    source_index[source_id]
                    for source_id in source_ids
                    if source_id in source_index
                }
                neighbor_indices: set[int] = set()
                if args.retrieval_mode != "state_evidence":
                    for direct_index in direct_indices:
                        neighbor_indices.update(neighbors.get(direct_index, []))
                    neighbor_indices.difference_update(direct_indices)

                def ranked_subset(indices: set[int]) -> list[int]:
                    return sorted(indices, key=lambda index: (-raw_scores[index], index))

                evidence_ranking = ranked_subset(direct_indices)
                evidence_ranking.extend(ranked_subset(neighbor_indices))
                if args.retrieval_mode == "state_evidence_fallback":
                    seen = set(evidence_ranking)
                    evidence_ranking.extend(
                        index
                        for index in retrieval.rank_scores(raw_scores)[:args.fallback_k]
                        if index not in seen
                    )
                evidence_turns = [records[index] for index in evidence_ranking]
                if answer_tokenizer is None:
                    raise RuntimeError("Answer tokenizer was not initialized")
                (
                    memory_context,
                    selected,
                    included_evidence,
                    input_tokens,
                ) = fit_hydrated_context(
                    answer_tokenizer,
                    str(case.get("question", "")),
                    selected_states,
                    evidence_turns,
                    args.input_token_budget,
                )
                selected_ids = [
                    str(state.get("stateKey", "")) for state in selected
                ]
                included_evidence_ids = [
                    str(turn.get("source_id", ""))
                    for turn in included_evidence
                    if turn.get("source_id")
                ]
                answer_hit, evidence_recall = hydrated_retrieval_quality(
                    retrieval,
                    selected,
                    included_evidence,
                    snapshot,
                    case,
                    memory_context,
                )
                hydrated_quality_computed = True
            elif args.retrieval_mode == "hybrid_state":
                dense_ranking = retrieval.rank_scores(
                    item_vectors @ query_vectors[offset]
                )[: args.dense_k]
                lexical_ranking = retrieval.rank_scores(
                    bm25.scores(str(case.get("question", "")))
                )[: args.lexical_k]
                case_id = str(case.get("case_id", ""))
                program_ranking = remapped_trace_state_indices(
                    retrieval,
                    traces.get(case_id),
                    state_index,
                    states,
                    legacy_snapshot,
                )
                planner_ranking = remapped_trace_state_indices(
                    retrieval,
                    planner_traces.get(case_id),
                    state_index,
                    states,
                    legacy_snapshot,
                )
                fused_scores = retrieval.reciprocal_rank_scores(
                    len(states),
                    [
                        (program_ranking, 1.0),
                        (dense_ranking, 1.0),
                        (lexical_ranking, 0.8),
                        (planner_ranking, 0.35),
                    ],
                )
                ranking = retrieval.rank_scores(fused_scores)
                selected = [states[index] for index in ranking[: args.top_k]]
                memory_context = build_memory_context(selected)
                selected_ids = [str(state.get("stateKey", "")) for state in selected]
            else:
                ranking = retrieval.rank_scores(item_vectors @ query_vectors[offset])
                selected = [states[index] for index in ranking[: args.top_k]]
                memory_context = build_memory_context(selected)
                selected_ids = [str(state.get("stateKey", "")) for state in selected]
            if not hydrated_quality_computed:
                answer_hit, evidence_recall = retrieval_quality(
                    retrieval,
                    selected,
                    snapshot,
                    case,
                    "raw_turn" if args.retrieval_mode.startswith("raw_turn") else args.retrieval_mode,
                )
            rows.append({
                "case_id": str(case["case_id"]),
                "question_type": str(case.get("question_type", "")),
                "question": str(case.get("question", "")),
                "answer": str(case.get("answer", "")),
                "evidence": case.get("evidence") or [],
                "retrieval_method": args.retrieval_mode,
                "retrieval_top_k": args.top_k,
                "retrieved_item_ids": selected_ids,
                "retrieved_evidence_ids": included_evidence_ids,
                "retrieval_answer_hit": answer_hit,
                "retrieval_evidence_recall": evidence_recall,
                "input_tokens": input_tokens,
                "memory_context": memory_context,
            })
        print(
            f"[locomo-dense-answer] prepared {conversation} "
            f"questions={len(conversation_cases)} mode={args.retrieval_mode} "
            f"items={len(records) if args.retrieval_mode.startswith('raw_turn') else len(states)}",
            flush=True,
        )
    return rows


def read_jsonl(path: Path) -> list[Json]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: Json) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fit_prepared_context_to_budget(
    tokenizer: Any,
    row: Json,
    token_budget: int,
) -> str:
    """Keep high-priority leading blocks while trimming fallback lines."""
    context = str(row.get("memory_context", ""))
    lines = context.splitlines()
    while lines:
        candidate = "\n".join(lines).strip()
        messages = build_messages({**row, "memory_context": candidate})
        tokens = len(tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        ))
        if tokens <= token_budget:
            return candidate
        lines.pop()
    return ""


def load_offline_snapshots(root: Path) -> dict[str, Json]:
    snapshots: dict[str, Json] = {}
    for snapshot_path in sorted(root.glob("conv-*.json")):
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        if not snapshot.get("facts"):
            snapshot["facts"] = [
                *(snapshot.get("sourceFacts") or []),
                *(snapshot.get("derivedFacts") or []),
            ]
        snapshots[snapshot_path.stem] = snapshot
    if not snapshots:
        raise RuntimeError(f"No conv-*.json snapshots found in {root}")
    return snapshots


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    retrieval = load_retrieval_module()
    contexts_path = output_dir / "contexts.jsonl"
    if args.contexts_from:
        rows = read_jsonl(Path(args.contexts_from))
        if args.case_id_file:
            selected_ids = {
                line.strip()
                for line in Path(args.case_id_file).read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
            rows = [row for row in rows if str(row.get("case_id", "")) in selected_ids]
        tokenizer = AutoTokenizer.from_pretrained(
            args.answer_tokenizer_model or args.model,
            local_files_only=True,
        )
        for row in rows:
            row["memory_context"] = fit_prepared_context_to_budget(
                tokenizer,
                row,
                args.input_token_budget,
            )
            row["input_tokens"] = len(tokenizer.apply_chat_template(
                build_messages(row),
                tokenize=True,
                add_generation_prompt=True,
            ))
        with contexts_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    elif contexts_path.exists():
        rows = read_jsonl(contexts_path)
    else:
        rows = prepare_rows(args, retrieval)
        with contexts_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if args.retrieval_mode == "query_executor" and any(not row.get("input_tokens") for row in rows):
        tokenizer = AutoTokenizer.from_pretrained(
            args.answer_tokenizer_model or args.model,
            local_files_only=True,
        )
        for row in rows:
            row["memory_context"] = fit_prepared_context_to_budget(
                tokenizer,
                row,
                args.input_token_budget,
            )
            row["input_tokens"] = len(tokenizer.apply_chat_template(
                build_messages(row),
                tokenize=True,
                add_generation_prompt=True,
            ))
    if args.prepare_only:
        print(json.dumps({
            "prepared_rows": len(rows),
            "output": str(contexts_path),
            "input_token_budget": args.input_token_budget,
        }, ensure_ascii=False, indent=2), flush=True)
        return
    predictions_path = output_dir / "predictions.jsonl"
    answered = asyncio.run(run_answers(args, rows, predictions_path))
    summary = {
        **summarize(answered),
        "model": args.model,
        "answer_tokenizer_model": args.answer_tokenizer_model or args.model,
        "endpoints": [value.strip() for value in args.endpoint.split(",") if value.strip()],
        "retriever_model": args.retriever_model,
        "retriever_device": args.retriever_device,
        "retrieval_mode": args.retrieval_mode,
        "retrieval_top_k": "dynamic_by_operation" if args.retrieval_mode == "query_executor" else args.top_k,
        "field_candidate_k": args.field_candidate_k,
        "dense_k": args.dense_k,
        "lexical_k": args.lexical_k,
        "fallback_k": args.fallback_k,
        "input_token_budget": args.input_token_budget,
        "planner_root": args.planner_root,
        "snapshot_root": args.snapshot_root,
        "case_id_file": args.case_id_file,
        "contexts_from": args.contexts_from,
        "state_regeneration": False,
    }
    write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
