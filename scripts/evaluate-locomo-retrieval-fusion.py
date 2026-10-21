#!/usr/bin/env python3
"""Offline LoCoMo retrieval fusion over persisted CPMem traces and states."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


CATEGORY_NAMES = {
    "1": "multi_hop",
    "2": "temporal",
    "3": "open_domain",
    "4": "single_hop",
    "5": "adversarial",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--planner-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--planner-weight", type=float, default=0.35)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_traces(root: Path) -> dict[str, dict[str, Any]]:
    traces: dict[str, dict[str, Any]] = {}
    for path in sorted(root.glob("gpu*/conv-*/traces.jsonl")):
        for row in read_jsonl(path):
            traces[str(row["case_id"])] = row
    return traces


def snapshot_path(trace: dict[str, Any]) -> Path | None:
    build = trace.get("structured_memory_build") or {}
    value = build.get("snapshotPath")
    return Path(value) if value else None


def load_states_by_conversation(
    traces: dict[str, dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    paths: dict[str, Path] = {}
    for case_id, trace in traces.items():
        path = snapshot_path(trace)
        if path:
            paths[case_id.split(":", 1)[0]] = path

    result: dict[str, dict[str, dict[str, Any]]] = {}
    for conversation, path in paths.items():
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        result[conversation] = {
            str(state["stateKey"]): state for state in payload.get("states", [])
        }
    return result


def selected_items(trace: dict[str, Any]) -> list[dict[str, Any]]:
    memory_context = trace.get("memory_context") or {}
    return [
        item
        for item in memory_context.get("selectedMemories", [])
        if item.get("source") == "structured_memory_state" and item.get("id")
    ]


def fuse_candidates(
    baseline: list[dict[str, Any]],
    planner: list[dict[str, Any]],
    budget: int,
    planner_weight: float,
) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for rank, item in enumerate(baseline, start=1):
        by_id[str(item["id"])] = {
            **item,
            "baseline_rank": rank,
            "planner_rank": None,
        }
    for rank, item in enumerate(planner, start=1):
        key = str(item["id"])
        if key in by_id:
            by_id[key]["planner_rank"] = rank
        else:
            by_id[key] = {
                **item,
                "baseline_rank": None,
                "planner_rank": rank,
            }

    def score(item: dict[str, Any]) -> tuple[float, int, int]:
        baseline_rank = item["baseline_rank"]
        planner_rank = item["planner_rank"]
        value = 0.0
        if baseline_rank is not None:
            value += 1.0 / (60 + baseline_rank)
        if planner_rank is not None:
            value += planner_weight / (60 + planner_rank)
        # Agreement is evidence that two independently formed queries found the same state.
        agreement = int(baseline_rank is not None and planner_rank is not None)
        best_rank = min(rank for rank in (baseline_rank, planner_rank) if rank is not None)
        return value, agreement, -best_rank

    ranked = sorted(by_id.values(), key=score, reverse=True)
    # Never give the fusion branch less capacity than the original branch.
    final_budget = max(max(1, budget), len(baseline))
    return ranked[:final_budget]


def union_candidates(
    baseline: list[dict[str, Any]],
    planner: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in [*baseline, *planner]:
        key = str(item["id"])
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def normalize_text(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9\u00c0-\u024f\u0400-\u04ff\u4e00-\u9fff]+", value.lower()))


def value_matches_answer(value: str | None, answer: str) -> bool:
    left = normalize_text(value or "")
    right = normalize_text(answer)
    if not left or not right:
        return False
    if left == right or left in right or right in left:
        return True
    left_digits = re.sub(r"\D", "", left)
    right_digits = re.sub(r"\D", "", right)
    return len(left_digits) >= 5 and left_digits == right_digits


def state_matches_answer(state: dict[str, Any], answer: str) -> bool:
    if value_matches_answer(state.get("value"), answer):
        return True
    if value_matches_answer(state.get("canonicalValue"), answer):
        return True
    for history in state.get("history", []):
        if value_matches_answer(history.get("value"), answer):
            return True
        if value_matches_answer(history.get("canonicalValue"), answer):
            return True
        if value_matches_answer(history.get("evidence"), answer):
            return True
    return False


def candidates_hit(
    candidates: list[dict[str, Any]],
    state_variants: list[dict[str, dict[str, Any]]],
    answer: str,
) -> bool:
    return any(
        state_matches_answer(states[str(item["id"])], answer)
        for item in candidates
        for states in state_variants
        if str(item["id"]) in states
    )


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    methods = ["baseline", "planner", "union", "fusion"]
    result: dict[str, Any] = {"total": total}
    for method in methods:
        hits = sum(bool(row[f"{method}_hit"]) for row in rows)
        result[method] = {
            "hits": hits,
            "hit_rate": hits / max(1, total),
            "mean_candidates": sum(row[f"{method}_count"] for row in rows) / max(1, total),
        }
    return result


def main() -> None:
    args = parse_args()
    baseline_traces = load_traces(Path(args.baseline_root))
    planner_traces = load_traces(Path(args.planner_root))
    baseline_states_by_conversation = load_states_by_conversation(baseline_traces)
    planner_states_by_conversation = load_states_by_conversation(planner_traces)

    rows: list[dict[str, Any]] = []
    missing_state_keys = 0
    paired_ids = sorted(set(baseline_traces) & set(planner_traces))
    for case_id in paired_ids:
        baseline_trace = baseline_traces[case_id]
        planner_trace = planner_traces[case_id]
        prediction = planner_trace.get("prediction") or {}
        answer = str(prediction.get("answer", ""))
        category = str(prediction.get("question_type", "unknown"))
        conversation = case_id.split(":", 1)[0]
        baseline_states = baseline_states_by_conversation.get(conversation, {})
        planner_states = planner_states_by_conversation.get(conversation, {})
        baseline = selected_items(baseline_trace)
        planner = selected_items(planner_trace)
        union = union_candidates(baseline, planner)
        fusion = fuse_candidates(baseline, planner, args.budget, args.planner_weight)
        missing_state_keys += sum(
            1
            for item in union
            if str(item["id"]) not in baseline_states and str(item["id"]) not in planner_states
        )
        rows.append({
            "case_id": case_id,
            "category": category,
            "baseline_hit": candidates_hit(baseline, [baseline_states], answer),
            "planner_hit": candidates_hit(planner, [planner_states], answer),
            "union_hit": candidates_hit(union, [baseline_states, planner_states], answer),
            "fusion_hit": candidates_hit(fusion, [baseline_states, planner_states], answer),
            "baseline_count": len(baseline),
            "planner_count": len(planner),
            "union_count": len(union),
            "fusion_count": len(fusion),
        })

    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)
    summary = {
        "metric": "locomo_offline_answer_in_retrieved_state",
        "baseline_root": str(Path(args.baseline_root).resolve()),
        "planner_root": str(Path(args.planner_root).resolve()),
        "fusion": {
            "budget": args.budget,
            "planner_weight": args.planner_weight,
            "policy": "weighted_rrf_with_original_branch_capacity_floor",
        },
        "paired_cases": len(rows),
        "missing_state_keys": missing_state_keys,
        "overall": summarize(rows),
        "without_adversarial": summarize([
            row for row in rows if row["category"] != "5"
        ]),
        "by_category": {
            CATEGORY_NAMES.get(category, category): summarize(category_rows)
            for category, category_rows in sorted(by_category.items())
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
