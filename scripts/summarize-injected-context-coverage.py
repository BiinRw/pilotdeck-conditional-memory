#!/usr/bin/env python3
"""Measure answer coverage against the context text actually sent to the answer model."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def normalize(value: str) -> str:
    return " ".join(re.findall(
        r"[a-z0-9\u00c0-\u024f\u0400-\u04ff\u4e00-\u9fff]+",
        value.lower(),
    ))


def value_matches(value: str, answer: str) -> bool:
    left, right = normalize(value), normalize(answer)
    if not left or not right:
        return False
    if left == right or left in right or right in left:
        return True
    left_digits = "".join(character for character in left if character.isdigit())
    right_digits = "".join(character for character in right if character.isdigit())
    return len(left_digits) >= 5 and left_digits == right_digits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--category")
    parser.add_argument("--context-key", default="memory_context")
    parser.add_argument("--compare")
    args = parser.parse_args()

    rows: list[dict[str, Any]] = [
        json.loads(line)
        for line in Path(args.input).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.category is not None:
        rows = [row for row in rows if str(row.get("question_type", "")) == args.category]
    hits = sum(value_matches(str(row.get(args.context_key, "")), str(row.get("answer", ""))) for row in rows)
    evidence = [float(row.get("retrieval_evidence_recall", 0)) for row in rows]
    summary: dict[str, Any] = {
        "input": str(Path(args.input).resolve()),
        "category": args.category,
        "context_key": args.context_key,
        "questions": len(rows),
        "answer_in_actual_context": hits,
        "answer_in_actual_context_rate": hits / len(rows) if rows else 0,
        "mean_evidence_recall": sum(evidence) / len(evidence) if evidence else 0,
    }
    if args.compare:
        comparison_rows = [
            json.loads(line)
            for line in Path(args.compare).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        comparison_by_id = {str(row.get("case_id", "")): row for row in comparison_rows}
        transitions = {"miss_to_hit": 0, "hit_to_miss": 0, "both_hit": 0, "both_miss": 0}
        historical = {"questions": 0, "miss_to_hit": 0, "hit_to_miss": 0, "both_hit": 0, "both_miss": 0}
        for row in rows:
            other = comparison_by_id.get(str(row.get("case_id", "")))
            if not other:
                continue
            current_hit = value_matches(str(row.get(args.context_key, "")), str(row.get("answer", "")))
            other_hit = value_matches(str(other.get(args.context_key, "")), str(other.get("answer", "")))
            label = "both_hit" if current_hit and other_hit else "miss_to_hit" if current_hit else "hit_to_miss" if other_hit else "both_miss"
            transitions[label] += 1
            if "history=" in str(row.get(args.context_key, "")):
                historical["questions"] += 1
                historical[label] += 1
        summary["comparison"] = {
            "other": str(Path(args.compare).resolve()),
            "transitions_from_other_to_input": transitions,
            "history_rendered_subset": historical,
        }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
