#!/usr/bin/env python3
"""Aggregate CPMem LoCoMo predictions produced by per-conversation queues."""

from __future__ import annotations

import argparse
import json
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    prediction_paths: list[Path] = []
    for root in args.run_root:
        prediction_paths.extend(Path(root).resolve().rglob("predictions.jsonl"))

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in sorted(prediction_paths):
        for row in read_jsonl(path):
            case_id = str(row.get("case_id", ""))
            if not case_id or case_id in seen:
                continue
            seen.add(case_id)
            rows.append(row)

    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_category[str(row.get("question_type", "unknown"))].append(row)

    summary = {
        "metric": "locomo_official_qa_f1",
        "run_roots": [str(Path(root).resolve()) for root in args.run_root],
        "completed_conversations": sorted({row["case_id"].split(":", 1)[0] for row in rows}),
        "overall": summarize(rows),
        "overall_without_adversarial": summarize([row for row in rows if str(row.get("question_type")) != "5"]),
        "by_category": {
            CATEGORY_NAMES.get(category, category): summarize(category_rows)
            for category, category_rows in sorted(by_category.items())
        },
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    structured = [row for row in rows if row.get("structured_state_count") is not None]
    return {
        "total": total,
        "mean_f1": sum(float(row.get("token_f1", 0)) for row in rows) / max(1, total),
        "threshold_accuracy": sum(bool(row.get("correct")) for row in rows) / max(1, total),
        "errors": sum(bool(row.get("error")) for row in rows),
        "mean_state_count": sum(float(row.get("structured_state_count", 0)) for row in structured) / max(1, len(structured)),
        "mean_retrieved_count": sum(float(row.get("structured_retrieved_count", 0)) for row in structured) / max(1, len(structured)),
        "answer_in_state_rate": sum(bool(row.get("structured_gold_in_state")) for row in structured) / max(1, len(structured)),
        "answer_in_retrieved_rate": sum(bool(row.get("structured_gold_in_retrieved")) for row in structured) / max(1, len(structured)),
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


if __name__ == "__main__":
    main()
