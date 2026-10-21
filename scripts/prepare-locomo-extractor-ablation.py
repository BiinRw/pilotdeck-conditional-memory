#!/usr/bin/env python3
"""Build a deterministic, evidence-contained LoCoMo extraction ablation."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


Json = dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--session-count", type=int, default=4)
    parser.add_argument("--questions-per-category", type=int, default=4)
    return parser.parse_args()


def read_rows(path: Path) -> list[Json]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    args = parse_args()
    rows = read_rows(Path(args.input))
    if not rows:
        raise ValueError("Input contains no LoCoMo cases")

    retained_sessions = rows[0]["sessions"][: args.session_count]
    retained_sources = {
        str(turn.get("source_id", ""))
        for session in retained_sessions
        for turn in session.get("turns", [])
        if turn.get("source_id")
    }
    grouped: dict[str, list[Json]] = defaultdict(list)
    for row in rows:
        evidence = {
            str(value)
            for value in row.get("evidence", [])
            if isinstance(value, str)
        }
        if evidence and evidence.issubset(retained_sources):
            grouped[str(row.get("question_type", ""))].append(row)

    selected: list[Json] = []
    for category in ("1", "2", "3", "4", "5"):
        selected.extend(grouped[category][: args.questions_per_category])
    selected.sort(key=lambda row: int(str(row["case_id"]).rsplit(":", 1)[-1]))

    history_turn_count = sum(
        len(session.get("turns", [])) for session in retained_sessions
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in selected:
            trimmed = {
                **row,
                "sessions": retained_sessions,
                "history_turn_count": history_turn_count,
            }
            handle.write(json.dumps(trimmed, ensure_ascii=False) + "\n")

    counts = {
        category: sum(
            str(row.get("question_type", "")) == category for row in selected
        )
        for category in ("1", "2", "3", "4", "5")
    }
    print(json.dumps({
        "questions": len(selected),
        "history_turns": history_turn_count,
        "sessions": args.session_count,
        "category_counts": counts,
        "output": str(output.resolve()),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
