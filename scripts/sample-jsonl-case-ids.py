#!/usr/bin/env python3
"""Persist a reproducible random sample of case IDs from JSONL rows."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20260904)
    parser.add_argument("--id-key", default="case_id")
    parser.add_argument("--category-key", default="question_type")
    parser.add_argument("--category-value")
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in Path(args.input).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.category_value is not None:
        rows = [
            row for row in rows
            if str(row.get(args.category_key, "")) == args.category_value
        ]
    if args.size > len(rows):
        raise ValueError(f"Requested {args.size} rows from a population of {len(rows)}")
    sampled = random.Random(args.seed).sample(rows, args.size)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(f"{row[args.id_key]}\n" for row in sampled),
        encoding="utf-8",
    )
    print(json.dumps({
        "population": len(rows),
        "sample_size": len(sampled),
        "seed": args.seed,
        "category_filter": args.category_value,
        "category_counts": dict(sorted(Counter(
            str(row.get(args.category_key, "")) for row in sampled
        ).items())),
        "output": str(output.resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
