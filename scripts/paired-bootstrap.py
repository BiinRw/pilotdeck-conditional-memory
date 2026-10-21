#!/usr/bin/env python3
"""Paired bootstrap confidence interval for JSONL prediction metrics."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import random
import re
import string
from itertools import product
from pathlib import Path
from statistics import mean
from typing import Any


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
    same = sum((Counter(prediction_tokens) & Counter(ground_truth_tokens)).values())
    if same == 0:
        return 0.0
    precision = same / len(prediction_tokens)
    recall = same / len(ground_truth_tokens)
    return 2 * precision * recall / (precision + recall)


def locomo_official_f1(row: dict[str, Any]) -> float:
    category = str(row.get("question_type", ""))
    prediction = str(row.get("hypothesis", ""))
    answer = str(row.get("answer", ""))
    if category == "1":
        predictions = [item.strip() for item in prediction.split(",")]
        answers = [item.strip() for item in answer.split(",")]
        return mean(max(token_f1(candidate, gold) for candidate in predictions) for gold in answers)
    if category == "3":
        answer = answer.split(";", 1)[0].strip()
    if category in {"2", "3", "4"}:
        return token_f1(prediction, answer)
    if category == "5":
        normalized = prediction.lower()
        return float("no information available" in normalized or "not mentioned" in normalized)
    raise ValueError(f"Unknown LoCoMo category: {category}")


def metric(row: dict[str, Any], key: str) -> float:
    if key in row:
        return float(row[key])
    if key == "official_f1":
        return locomo_official_f1(row)
    raise KeyError(f"Metric {key!r} is absent from row {row.get('case_id', '<unknown>')}")


def rows(path_expression: str, id_key: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for value in path_expression.split(","):
        path = Path(value.strip())
        parsed = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        result.update({str(row[id_key]): row for row in parsed})
    return result


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True)
    parser.add_argument("--b", required=True)
    parser.add_argument("--id-key", default="case_id")
    parser.add_argument("--metric-key", required=True)
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260904)
    parser.add_argument("--exclude-category")
    parser.add_argument("--category-key", default="question_type")
    parser.add_argument("--include-id-file")
    parser.add_argument("--cluster-prefix-separator")
    parser.add_argument("--hierarchical", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    a = rows(args.a, args.id_key)
    b = rows(args.b, args.id_key)
    shared = sorted(a.keys() & b.keys())
    if args.include_id_file:
        included = {
            line.strip()
            for line in Path(args.include_id_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        shared = [key for key in shared if key in included]
    if args.exclude_category is not None:
        shared = [key for key in shared if str(a[key].get(args.category_key, "")) != args.exclude_category]
    pairs = [(metric(a[key], args.metric_key), metric(b[key], args.metric_key)) for key in shared]
    if not pairs:
        raise RuntimeError("No paired rows")

    differences = [left - right for left, right in pairs]
    rng = random.Random(args.seed)
    bootstrap = []
    cluster_details: dict[str, Any] = {}
    if args.cluster_prefix_separator:
        grouped: dict[str, list[float]] = {}
        for key, difference in zip(shared, differences, strict=True):
            cluster = key.split(args.cluster_prefix_separator, 1)[0]
            grouped.setdefault(cluster, []).append(difference)
        cluster_ids = sorted(grouped)
        for _ in range(args.samples):
            sampled: list[float] = []
            for _ in cluster_ids:
                values = grouped[cluster_ids[rng.randrange(len(cluster_ids))]]
                if args.hierarchical:
                    sampled.extend(values[rng.randrange(len(values))] for _ in values)
                else:
                    sampled.extend(values)
            bootstrap.append(mean(sampled))
        cluster_means = [mean(grouped[cluster]) for cluster in cluster_ids]
        observed_cluster_macro = mean(cluster_means)
        sign_flip_values = [
            mean(sign * value for sign, value in zip(signs, cluster_means, strict=True))
            for signs in product((-1, 1), repeat=len(cluster_means))
        ]
        exact_p = sum(abs(value) >= abs(observed_cluster_macro) for value in sign_flip_values) / len(sign_flip_values)
        cluster_details = {
            "bootstrap_unit": "conversation_then_question" if args.hierarchical else "conversation",
            "cluster_count": len(cluster_ids),
            "cluster_sizes": {cluster: len(grouped[cluster]) for cluster in cluster_ids},
            "cluster_mean_differences": {cluster: mean(grouped[cluster]) for cluster in cluster_ids},
            "cluster_macro_mean_difference": observed_cluster_macro,
            "exact_cluster_sign_flip_p_two_sided": exact_p,
        }
    else:
        for _ in range(args.samples):
            bootstrap.append(mean(differences[rng.randrange(len(differences))] for _ in pairs))

    result = {
        "method_a": args.a,
        "method_b": args.b,
        "metric": args.metric_key,
        "paired_rows": len(pairs),
        "mean_a": mean(left for left, _ in pairs),
        "mean_b": mean(right for _, right in pairs),
        "mean_difference_a_minus_b": mean(differences),
        "ci_method": "paired nonparametric percentile bootstrap",
        "confidence_level": 0.95,
        "ci_lower": percentile(bootstrap, 0.025),
        "ci_upper": percentile(bootstrap, 0.975),
        "bootstrap_samples": args.samples,
        "seed": args.seed,
        "wins": sum(value > 0 for value in differences),
        "ties": sum(value == 0 for value in differences),
        "losses": sum(value < 0 for value in differences),
        **cluster_details,
        **({"excluded_category": args.exclude_category} if args.exclude_category is not None else {}),
        **({"included_id_file": args.include_id_file} if args.include_id_file else {}),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
