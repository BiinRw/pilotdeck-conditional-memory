#!/usr/bin/env python3
"""Evaluate Task 2 state-transition decisions independently of final memory wording."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
import re
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normalize(value: Any) -> str:
    return " ".join(re.findall(r"[\w]+", str(value or "").lower(), flags=re.UNICODE))


def value_similarity(left: str, right: str) -> float:
    a, b = normalize(left), normalize(right)
    a_tokens, b_tokens = set(a.split()), set(b.split())
    jaccard = len(a_tokens & b_tokens) / len(a_tokens | b_tokens) if a_tokens and b_tokens else 0.0
    return 0.6 * jaccard + 0.4 * SequenceMatcher(None, a, b).ratio()


def base_memory_id(memory_id: str) -> str:
    return memory_id.removesuffix("_updated")


def safe_div(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": safe_div(2 * precision * recall, precision + recall),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--diagnostics", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--value-threshold", type=float, default=0.30)
    args = parser.parse_args()

    inputs = {row["benchmark_id"]: row for row in read_jsonl(Path(args.input))}
    references = {row["benchmark_id"]: row for row in read_jsonl(Path(args.reference))}
    diagnostics = {row["session_id"]: row for row in read_jsonl(Path(args.diagnostics))}
    ids = sorted(inputs.keys() & references.keys() & diagnostics.keys())

    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    class_counts: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    update_value_scores: list[float] = []
    update_value_hits = 0
    gold_new_total = 0
    predicted_new_total = 0
    matched_new_value_total = 0
    rows_with_new = 0

    for benchmark_id in ids:
        input_row = inputs[benchmark_id]
        gold_items = (references[benchmark_id].get("gold") or {}).get("answer") or []
        diag = diagnostics[benchmark_id]
        plan = diag.get("task2_update_plan") or {}
        old_items = (input_row.get("input") or {}).get("memory") or []
        old_ids = {str(item.get("memory_id", "")) for item in old_items if item.get("memory_id")}
        gold_by_id = {str(item.get("memory_id", "")): item for item in gold_items}

        gold_actions: dict[str, str] = {}
        for old_id in old_ids:
            if f"{old_id}_updated" in gold_by_id:
                gold_actions[old_id] = "update"
            elif old_id in gold_by_id:
                gold_actions[old_id] = "keep"
            else:
                gold_actions[old_id] = "delete"

        predicted_actions: dict[str, list[str]] = defaultdict(list)
        replacement_by_target: dict[str, dict[str, Any]] = {}
        for old_id in plan.get("keep_memory_ids") or []:
            predicted_actions[str(old_id)].append("keep")
        for item in plan.get("replace_memory_items") or []:
            target = str(item.get("target_memory_id", ""))
            if target:
                predicted_actions[target].append("update")
                replacement_by_target[target] = item.get("memory_item") or {}
        for old_id in plan.get("delete_memory_ids") or []:
            predicted_actions[str(old_id)].append("delete")

        session_correct = 0
        action_rows = []
        for old_id, gold_action in sorted(gold_actions.items()):
            actions = predicted_actions.get(old_id, [])
            predicted_action = actions[0] if len(actions) == 1 else "missing" if not actions else "ambiguous"
            confusion[gold_action][predicted_action] += 1
            class_counts[gold_action] += 1
            session_correct += int(predicted_action == gold_action)
            action_rows.append({"memory_id": old_id, "gold": gold_action, "predicted": predicted_action})

            if gold_action == "update":
                gold_item = gold_by_id.get(f"{old_id}_updated", {})
                predicted_item = replacement_by_target.get(old_id, {})
                score = value_similarity(str(gold_item.get("value", "")), str(predicted_item.get("value", "")))
                update_value_scores.append(score)
                update_value_hits += int(score >= args.value_threshold)

        gold_new = [item for item in gold_items if str(item.get("memory_id", "")).startswith("m_new_")]
        predicted_new = plan.get("add_memory_items") or []
        gold_new_total += len(gold_new)
        predicted_new_total += len(predicted_new)
        unmatched_predicted = list(predicted_new)
        for gold_item in gold_new:
            if not unmatched_predicted:
                break
            scored_candidates = [
                (
                    index,
                    value_similarity(
                        str(gold_item.get("value", "")),
                        str(candidate.get("value", "")),
                    ),
                )
                for index, candidate in enumerate(unmatched_predicted)
            ]
            best_index, best_score = max(scored_candidates, key=lambda pair: pair[1])
            if best_score >= args.value_threshold:
                matched_new_value_total += 1
                unmatched_predicted.pop(best_index)
        rows_with_new += int(bool(predicted_new))
        rows.append({
            "benchmark_id": benchmark_id,
            "old_action_accuracy": safe_div(session_correct, len(gold_actions)),
            "actions": action_rows,
            "gold_new_count": len(gold_new),
            "predicted_new_count": len(predicted_new),
        })

    per_class: dict[str, Any] = {}
    total_correct = 0
    total_actions = sum(class_counts.values())
    for label in ("keep", "update", "delete"):
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in confusion if other != label)
        fn = sum(count for predicted, count in confusion[label].items() if predicted != label)
        per_class[label] = {"support": class_counts[label], **prf(tp, fp, fn)}
        total_correct += tp

    supported_labels = [label for label in per_class if int(per_class[label]["support"]) > 0]
    macro_f1 = (
        sum(float(per_class[label]["f1"]) for label in supported_labels) / len(supported_labels)
        if supported_labels else 0.0
    )
    matched_new_by_count = sum(min(row["gold_new_count"], row["predicted_new_count"]) for row in rows)
    always_keep_correct = class_counts["keep"]
    always_keep_precision = safe_div(class_counts["keep"], total_actions)
    always_keep_f1 = safe_div(2 * always_keep_precision, always_keep_precision + 1.0)
    summary = {
        "metric": "alpsbench_task2_transition_semantics",
        "decision_source": "direct_llm_update_plan",
        "evaluated_sessions": len(rows),
        "evaluated_old_memory_actions": total_actions,
        "old_memory_action_accuracy": safe_div(total_correct, total_actions),
        "old_memory_action_macro_f1": macro_f1,
        "per_action": per_class,
        "confusion": {gold: dict(values) for gold, values in confusion.items()},
        "update_target_accuracy": safe_div(per_class["update"]["tp"], class_counts["update"]),
        "updated_value_mean_similarity": safe_div(sum(update_value_scores), len(update_value_scores)),
        "updated_value_hit_rate_at_threshold": safe_div(update_value_hits, len(update_value_scores)),
        "updated_value_threshold": args.value_threshold,
        "new_memory_count_precision": safe_div(matched_new_by_count, predicted_new_total),
        "new_memory_count_recall": safe_div(matched_new_by_count, gold_new_total),
        "new_memory_value_precision_at_threshold": safe_div(matched_new_value_total, predicted_new_total),
        "new_memory_value_recall_at_threshold": safe_div(matched_new_value_total, gold_new_total),
        "new_memory_value_f1_at_threshold": safe_div(
            2 * matched_new_value_total,
            predicted_new_total + gold_new_total,
        ),
        "sessions_with_any_new_memory": safe_div(rows_with_new, len(rows)),
        "gold_new_total": gold_new_total,
        "predicted_new_total": predicted_new_total,
        "baselines": {
            "always_keep": {
                "accuracy": safe_div(always_keep_correct, total_actions),
                "macro_f1_over_supported_keep_update": always_keep_f1 / 2.0,
                "keep_f1": always_keep_f1,
                "update_f1": 0.0,
            }
        },
        "scope_note": "Task 2 labels update/keep/delete/create only; exception, unresolved conflict, conflict resolution, and historical version selection are not annotated by AlpsBench.",
        "interpretation_note": "These action metrics evaluate the direct LLM update planner used before the programmatic controller. They must not be reported as standalone deterministic-controller accuracy.",
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "rows.jsonl").write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
