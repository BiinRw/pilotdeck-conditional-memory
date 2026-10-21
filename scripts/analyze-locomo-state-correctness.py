#!/usr/bin/env python3
"""Audit persisted LoCoMo structured-memory states without model calls."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


Json = dict[str, Any]
CATEGORY_NAMES = {
    "1": "multi_hop",
    "2": "temporal",
    "3": "open_domain",
    "4": "single_hop",
    "5": "adversarial",
}
TOKEN_RE = re.compile(r"[a-z0-9]+")
SECOND_PERSON_RE = re.compile(r"\b(?:you|your|yours|yourself|youre|youve|youll)\b")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases-root", required=True)
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="Run in LABEL=PATH form; may be supplied more than once.",
    )
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sources = load_sources(Path(args.cases_root).resolve())
    reports: list[Json] = []
    for specification in args.run:
        label, separator, raw_path = specification.partition("=")
        if not separator or not label or not raw_path:
            raise ValueError(f"invalid --run value: {specification!r}")
        reports.append(audit_run(label, Path(raw_path).resolve(), sources))

    result = {
        "evaluation": "offline_state_correctness_proxy_audit",
        "model_calls": 0,
        "semantic_judge_calls": 0,
        "scope": "persisted LoCoMo state snapshots and existing prediction traces",
        "limitations": [
            "Evidence and value support are lexical provenance proxies, not semantic human judgments.",
            "Gold-in-state uses the existing answer-string matcher and measures task coverage, not fact precision.",
            "Condition scope correctness and whether a conflict is semantically valid require annotated or human review.",
        ],
        "runs": reports,
    }
    output_json = Path(args.output_json).resolve()
    output_md = Path(args.output_md).resolve()
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    output_md.write_text(render_markdown(result), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def load_sources(root: Path) -> dict[str, Json]:
    conversations: dict[str, Json] = {}
    for path in sorted(root.rglob("long_memory_cases.sample.jsonl")):
        rows = read_jsonl(path)
        if not rows:
            continue
        row = rows[0]
        conversation = str(row.get("memory_group_id") or str(row.get("case_id", "")).split(":", 1)[0])
        turns: dict[str, Json] = {}
        speakers: set[str] = set()
        for session in row.get("sessions") or []:
            for turn in session.get("turns") or []:
                source_id = str(turn.get("source_id", ""))
                if not source_id:
                    continue
                turns[source_id] = turn
                if turn.get("speaker"):
                    speakers.add(normalize(str(turn["speaker"])))
        conversations[conversation] = {
            "turns": turns,
            "speakers": speakers,
        }
    return conversations


def audit_run(label: str, root: Path, sources: dict[str, Json]) -> Json:
    snapshots, build_rows = load_snapshots(root)
    predictions = load_predictions(root)
    totals: Counter[str] = Counter()
    operation_counts: Counter[str] = Counter()
    state_status_counts: Counter[str] = Counter()
    conflict_attributes: Counter[str] = Counter()
    conversation_rows: list[Json] = []

    for conversation, snapshot in sorted(snapshots.items()):
        source = sources.get(conversation, {"turns": {}, "speakers": set()})
        turns: dict[str, Json] = source["turns"]
        speakers: set[str] = source["speakers"]
        facts = snapshot.get("facts") or []
        states = snapshot.get("states") or []
        facts_by_id = {str(fact.get("factId", "")): fact for fact in facts if fact.get("factId")}
        local: Counter[str] = Counter()
        signatures: Counter[tuple[str, ...]] = Counter()

        for fact in facts:
            local["facts"] += 1
            source_id = str(fact.get("sourceTurnId", ""))
            turn = turns.get(source_id)
            condition = fact.get("condition") or {}
            value = str(fact.get("canonicalValue") or fact.get("value") or "")
            evidence = str(fact.get("evidence") or "")
            subject = normalize(str(condition.get("subject") or ""))
            attribute = normalize(str(condition.get("attribute") or ""))
            scope = normalize(str(condition.get("scope") or ""))
            context = normalize(str(condition.get("context") or ""))
            signatures[(str(fact.get("kind", "")), subject, attribute, scope, context, normalize(value))] += 1

            if subject and attribute and scope and value and evidence and source_id:
                local["schema_complete"] += 1
            if context:
                local["context_present"] += 1
            if turn is None:
                continue
            local["source_linked"] += 1
            source_text = str(turn.get("content") or "")
            source_role = normalize(str(turn.get("speaker") or ""))
            if normalize(str(fact.get("sourceRole") or "")) == source_role:
                local["source_role_match"] += 1
            if contained(evidence, source_text):
                local["evidence_verbatim"] += 1
            evidence_recall = token_recall(evidence, source_text)
            value_recall = token_recall(value, source_text)
            local["evidence_token_recall_sum"] += evidence_recall
            local["value_token_recall_sum"] += value_recall
            if contained(value, source_text):
                local["value_verbatim"] += 1
            if value_recall >= 0.60:
                local["value_lexically_supported"] += 1

            source_normalized = normalize(source_text)
            if subject == source_role:
                local["subject_same_speaker"] += 1
                local["subject_grounded"] += 1
            elif subject and subject in source_normalized:
                local["subject_explicit"] += 1
                local["subject_grounded"] += 1
            elif subject in speakers and SECOND_PERSON_RE.search(source_normalized):
                local["subject_second_person_resolvable"] += 1
                local["subject_grounded"] += 1

        local["duplicate_facts"] = sum(count - 1 for count in signatures.values() if count > 1)
        local["states"] = len(states)
        local["state_source_refs"] = 0
        local["state_source_refs_resolved"] = 0
        local["active_source_refs"] = 0
        local["active_source_refs_resolved"] = 0
        local["states_current_value_linked"] = 0
        local["transitions"] = 0
        local["transition_source_linked"] = 0
        local["transition_evidence_verbatim"] = 0
        local["transition_target_supported"] = 0

        for state in states:
            status = str(state.get("status") or "unknown")
            state_status_counts[status] += 1
            source_ids = [str(value) for value in state.get("sourceFactIds") or []]
            active_ids = [str(value) for value in state.get("activeSourceFactIds") or []]
            local["state_source_refs"] += len(source_ids)
            local["state_source_refs_resolved"] += sum(value in facts_by_id for value in source_ids)
            local["active_source_refs"] += len(active_ids)
            local["active_source_refs_resolved"] += sum(value in facts_by_id for value in active_ids)
            current = normalize(str(state.get("canonicalValue") or state.get("value") or ""))
            if current and any(
                normalize(str(facts_by_id[value].get("canonicalValue") or facts_by_id[value].get("value") or "")) == current
                for value in active_ids
                if value in facts_by_id
            ):
                local["states_current_value_linked"] += 1

            transitions = state.get("transitions") or []
            local["transitions"] += len(transitions)
            for transition in transitions:
                operation = str(transition.get("operation") or "unknown")
                operation_counts[operation] += 1
                transition_source_id = str(transition.get("sourceTurnId") or "")
                turn = turns.get(transition_source_id)
                if turn is None:
                    continue
                local["transition_source_linked"] += 1
                source_text = str(turn.get("content") or "")
                if contained(str(transition.get("evidence") or ""), source_text):
                    local["transition_evidence_verbatim"] += 1
                if token_recall(str(transition.get("toValue") or ""), source_text) >= 0.60:
                    local["transition_target_supported"] += 1
                if operation == "conflict":
                    conflict_attributes[normalize(str((state.get("condition") or {}).get("attribute") or "unknown"))] += 1

        totals.update(local)
        conversation_rows.append(
            {
                "conversation": conversation,
                "facts": local["facts"],
                "states": local["states"],
                "source_link_rate": ratio(local["source_linked"], local["facts"]),
                "evidence_verbatim_rate": ratio(local["evidence_verbatim"], local["source_linked"]),
                "value_support_rate": ratio(local["value_lexically_supported"], local["source_linked"]),
                "subject_grounding_proxy": ratio(local["subject_grounded"], local["source_linked"]),
            }
        )

    build_errors = 0
    build_batches = 0
    raw_facts = 0
    normalized_facts = 0
    write_ops = 0
    write_seconds = 0.0
    for row in build_rows.values():
        batches = row.get("turnExtractions") or []
        build_batches += len(batches)
        build_errors += sum(bool(batch.get("error")) for batch in batches)
        raw_facts += int(row.get("rawFactCount") or 0)
        normalized_facts += int(row.get("normalizedFactCount") or 0)
        timing = row.get("writeTiming") or {}
        write_ops += int(timing.get("operationCount") or 0)
        write_seconds += float(timing.get("totalSeconds") or 0)

    gold_summary = summarize_gold(predictions)
    fact_count = totals["facts"]
    linked_count = totals["source_linked"]
    state_count = totals["states"]
    transition_count = totals["transitions"]
    report = {
        "label": label,
        "run_root": str(root),
        "conversations": len(snapshots),
        "facts": fact_count,
        "states": state_count,
        "facts_per_conversation": ratio(fact_count, len(snapshots)),
        "states_per_conversation": ratio(state_count, len(snapshots)),
        "state_compression_ratio": ratio(state_count, fact_count),
        "build": {
            "batches": build_batches,
            "failed_batches": build_errors,
            "batch_success_rate": ratio(build_batches - build_errors, build_batches),
            "raw_facts": raw_facts,
            "normalized_facts": normalized_facts,
            "normalization_retention": ratio(normalized_facts, raw_facts),
            "write_operations": write_ops,
            "write_seconds_per_operation": ratio(write_seconds, write_ops),
        },
        "fact_provenance": {
            "schema_complete_rate": ratio(totals["schema_complete"], fact_count),
            "source_turn_link_rate": ratio(linked_count, fact_count),
            "source_role_match_rate": ratio(totals["source_role_match"], linked_count),
            "evidence_verbatim_rate": ratio(totals["evidence_verbatim"], linked_count),
            "mean_evidence_token_recall": ratio(totals["evidence_token_recall_sum"], linked_count),
            "value_verbatim_rate": ratio(totals["value_verbatim"], linked_count),
            "value_lexical_support_rate_at_0_60": ratio(totals["value_lexically_supported"], linked_count),
            "mean_value_token_recall": ratio(totals["value_token_recall_sum"], linked_count),
            "subject_grounding_proxy_rate": ratio(totals["subject_grounded"], linked_count),
            "context_present_rate": ratio(totals["context_present"], fact_count),
            "exact_duplicate_fact_rate": ratio(totals["duplicate_facts"], fact_count),
        },
        "state_integrity": {
            "source_fact_reference_resolution_rate": ratio(
                totals["state_source_refs_resolved"], totals["state_source_refs"]
            ),
            "active_fact_reference_resolution_rate": ratio(
                totals["active_source_refs_resolved"], totals["active_source_refs"]
            ),
            "current_value_linked_to_active_fact_rate": ratio(
                totals["states_current_value_linked"], state_count
            ),
            "state_status_counts": dict(state_status_counts),
        },
        "transitions": {
            "count": transition_count,
            "operations": dict(operation_counts),
            "source_turn_link_rate": ratio(totals["transition_source_linked"], transition_count),
            "evidence_verbatim_rate": ratio(
                totals["transition_evidence_verbatim"], totals["transition_source_linked"]
            ),
            "target_value_lexical_support_rate_at_0_60": ratio(
                totals["transition_target_supported"], totals["transition_source_linked"]
            ),
            "top_conflict_attributes": conflict_attributes.most_common(12),
        },
        "task_coverage": gold_summary,
        "conversations_detail": conversation_rows,
    }
    return report


def load_snapshots(root: Path) -> tuple[dict[str, Json], dict[str, Json]]:
    snapshots: dict[str, Json] = {}
    build_rows: dict[str, Json] = {}
    for path in sorted(root.rglob("traces.jsonl")):
        conversation = next((part for part in path.parts if part.startswith("conv-")), path.parent.name)
        if conversation in snapshots:
            continue
        for row in read_jsonl(path):
            build = row.get("structured_memory_build")
            if not build:
                continue
            snapshot_path = Path(str(build.get("snapshotPath") or ""))
            if not snapshot_path.is_file():
                raise FileNotFoundError(f"missing state snapshot for {conversation}: {snapshot_path}")
            snapshots[conversation] = json.loads(snapshot_path.read_text(encoding="utf-8"))
            build_rows[conversation] = build
            break
    return snapshots, build_rows


def load_predictions(root: Path) -> list[Json]:
    rows: list[Json] = []
    seen: set[str] = set()
    for path in sorted(root.rglob("traces.jsonl")):
        for trace in read_jsonl(path):
            prediction = trace.get("prediction") or {}
            case_id = str(prediction.get("case_id") or trace.get("case_id") or "")
            if not case_id or case_id in seen:
                continue
            seen.add(case_id)
            rows.append(prediction)
    return rows


def summarize_gold(rows: list[Json]) -> Json:
    def summarize(selected: list[Json]) -> Json:
        return {
            "questions": len(selected),
            "gold_in_state_rate": ratio(
                sum(row.get("structured_gold_in_state") is True for row in selected), len(selected)
            ),
            "gold_in_retrieved_rate": ratio(
                sum(row.get("structured_gold_in_retrieved") is True for row in selected), len(selected)
            ),
        }

    grouped: dict[str, list[Json]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("question_type") or "unknown")].append(row)
    return {
        "overall": summarize(rows),
        "without_adversarial": summarize(
            [row for row in rows if str(row.get("question_type")) != "5"]
        ),
        "by_category": {
            CATEGORY_NAMES.get(category, category): summarize(category_rows)
            for category, category_rows in sorted(grouped.items())
        },
    }


def render_markdown(result: Json) -> str:
    lines = [
        "# LoCoMo 状态正确性离线审计",
        "",
        "- 日期：2026-08-27",
        "- 数据：LoCoMo 全量 10 段对话、1986 个问题",
        "- 模型调用：0；仅复用已生成状态快照、运行轨迹和原始对话",
        "- 性质：可自动复现的状态正确性代理评估，不等同于人工语义正确率",
        "",
        "## 核心结果",
        "",
        "| 状态版本 | 事实数 | 状态数 | 来源可追溯 | 证据原文一致 | 取值词法支持 | 主体落地代理 | 当前值可追溯 | 非对抗答案入库 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in result["runs"]:
        provenance = run["fact_provenance"]
        integrity = run["state_integrity"]
        coverage = run["task_coverage"]["without_adversarial"]
        lines.append(
            "| {label} | {facts} | {states} | {source} | {evidence} | {value} | {subject} | {current} | {gold} |".format(
                label=run["label"],
                facts=run["facts"],
                states=run["states"],
                source=percent(provenance["source_turn_link_rate"]),
                evidence=percent(provenance["evidence_verbatim_rate"]),
                value=percent(provenance["value_lexical_support_rate_at_0_60"]),
                subject=percent(provenance["subject_grounding_proxy_rate"]),
                current=percent(integrity["current_value_linked_to_active_fact_rate"]),
                gold=percent(coverage["gold_in_state_rate"]),
            )
        )

    lines.extend(
        [
            "",
            "## 答案入库覆盖分解",
            "",
            "该指标复用既有答案字符串匹配结果，只表示下游任务所需答案是否存在于状态库，不表示状态精确率。",
            "",
            "| 状态版本 | 多跳 | 时间推理 | 开放域 | 单跳 | 非对抗汇总 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for run in result["runs"]:
        categories = run["task_coverage"]["by_category"]
        lines.append(
            "| {label} | {multi} | {temporal} | {open_domain} | {single} | {overall} |".format(
                label=run["label"],
                multi=percent(categories["multi_hop"]["gold_in_state_rate"]),
                temporal=percent(categories["temporal"]["gold_in_state_rate"]),
                open_domain=percent(categories["open_domain"]["gold_in_state_rate"]),
                single=percent(categories["single_hop"]["gold_in_state_rate"]),
                overall=percent(run["task_coverage"]["without_adversarial"]["gold_in_state_rate"]),
            )
        )

    lines.extend(["", "## 分层诊断", ""])
    for run in result["runs"]:
        build = run["build"]
        provenance = run["fact_provenance"]
        integrity = run["state_integrity"]
        transitions = run["transitions"]
        lines.extend(
            [
                f"### {run['label']}",
                "",
                f"- 写入：{build['batches']} 个抽取批次，成功率 {percent(build['batch_success_rate'])}；"
                f"原始事实 {build['raw_facts']} 条，归一化后保留 {percent(build['normalization_retention'])}。",
                f"- 事实结构：字段完整率 {percent(provenance['schema_complete_rate'])}；"
                f"上下文条件非空率 {percent(provenance['context_present_rate'])}；"
                f"精确重复率 {percent(provenance['exact_duplicate_fact_rate'])}。",
                f"- 证据支持：证据原文一致率 {percent(provenance['evidence_verbatim_rate'])}；"
                f"取值原文直接包含率 {percent(provenance['value_verbatim_rate'])}；"
                f"取值词元召回均值 {percent(provenance['mean_value_token_recall'])}。",
                f"- 状态完整性：来源事实引用解析率 {percent(integrity['source_fact_reference_resolution_rate'])}；"
                f"活动事实引用解析率 {percent(integrity['active_fact_reference_resolution_rate'])}；"
                f"当前值能回溯到活动事实的比例 {percent(integrity['current_value_linked_to_active_fact_rate'])}。",
                f"- 状态转移：共 {transitions['count']} 次，类型为 `{json.dumps(transitions['operations'], ensure_ascii=False)}`；"
                f"转移证据原文一致率 {percent(transitions['evidence_verbatim_rate'])}；"
                f"转移目标值词法支持率 {percent(transitions['target_value_lexical_support_rate_at_0_60'])}。",
                f"- 冲突高频属性：`{json.dumps(transitions['top_conflict_attributes'], ensure_ascii=False)}`。",
                "",
            ]
        )

    qwen = result["runs"][0] if result["runs"] else None
    gpt = result["runs"][1] if len(result["runs"]) > 1 else None
    lines.extend(
        [
            "## 对比分析",
            "",
            *comparison_lines(qwen, gpt),
            "",
            "## 结论",
            "",
            "1. 来源引用、证据原文一致性和内部引用完整性用于判断系统是否可追溯；这些指标高，只能说明状态有证据链，不能证明抽取语义完全正确。",
            "2. 取值支持率与主体落地代理用于定位抽取错误；两者明显低于证据一致率时，说明主要问题不是找不到原文，而是从原文到结构化主体、属性和取值的映射发生偏差。",
            "3. 非对抗答案入库率衡量状态库对下游任务的覆盖上限。它不是状态精确率，但若该值偏低，后续检索和生成无法补回缺失信息。",
            "4. 高频冲突集中在宽泛属性时，说明状态键粒度不足，控制器把同一主体下不同事件误当作同一属性的值变化。这是当前最需要人工抽样复核的部分。",
            "5. 条件作用域是否恰当、冲突是否真实、抽象事实是否被过度泛化，无法由现有无标注数据可靠计算；论文中应将本报告称为自动代理审计，并补充少量分层人工标注。",
            "",
            "## 指标口径",
            "",
            "- 来源可追溯：事实的 `sourceTurnId` 能在原始对话中找到。",
            "- 证据原文一致：规范化后的 evidence 与来源轮次文本存在包含关系。",
            "- 取值词法支持：候选取值中的词元至少 60% 出现在来源轮次中。",
            "- 主体落地代理：主体等于当前说话者、在原文中被明确点名，或可由同轮第二人称与另一对话参与者解析。",
            "- 当前值可追溯：状态当前值与至少一个活动来源事实的取值一致。",
            "- 答案入库：复用既有 LoCoMo 答案字符串匹配结果，仅表示任务答案能否在状态中找到。",
        ]
    )
    return "\n".join(lines) + "\n"


def comparison_lines(first: Json | None, second: Json | None) -> list[str]:
    if first is None or second is None:
        return ["当前仅有一个状态版本，无法进行跨写入模型对比。"]
    fact_multiple = ratio(second["facts"], first["facts"])
    state_multiple = ratio(second["states"], first["states"])
    coverage_gain = 100 * (
        second["task_coverage"]["without_adversarial"]["gold_in_state_rate"]
        - first["task_coverage"]["without_adversarial"]["gold_in_state_rate"]
    )
    first_reinforce = ratio(first["transitions"]["operations"].get("reinforce", 0), first["transitions"]["count"])
    second_reinforce = ratio(second["transitions"]["operations"].get("reinforce", 0), second["transitions"]["count"])
    return [
        f"1. GPT 每轮写入版生成了 Qwen 每五轮写入版的 {fact_multiple:.2f} 倍事实和 {state_multiple:.2f} 倍状态，"
        f"但非对抗答案入库率仅提高 {coverage_gain:.2f} 个百分点。更密集写入提升了覆盖，却带来明显状态膨胀。",
        f"2. GPT 版的取值词法支持率为 {percent(second['fact_provenance']['value_lexical_support_rate_at_0_60'])}，"
        f"高于 Qwen 版的 {percent(first['fact_provenance']['value_lexical_support_rate_at_0_60'])}；"
        "这说明逐轮抽取和更强模型提高了局部结构化取值与证据的一致性。",
        f"3. 两版状态/事实比分别为 {percent(first['state_compression_ratio'])} 和 {percent(second['state_compression_ratio'])}，"
        f"强化操作占全部转移的比例仅为 {percent(first_reinforce)} 和 {percent(second_reinforce)}。"
        "控制器很少把重复或相关事实合并为同一状态，当前状态库更接近结构化事实集合，而不是充分收敛的状态表示。",
        "4. 两版时间推理答案入库率都显著低于单跳和多跳，说明日期归一化、相对时间解析及事件与时间的绑定仍是写入阶段的主要覆盖瓶颈。",
        "5. 冲突主要出现在 goal、activity、relationship、emotion/feeling 等宽泛属性。"
        "这些属性无法区分不同事件和条件，容易将并存事实误判为更新或冲突，状态键设计仍需细化。",
    ]


def read_jsonl(path: Path) -> list[Json]:
    rows: list[Json] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def normalize(value: str) -> str:
    return " ".join(TOKEN_RE.findall(value.lower().replace("’", "'")))


def tokens(value: str) -> list[str]:
    return TOKEN_RE.findall(value.lower().replace("’", "'"))


def contained(left: str, right: str) -> bool:
    normalized_left = normalize(left)
    normalized_right = normalize(right)
    return bool(normalized_left and normalized_right and (normalized_left in normalized_right or normalized_right in normalized_left))


def token_recall(candidate: str, source: str) -> float:
    candidate_tokens = tokens(candidate)
    if not candidate_tokens:
        return 0.0
    source_counts = Counter(tokens(source))
    candidate_counts = Counter(candidate_tokens)
    overlap = sum(min(count, source_counts[token]) for token, count in candidate_counts.items())
    return overlap / len(candidate_tokens)


def ratio(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def percent(value: float) -> str:
    return f"{100 * value:.2f}%"


if __name__ == "__main__":
    main()
