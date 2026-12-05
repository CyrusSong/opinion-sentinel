import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from app.agents.baseline import run_single_agent_analysis
from app.agents.graph import run_opinion_analysis
from app.evaluation import documents_for_event
from app.reporting import NarrativeProvider

SCORE_FIELDS = [
    "task_id",
    "blind_id",
    "summary",
    "recommendation",
    "citation_accuracy_score",
    "unsupported_statement_count",
    "summary_quality_score",
    "actionability_score",
    "reviewer",
    "notes",
]
RUBRIC_FIELDS = [
    "citation_accuracy_score",
    "summary_quality_score",
    "actionability_score",
]


async def prepare_blind_review(
    output_dir: Path,
    events: list[dict[str, Any]],
    samples: list[dict[str, Any]],
    *,
    narrative_provider: NarrativeProvider | None,
    provider_name: str,
    seed: int = 42,
) -> dict[str, Any]:
    samples_by_id = {sample["sample_id"]: sample for sample in samples}
    randomizer = random.Random(seed)
    tasks = []
    answer_mapping = {}
    score_rows = []
    for index, event in enumerate(events, start=1):
        documents = documents_for_event(event, samples_by_id)
        single = await run_single_agent_analysis(
            index,
            documents,
            narrative_provider=narrative_provider,
        )
        multi = await run_opinion_analysis(
            index,
            documents,
            narrative_provider=narrative_provider,
        )
        outputs = [
            {
                "blind_id": blind_id,
                "variant": variant,
                "summary": result["report"]["summary"],
                "recommendation": result["report"]["recommendation"],
            }
            for blind_id, variant, result in zip(
                ("A", "B"),
                ("single_agent", "multi_agent"),
                (single, multi),
                strict=True,
            )
        ]
        randomizer.shuffle(outputs)
        task_id = f"RQ-{event['event_id']}"
        answer_mapping[task_id] = {}
        for output in outputs:
            variant = output.pop("variant")
            answer_mapping[task_id][output["blind_id"]] = variant
        task = {
            "task_id": task_id,
            "event_id": event["event_id"],
            "risk_reference": multi["risk_result"],
            "documents": documents,
            "outputs": outputs,
        }
        tasks.append(task)
        for output in outputs:
            score_rows.append(
                {
                    "task_id": task_id,
                    "blind_id": output["blind_id"],
                    "summary": output["summary"],
                    "recommendation": output["recommendation"],
                    "citation_accuracy_score": "",
                    "unsupported_statement_count": "",
                    "summary_quality_score": "",
                    "actionability_score": "",
                    "reviewer": "",
                    "notes": "",
                }
            )

    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "blind_tasks.jsonl").write_text(
        "".join(json.dumps(task, ensure_ascii=False) + "\n" for task in tasks),
        encoding="utf-8",
        newline="\n",
    )
    with (output_dir / "scores.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=SCORE_FIELDS)
        writer.writeheader()
        writer.writerows(score_rows)
    (output_dir / "answer_key.json").write_text(
        json.dumps(
            {"seed": seed, "mapping": answer_mapping},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
        newline="\n",
    )
    manifest = {
        "review_id": output_dir.name,
        "status": "PENDING_HUMAN_REVIEW",
        "provider": provider_name,
        "seed": seed,
        "event_count": len(events),
        "blind_output_count": len(events) * 2,
        "rubric": {
            "citation_accuracy_score": "1-5：摘要与建议是否能由输入证据支持",
            "unsupported_statement_count": "无依据事实、数字或结论的数量，越低越好",
            "summary_quality_score": "1-5：准确性、完整性、简洁性",
            "actionability_score": "1-5：建议是否具体、可执行且符合风险等级",
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def _read_scores(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def _score_summary(report: dict[str, Any]) -> str:
    is_human = report["human_review_performed"]
    lines = [
        "# 单 Agent 与多 Agent 报告盲评" if is_human else "# 单 Agent 与多 Agent 报告 AI 模拟评审",
        "",
        f"- 评审类型：{report['evaluation_type']}",
        f"- 评审主体数量：{report['reviewer_count']}",
        f"- 配对任务数：{report['event_count']}",
        f"- 有效评分明细：{report['response_count']}",
        "- 说明：样本量较小时只报告描述性结果，不做显著性或普遍质量结论。",
        "",
        "| 指标 | 单 Agent | 多 Agent |",
        "|---|---:|---:|",
    ]
    if not is_human:
        lines.insert(6, "- **人工评审：未执行；AI 评分不能替代人工或专家结论。**")
    for label, key in [
        ("证据引用评分", "citation_accuracy_score"),
        ("无依据陈述数", "unsupported_statement_count"),
        ("摘要质量评分", "summary_quality_score"),
        ("建议可执行性", "actionability_score"),
        ("综合评分", "overall_score"),
        ("综合分胜出次数", "wins"),
    ]:
        lines.append(
            f"| {label} | {report['variants']['single_agent'][key]:.4f} "
            f"| {report['variants']['multi_agent'][key]:.4f} |"
        )
    lines.extend(
        [
            "",
            "综合评分是证据引用、摘要质量和建议可执行性三项的算术平均；无依据陈述数单独报告，不混入加分。",
        ]
    )
    if not is_human:
        lines.extend(["", "## 逐项评分依据"])
        lines.extend(
            f"- `{item['task_id']}`／{item['variant']}：{item.get('notes', '未记录')}"
            for item in report["responses"]
        )
    return "\n".join(lines) + "\n"


def score_blind_review(
    review_dir: Path,
    *,
    scores_filename: str = "scores.csv",
    output_stem: str = "report",
    evaluation_type: str = "HUMAN_REVIEW",
) -> dict[str, Any]:
    tasks = [
        json.loads(line)
        for line in (review_dir / "blind_tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    answer_key = json.loads((review_dir / "answer_key.json").read_text(encoding="utf-8"))
    expected_pairs = {
        (task["task_id"], output["blind_id"])
        for task in tasks
        for output in task["outputs"]
    }
    rows = _read_scores(review_dir / scores_filename)
    seen = set()
    reviewer_pairs: dict[str, set[tuple[str, str]]] = defaultdict(set)
    records = []
    for row in rows:
        pair = (row["task_id"], row["blind_id"])
        reviewer = row["reviewer"].strip()
        if pair not in expected_pairs:
            raise ValueError(f"Unexpected blind review row: {pair}")
        if not reviewer:
            raise ValueError(f"Reviewer is required for {pair}")
        identity = (*pair, reviewer)
        if identity in seen:
            raise ValueError(f"Duplicate review: {identity}")
        seen.add(identity)
        reviewer_pairs[reviewer].add(pair)
        values = {}
        for field in RUBRIC_FIELDS:
            try:
                value = int(row[field])
            except ValueError as exc:
                raise ValueError(f"{field} must be an integer from 1 to 5") from exc
            if not 1 <= value <= 5:
                raise ValueError(f"{field} must be an integer from 1 to 5")
            values[field] = value
        try:
            unsupported = int(row["unsupported_statement_count"])
        except ValueError as exc:
            raise ValueError("unsupported_statement_count must be a non-negative integer") from exc
        if unsupported < 0:
            raise ValueError("unsupported_statement_count must be a non-negative integer")
        variant = answer_key["mapping"][row["task_id"]][row["blind_id"]]
        records.append(
            {
                **values,
                "unsupported_statement_count": unsupported,
                "overall_score": mean(values.values()),
                "variant": variant,
                "task_id": row["task_id"],
                "blind_id": row["blind_id"],
                "reviewer": reviewer,
                "notes": row["notes"],
            }
        )
    incomplete = {
        reviewer: sorted(expected_pairs - pairs)
        for reviewer, pairs in reviewer_pairs.items()
        if pairs != expected_pairs
    }
    if incomplete:
        raise ValueError(f"Incomplete blind reviews: {incomplete}")
    if len(seen) != len(expected_pairs) * len(reviewer_pairs):
        raise ValueError("Review response counts are inconsistent")

    variants = {}
    for variant in ("single_agent", "multi_agent"):
        selected = [record for record in records if record["variant"] == variant]
        variants[variant] = {
            key: mean(record[key] for record in selected)
            for key in [*RUBRIC_FIELDS, "unsupported_statement_count", "overall_score"]
        }
        variants[variant]["wins"] = 0
    comparison_count = 0
    for reviewer in reviewer_pairs:
        for task in tasks:
            task_records = {
                record["variant"]: record
                for record in records
                if record["reviewer"] == reviewer and record["task_id"] == task["task_id"]
            }
            single_score = task_records["single_agent"]["overall_score"]
            multi_score = task_records["multi_agent"]["overall_score"]
            if single_score > multi_score:
                variants["single_agent"]["wins"] += 1
            elif multi_score > single_score:
                variants["multi_agent"]["wins"] += 1
            comparison_count += 1
    for values in variants.values():
        values["comparison_count"] = comparison_count
        values["win_rate"] = values["wins"] / comparison_count if comparison_count else 0.0
    is_human = evaluation_type == "HUMAN_REVIEW"
    report = {
        "review_id": review_dir.name,
        "status": (
            "COMPLETED_HUMAN_REVIEW" if is_human else "COMPLETED_AI_SIMULATED_REVIEW"
        ),
        "evaluation_type": evaluation_type,
        "human_review_performed": is_human,
        "reviewer_count": len(reviewer_pairs),
        "event_count": len(tasks),
        "response_count": len(records),
        "variants": variants,
        "multi_minus_single_overall_score": (
            variants["multi_agent"]["overall_score"]
            - variants["single_agent"]["overall_score"]
        ),
        "scope": (
            "descriptive_human_blind_review_no_statistical_significance_claim"
            if is_human
            else "ai_simulated_review_not_a_substitute_for_human_evaluation"
        ),
        "responses": records,
    }
    (review_dir / f"{output_stem}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    summary_name = "summary.md" if output_stem == "report" else f"{output_stem}_summary.md"
    (review_dir / summary_name).write_text(
        _score_summary(report),
        encoding="utf-8",
        newline="\n",
    )
    return report


def review_status(review_dir: Path) -> dict[str, Any]:
    report_path = review_dir / "report.json"
    if report_path.exists():
        return json.loads(report_path.read_text(encoding="utf-8"))
    manifest = json.loads((review_dir / "manifest.json").read_text(encoding="utf-8"))
    responses = _read_scores(review_dir / "scores.csv")
    return {
        **manifest,
        "scored_response_count": sum(bool(row["reviewer"].strip()) for row in responses),
        "required_response_count": manifest["blind_output_count"],
    }
