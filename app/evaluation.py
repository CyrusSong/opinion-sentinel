import json
import math
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from app.agents.baseline import run_single_agent_analysis
from app.agents.graph import run_opinion_analysis
from app.reporting import NarrativeProvider
from app.risk import RuleBasedRiskEngine
from app.sentiment import SentimentAnalyzer

SENTIMENT_LABELS = ["POSITIVE", "NEUTRAL", "NEGATIVE"]
RISK_LABELS = ["LOW", "MEDIUM", "HIGH"]


def load_sentiment_samples(path: Path) -> list[dict[str, Any]]:
    samples = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not samples:
        raise ValueError("Sentiment dataset is empty")
    for sample in samples:
        if sample["sentiment"] not in SENTIMENT_LABELS:
            raise ValueError(f"Unknown sentiment label: {sample['sentiment']}")
    return samples


def load_risk_events(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    events = payload["events"]
    if not events:
        raise ValueError("Risk event dataset is empty")
    for event in events:
        if event["expected_risk"] not in RISK_LABELS:
            raise ValueError(f"Unknown risk label: {event['expected_risk']}")
        if len(event["sample_ids"]) != len(event.get("sources", [])):
            raise ValueError(f"{event['event_id']} must provide one source per sample")
        if "content_hashes" in event and len(event["content_hashes"]) != len(event["sample_ids"]):
            raise ValueError(f"{event['event_id']} must provide one content hash per sample")
    return events


def classification_metrics(expected: list[str], predicted: list[str], labels: list[str]) -> dict:
    if len(expected) != len(predicted) or not expected:
        raise ValueError("Expected and predicted labels must have the same non-zero length")
    per_label = {}
    for label in labels:
        true_positive = sum(e == label and p == label for e, p in zip(expected, predicted, strict=True))
        false_positive = sum(e != label and p == label for e, p in zip(expected, predicted, strict=True))
        false_negative = sum(e == label and p != label for e, p in zip(expected, predicted, strict=True))
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(e == label for e in expected),
        }
    return {
        "accuracy": sum(e == p for e, p in zip(expected, predicted, strict=True)) / len(expected),
        "macro_precision": sum(item["precision"] for item in per_label.values()) / len(labels),
        "macro_recall": sum(item["recall"] for item in per_label.values()) / len(labels),
        "macro_f1": sum(item["f1"] for item in per_label.values()) / len(labels),
        "per_label": per_label,
    }


def documents_for_event(
    event: dict[str, Any],
    samples_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    documents = []
    for index, sample_id in enumerate(event["sample_ids"]):
        sample = samples_by_id[sample_id]
        documents.append(
            {
                "id": index + 1,
                "source": event["sources"][index],
                "url": sample.get("url"),
                "content": sample["text"],
                "content_hash": event.get("content_hashes", [sample_id] * len(event["sample_ids"]))[index],
                "brand": sample.get("brand", event.get("brand")),
                "product": sample.get("product", event.get("product")),
                "published_at": None,
                "sentiment": sample["sentiment"],
                "polarity": -1.0 if sample["sentiment"] == "NEGATIVE" else 1.0 if sample["sentiment"] == "POSITIVE" else 0.0,
                "confidence": 0.9,
                "aspects": [
                    {
                        "aspect": aspect,
                        "sentiment": sample["sentiment"],
                        "keywords": [],
                    }
                    for aspect in sample.get("aspects", [])
                ],
            }
        )
    return documents


async def evaluate_sentiment(
    analyzer: SentimentAnalyzer,
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    expected: list[str] = []
    predicted: list[str] = []
    expected_aspects: list[set[str]] = []
    predicted_aspects: list[set[str]] = []
    predictions = []
    bad_cases = []
    aspect_bad_cases = []
    errors = []
    started = time.perf_counter()
    for sample in samples:
        try:
            result = await analyzer.analyze(sample["text"])
            actual = str(result.sentiment)
            actual_set = {aspect.aspect for aspect in result.aspects}
            confidence = result.confidence
            model_version = result.model_version
            error = None
        except Exception as exc:
            actual = "ERROR"
            actual_set = set()
            confidence = 0.0
            model_version = type(analyzer).__name__
            error = f"{type(exc).__name__}: {exc}"
            errors.append({"sample_id": sample["sample_id"], "error": error})
        expected.append(sample["sentiment"])
        predicted.append(actual)
        expected_set = set(sample.get("aspects", []))
        expected_aspects.append(expected_set)
        predicted_aspects.append(actual_set)
        prediction = {
            "sample_id": sample["sample_id"],
            "text": sample["text"],
            "expected": sample["sentiment"],
            "predicted": actual,
            "expected_aspects": sorted(expected_set),
            "predicted_aspects": sorted(actual_set),
            "confidence": confidence,
            "difficulty": sample["difficulty"],
            "model_version": model_version,
            "error": error,
        }
        predictions.append(prediction)
        if actual != sample["sentiment"]:
            bad_cases.append(prediction)
        if actual_set != expected_set:
            aspect_bad_cases.append(prediction)

    metrics = classification_metrics(expected, predicted, SENTIMENT_LABELS)
    metrics["negative_recall"] = metrics["per_label"]["NEGATIVE"]["recall"]
    aspect_true_positive = sum(
        len(expected_set & actual_set)
        for expected_set, actual_set in zip(expected_aspects, predicted_aspects, strict=True)
    )
    aspect_false_positive = sum(
        len(actual_set - expected_set)
        for expected_set, actual_set in zip(expected_aspects, predicted_aspects, strict=True)
    )
    aspect_false_negative = sum(
        len(expected_set - actual_set)
        for expected_set, actual_set in zip(expected_aspects, predicted_aspects, strict=True)
    )
    metrics["aspect_precision"] = (
        aspect_true_positive / (aspect_true_positive + aspect_false_positive)
        if aspect_true_positive + aspect_false_positive
        else 0.0
    )
    metrics["aspect_recall"] = (
        aspect_true_positive / (aspect_true_positive + aspect_false_negative)
        if aspect_true_positive + aspect_false_negative
        else 0.0
    )
    metrics["aspect_f1"] = (
        2 * metrics["aspect_precision"] * metrics["aspect_recall"]
        / (metrics["aspect_precision"] + metrics["aspect_recall"])
        if metrics["aspect_precision"] + metrics["aspect_recall"]
        else 0.0
    )
    metrics["latency_ms_per_document"] = (time.perf_counter() - started) * 1000 / len(samples)
    difficulty = {}
    for name in sorted({sample["difficulty"] for sample in samples}):
        indices = [i for i, sample in enumerate(samples) if sample["difficulty"] == name]
        difficulty[name] = {
            "count": len(indices),
            "accuracy": sum(expected[i] == predicted[i] for i in indices) / len(indices),
        }
    return {
        "sample_count": len(samples),
        "metrics": metrics,
        "confusion_matrix": {
            label: dict(Counter(predicted[i] for i, value in enumerate(expected) if value == label))
            for label in SENTIMENT_LABELS
        },
        "difficulty_breakdown": difficulty,
        "bad_case_count": len(bad_cases),
        "bad_cases": bad_cases,
        "aspect_bad_case_count": len(aspect_bad_cases),
        "aspect_bad_cases": aspect_bad_cases,
        "error_count": len(errors),
        "errors": errors,
        "predictions": predictions,
    }


async def evaluate_aspect_sentiments(
    analyzer: SentimentAnalyzer,
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate aspect+sentiment pairs, including mixed sentiments on one aspect."""

    pair_true_positive = 0
    pair_false_positive = 0
    pair_false_negative = 0
    exact_matches = 0
    matched_aspect_count = 0
    per_aspect: dict[str, dict[str, float]] = {}
    bad_cases = []
    errors = []
    evidence_matches = 0
    reference_pair_count = 0
    predicted_pair_count = 0

    for sample in samples:
        expected_pairs = Counter(
            (record["aspect"], record["sentiment"])
            for record in sample.get("aspect_sentiments", [])
        )
        expected_aspects = Counter(aspect for aspect, _ in expected_pairs)
        try:
            result = await analyzer.analyze(sample["text"])
        except Exception as exc:
            pair_false_negative += sum(expected_pairs.values())
            reference_pair_count += sum(expected_pairs.values())
            errors.append({"sample_id": sample["sample_id"], "error": str(exc)})
            bad_cases.append(
                {
                    "sample_id": sample["sample_id"],
                    "text": sample["text"],
                    "expected_pairs": [
                        {"aspect": aspect, "sentiment": label, "count": count}
                        for (aspect, label), count in expected_pairs.items()
                    ],
                    "predicted_pairs": [],
                    "error": str(exc),
                }
            )
            continue
        predicted_pairs = Counter(
            (aspect.aspect, str(aspect.sentiment))
            for aspect in result.aspects
        )
        predicted_aspects = Counter(aspect for aspect, _ in predicted_pairs)
        for pair in expected_pairs & predicted_pairs:
            expected_evidence = [
                " ".join(record.get("evidence", "").split())
                for record in sample.get("aspect_sentiments", [])
                if (record["aspect"], record["sentiment"]) == pair
            ]
            if any(
                " ".join((aspect.evidence or "").split()) in expected_evidence
                and aspect.evidence
                for aspect in result.aspects
                if (aspect.aspect, str(aspect.sentiment)) == pair
            ):
                evidence_matches += 1
        true_positive = sum((expected_pairs & predicted_pairs).values())
        false_positive = sum((predicted_pairs - expected_pairs).values())
        false_negative = sum((expected_pairs - predicted_pairs).values())
        pair_true_positive += true_positive
        pair_false_positive += false_positive
        pair_false_negative += false_negative
        reference_pair_count += sum(expected_pairs.values())
        predicted_pair_count += sum(predicted_pairs.values())
        matched_aspect_count += sum((expected_aspects & predicted_aspects).values())
        exact_matches += int(expected_pairs == predicted_pairs)

        for aspect in set(expected_aspects) | set(predicted_aspects):
            stats = per_aspect.setdefault(
                aspect,
                {"true_positive": 0, "false_positive": 0, "false_negative": 0},
            )
            stats["true_positive"] += sum(
                min(expected_pairs[(aspect, label)], predicted_pairs[(aspect, label)])
                for label in SENTIMENT_LABELS
            )
            stats["false_positive"] += sum(
                max(predicted_pairs[(aspect, label)] - expected_pairs[(aspect, label)], 0)
                for label in SENTIMENT_LABELS
            )
            stats["false_negative"] += sum(
                max(expected_pairs[(aspect, label)] - predicted_pairs[(aspect, label)], 0)
                for label in SENTIMENT_LABELS
            )

        if expected_pairs != predicted_pairs:
            bad_cases.append(
                {
                    "sample_id": sample["sample_id"],
                    "text": sample["text"],
                    "expected_pairs": [
                        {"aspect": aspect, "sentiment": label, "count": count}
                        for (aspect, label), count in expected_pairs.items()
                    ],
                    "predicted_pairs": [
                        {"aspect": aspect, "sentiment": label, "count": count}
                        for (aspect, label), count in predicted_pairs.items()
                    ],
                }
            )

    precision = (
        pair_true_positive / (pair_true_positive + pair_false_positive)
        if pair_true_positive + pair_false_positive
        else 0.0
    )
    recall = (
        pair_true_positive / (pair_true_positive + pair_false_negative)
        if pair_true_positive + pair_false_negative
        else 0.0
    )
    for stats in per_aspect.values():
        true_positive = stats["true_positive"]
        precision_value = (
            true_positive / (true_positive + stats["false_positive"])
            if true_positive + stats["false_positive"]
            else 0.0
        )
        recall_value = (
            true_positive / (true_positive + stats["false_negative"])
            if true_positive + stats["false_negative"]
            else 0.0
        )
        stats["precision"] = precision_value
        stats["recall"] = recall_value
        stats["f1"] = (
            2 * precision_value * recall_value / (precision_value + recall_value)
            if precision_value + recall_value
            else 0.0
        )

    return {
        "sample_count": len(samples),
        "reference_pair_count": reference_pair_count,
        "predicted_pair_count": predicted_pair_count,
        "pair_precision": precision,
        "pair_recall": recall,
        "pair_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "exact_match_rate": exact_matches / len(samples) if samples else 0.0,
        "sentiment_accuracy_on_matched_aspects": (
            pair_true_positive / matched_aspect_count if matched_aspect_count else 0.0
        ),
        "evidence_exact_match_rate": (
            evidence_matches / pair_true_positive if pair_true_positive else 0.0
        ),
        "error_count": len(errors),
        "errors": errors,
        "per_aspect": per_aspect,
        "bad_case_count": len(bad_cases),
        "bad_cases": bad_cases,
    }


def evaluate_risk_rules(events: list[dict[str, Any]], samples: list[dict[str, Any]]) -> dict[str, Any]:
    samples_by_id = {sample["sample_id"]: sample for sample in samples}
    expected: list[str] = []
    predicted: list[str] = []
    cases = []
    engine = RuleBasedRiskEngine()
    for event in events:
        documents = documents_for_event(event, samples_by_id)
        result = engine.evaluate(documents)
        expected.append(event["expected_risk"])
        predicted.append(str(result.risk_level))
        cases.append(
            {
                "event_id": event["event_id"],
                "expected": event["expected_risk"],
                "predicted": str(result.risk_level),
                "score": result.risk_score,
                "reasons": result.reasons,
            }
        )
    metrics = classification_metrics(expected, predicted, RISK_LABELS)
    low_count = expected.count("LOW")
    false_alarms = sum(e == "LOW" and p != "LOW" for e, p in zip(expected, predicted, strict=True))
    return {
        "event_count": len(events),
        "rule_version": engine.version,
        "metrics": metrics,
        "high_risk_recall": metrics["per_label"]["HIGH"]["recall"],
        "low_risk_false_alarm_rate": false_alarms / low_count if low_count else 0.0,
        "cases": cases,
    }


def _evidence_errors(output: dict[str, Any], documents: list[dict[str, Any]]) -> list[str]:
    evidence = output.get("evidence", [])
    if not evidence:
        return ["missing evidence"]
    documents_by_id = {document["id"]: document for document in documents}
    errors = []
    evidence_ids = [item.get("evidence_id") for item in evidence]
    if len(evidence_ids) != len(set(evidence_ids)):
        errors.append("duplicate evidence ids")
    for item in evidence:
        document = documents_by_id.get(item.get("document_id"))
        if document is None:
            errors.append(f"{item.get('evidence_id')}: unknown document")
            continue
        if item.get("quote") != document["content"][:180]:
            errors.append(f"{item.get('evidence_id')}: quote mismatch")
        if item.get("source") != document["source"] or item.get("url") != document.get("url"):
            errors.append(f"{item.get('evidence_id')}: source mismatch")
        if item.get("verification_status") != "SOURCE_RECORDED":
            errors.append(f"{item.get('evidence_id')}: invalid verification status")
    report = output.get("report", {})
    report_ids = report.get("evidence_ids", [])
    if report_ids != evidence_ids:
        errors.append("report citations do not exactly match evidence ids")
    return errors


def _latency_metrics(cases: list[dict[str, Any]]) -> dict[str, float]:
    latencies = sorted(case["latency_ms"] for case in cases)
    count = len(latencies)
    return {
        "total_latency_ms": round(sum(latencies), 4),
        "average_latency_ms": round(sum(latencies) / count, 4),
        "p95_latency_ms": round(latencies[math.ceil(0.95 * count) - 1], 4),
    }


def _variant_metrics(
    cases: list[dict[str, Any]],
    *,
    include_evidence: bool,
) -> dict[str, Any]:
    count = len(cases)
    successful = [case for case in cases if not case["error"]]
    reports = [case for case in successful if case["has_report"]]
    metrics = {
        "event_count": count,
        "success_count": len(successful),
        "error_count": count - len(successful),
        "success_rate": len(successful) / count,
        "risk_consistency_rate": sum(case["risk_consistent"] for case in successful) / count,
        "average_node_count": sum(case["node_count"] for case in cases) / count,
        "bad_case_count": sum(bool(case["bad_case_reasons"]) for case in cases),
        **_latency_metrics(cases),
    }
    if include_evidence:
        metrics.update(
            {
                "evidence_grouping_accuracy": sum(
                    case["grouping_correct"] for case in successful
                )
                / count,
                "evidence_integrity_rate": sum(
                    not case["evidence_errors"] for case in successful
                )
                / count,
                "report_risk_consistency_rate": sum(
                    case["report_risk_consistent"] for case in reports
                )
                / count,
                "pending_review_rate": sum(case["pending_review"] for case in reports) / count,
            }
        )
    return metrics


async def compare_agent_variants(
    events: list[dict[str, Any]],
    samples: list[dict[str, Any]],
    narrative_provider: NarrativeProvider | None = None,
) -> dict[str, Any]:
    samples_by_id = {sample["sample_id"]: sample for sample in samples}
    case_results = []
    variant_cases: dict[str, list[dict[str, Any]]] = {
        "rule_only": [],
        "baseline": [],
        "multi_agent": [],
    }
    engine = RuleBasedRiskEngine()
    for event in events:
        documents = documents_for_event(event, samples_by_id)
        expected_groups = len({doc["content_hash"] for doc in documents})
        reference_risk = engine.evaluate(documents)
        case: dict[str, Any] = {
            "event_id": event["event_id"],
            "expected_evidence_groups": expected_groups,
            "reference_risk_score": reference_risk.risk_score,
            "reference_risk_level": str(reference_risk.risk_level),
            "variants": {},
        }
        for variant in ("rule_only", "baseline", "multi_agent"):
            started = time.perf_counter()
            error = None
            try:
                if variant == "rule_only":
                    output = {
                        "risk_result": asdict(engine.evaluate(documents)),
                        "node_traces": [],
                    }
                elif variant == "baseline":
                    output = await run_single_agent_analysis(
                        1,
                        documents,
                        risk_engine=engine,
                        narrative_provider=narrative_provider,
                    )
                else:
                    output = await run_opinion_analysis(
                        1,
                        documents,
                        risk_engine=engine,
                        narrative_provider=narrative_provider,
                    )
            except Exception as exc:
                output = {}
                error = f"{type(exc).__name__}: {exc}"
            latency_ms = (time.perf_counter() - started) * 1000
            risk = output.get("risk_result", {})
            report = output.get("report", {})
            evidence = output.get("evidence", [])
            risk_consistent = bool(risk) and (
                risk.get("risk_score") == reference_risk.risk_score
                and risk.get("risk_level") == reference_risk.risk_level
            )
            has_report = bool(report)
            report_risk_consistent = has_report and (
                report.get("risk_score") == risk.get("risk_score")
                and report.get("risk_level") == risk.get("risk_level")
            )
            grouping_correct = len(evidence) == expected_groups if has_report else False
            evidence_errors = (
                _evidence_errors(output, documents)
                if variant != "rule_only" and not error
                else []
            )
            bad_case_reasons = []
            if error:
                bad_case_reasons.append(error)
            if variant != "rule_only":
                if not grouping_correct:
                    bad_case_reasons.append("evidence grouping mismatch")
                bad_case_reasons.extend(evidence_errors)
            if not risk_consistent:
                bad_case_reasons.append("risk result mismatch")
            if has_report and not report_risk_consistent:
                bad_case_reasons.append("report risk mismatch")
            result = {
                "latency_ms": round(latency_ms, 4),
                "error": error,
                "node_count": len(output.get("node_traces", [])),
                "risk_consistent": risk_consistent,
                "has_report": has_report,
                "report_risk_consistent": report_risk_consistent,
                "pending_review": output.get("review_status") == "PENDING_REVIEW",
                "evidence_count": len(evidence),
                "grouping_correct": grouping_correct,
                "evidence_errors": evidence_errors,
                "bad_case_reasons": bad_case_reasons,
            }
            variant_cases[variant].append(result)
            case["variants"][variant] = result
        case.update(
            {
                "baseline_evidence_count": case["variants"]["baseline"]["evidence_count"],
                "multi_agent_evidence_count": case["variants"]["multi_agent"]["evidence_count"],
                "baseline_grouping_correct": case["variants"]["baseline"]["grouping_correct"],
                "multi_agent_grouping_correct": case["variants"]["multi_agent"]["grouping_correct"],
                "baseline_risk_consistent": case["variants"]["baseline"]["report_risk_consistent"],
                "multi_agent_risk_consistent": case["variants"]["multi_agent"]["report_risk_consistent"],
                "multi_agent_pending_review": case["variants"]["multi_agent"]["pending_review"],
            }
        )
        case_results.append(case)

    return {
        "comparison_scope": "rule_single_and_multi_workflow_structure_not_generation_quality",
        "narrative_provider": (
            narrative_provider.__class__.__name__ if narrative_provider else "template"
        ),
        "event_count": len(events),
        "rule_only": _variant_metrics(variant_cases["rule_only"], include_evidence=False),
        "baseline": _variant_metrics(variant_cases["baseline"], include_evidence=True),
        "multi_agent": _variant_metrics(variant_cases["multi_agent"], include_evidence=True),
        "quality_evaluation": {
            "llm_generation_quality_evaluated": False,
            "human_blind_review_performed": False,
            "note": "结构、引用和风险一致性不能替代摘要质量、业务处置质量或真实准确率评估。",
        },
        "bad_cases": [
            {
                "event_id": case["event_id"],
                "variant": variant,
                "reasons": case["variants"][variant]["bad_case_reasons"],
            }
            for case in case_results
            for variant in ("rule_only", "baseline", "multi_agent")
            if case["variants"][variant]["bad_case_reasons"]
        ],
        "cases": case_results,
    }


def write_evaluation_reports(
    output_dir: Path,
    provider: str,
    sentiment: dict[str, Any],
    risk: dict[str, Any],
    agents: dict[str, Any],
    aspect_sentiments: dict[str, Any] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in [
        ("sentiment.json", sentiment),
        ("risk.json", risk),
        ("agent_comparison.json", agents),
    ]:
        (output_dir / name).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if aspect_sentiments is not None:
        (output_dir / "aspect_sentiment.json").write_text(
            json.dumps(aspect_sentiments, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    aspect_summary = ""
    if aspect_sentiments is not None:
        aspect_summary = f"""
- 方面级情感成对 F1：{aspect_sentiments['pair_f1']:.4f}
- 方面级样本完全匹配率：{aspect_sentiments['exact_match_rate']:.4f}
- 已匹配方面情感正确率：{aspect_sentiments['sentiment_accuracy_on_matched_aspects']:.4f}
"""
    metrics = sentiment["metrics"]
    summary = f"""# 评估报告

> 本次指标按提供的数据和标注计算。使用合成数据时，仅用于功能验证与错误分析。

- 情感模型提供方：{provider}
- 情感样本数：{sentiment['sample_count']}
- Accuracy：{metrics['accuracy']:.4f}
- Macro-F1：{metrics['macro_f1']:.4f}
- 负面 Recall：{metrics['negative_recall']:.4f}
- 方面识别 F1：{metrics['aspect_f1']:.4f}
- 单文档平均耗时：{metrics['latency_ms_per_document']:.2f} ms
- Bad Case 数：{sentiment['bad_case_count']}
- 风险事件 Macro-F1：{risk['metrics']['macro_f1']:.4f}
- 高风险 Recall：{risk['high_risk_recall']:.4f}
- 低风险误报率：{risk['low_risk_false_alarm_rate']:.4f}
- 多 Agent 证据归并正确率：{agents['multi_agent']['evidence_grouping_accuracy']:.4f}
- 单 Agent 结构基线证据归并正确率：{agents['baseline']['evidence_grouping_accuracy']:.4f}
- 规则方案风险一致率：{agents['rule_only']['risk_consistency_rate']:.4f}
- 单 Agent 平均／P95 耗时：{agents['baseline']['average_latency_ms']:.4f}／{agents['baseline']['p95_latency_ms']:.4f} ms
- 多 Agent 平均／P95 耗时：{agents['multi_agent']['average_latency_ms']:.4f}／{agents['multi_agent']['p95_latency_ms']:.4f} ms
- 单 Agent／多 Agent 结构 Bad Case：{agents['baseline']['bad_case_count']}／{agents['multi_agent']['bad_case_count']}
{aspect_summary}
Agent 对照仅比较工作流结构与证据归并，不构成模型生成质量评价。
"""
    (output_dir / "summary.md").write_text(summary, encoding="utf-8")
