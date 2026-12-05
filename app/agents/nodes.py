from collections import defaultdict
from typing import Any

from app.agents.state import OpinionState
from app.domain import EventStatus, SentimentLabel
from app.report_quality_gate import evaluate_report_quality
from app.reporting import Narrative, NarrativeProvider


class EventUnderstandingAgent:
    async def __call__(self, state: OpinionState) -> dict[str, Any]:
        documents = state["documents"]
        negative = next(
            (doc for doc in documents if doc["sentiment"] == SentimentLabel.NEGATIVE),
            documents[0],
        )
        brand = next((doc.get("brand") for doc in documents if doc.get("brand")), None)
        product = next((doc.get("product") for doc in documents if doc.get("product")), None)
        aspects = sorted(
            {
                aspect["aspect"]
                for doc in documents
                for aspect in doc.get("aspects", [])
            }
        )
        summary = {
            "title": f"{brand or '相关品牌'}舆情事件：{negative['content'][:28]}",
            "brand": brand,
            "product": product,
            "document_count": len(documents),
            "source_count": len({doc["source"] for doc in documents}),
            "aspects": aspects,
            "timeline": sorted(
                doc["published_at"] for doc in documents if doc.get("published_at")
            ),
        }
        return {"event_summary": summary}


class SentimentReviewAgent:
    async def __call__(self, state: OpinionState) -> dict[str, Any]:
        documents = state["documents"]
        aspect_counts: dict[str, dict[str, int]] = defaultdict(
            lambda: {"mentions": 0, "negative": 0}
        )
        for doc in documents:
            for aspect in doc.get("aspects", []):
                name = aspect["aspect"]
                aspect_counts[name]["mentions"] += 1
                if doc["sentiment"] == SentimentLabel.NEGATIVE:
                    aspect_counts[name]["negative"] += 1
        review = {
            "negative_count": sum(
                doc["sentiment"] == SentimentLabel.NEGATIVE for doc in documents
            ),
            "low_confidence_document_ids": [
                doc["id"] for doc in documents if doc["confidence"] < 0.60
            ],
            "aspect_summary": dict(aspect_counts),
        }
        return {"sentiment_review": review}


class EvidenceVerificationAgent:
    """Groups reposts and preserves source evidence without claiming factual verification."""

    async def __call__(self, state: OpinionState) -> dict[str, Any]:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for doc in state["documents"]:
            groups[doc["content_hash"]].append(doc)

        evidence: list[dict[str, Any]] = []
        ordered_groups = sorted(
            groups.values(),
            key=lambda group: min(doc["id"] for doc in group),
        )
        for index, group in enumerate(ordered_groups, start=1):
            representative = group[0]
            evidence.append(
                {
                    "evidence_id": f"E{index}",
                    "document_id": representative["id"],
                    "source": representative["source"],
                    "url": representative.get("url"),
                    "quote": representative["content"][:180],
                    "duplicate_sources": sorted({doc["source"] for doc in group}),
                    "verification_status": "SOURCE_RECORDED",
                    "note": "相同内容已归并，转载不作为独立事实证据",
                }
            )
        return {"evidence": evidence}


def assemble_report(
    state: OpinionState,
    *,
    report_text: str,
    recommendation: str,
    provider: str,
    warnings: list[str],
    repair_attempt: int | None = None,
    repair_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    summary = state["event_summary"]
    risk = state["risk_result"]
    sentiment = state["sentiment_review"]
    evidence = state["evidence"]
    quality_gate = evaluate_report_quality(
        event_summary=summary,
        report_summary=report_text,
        recommendation=recommendation,
    )
    quality_warnings = [
        f"QUALITY_GATE {item['code']}: {item['message']}"
        for item in quality_gate["violations"]
    ]
    attempt = state.get("repair_attempt", 0) if repair_attempt is None else repair_attempt
    history = repair_history or []
    markdown = [
        f"# {summary['title']}",
        "",
        f"- 风险等级：{risk['risk_level']}",
        f"- 风险分：{risk['risk_score']}",
        f"- 规则版本：{risk['rule_version']}",
        f"- 报告提供方：{provider}",
        f"- 报告修复次数：{attempt}",
        "",
        "## 事件摘要",
        report_text,
        "",
        "## 风险原因",
        *[f"- {reason}" for reason in risk["reasons"]],
        "",
        "## 处置建议",
        recommendation,
        "",
        "## 报告质量门槛",
        f"- 状态：{quality_gate['status']}",
        *[
            f"- {item['code']}：{item['message']}"
            for item in quality_gate["violations"]
        ],
        "",
        "## 证据",
        *[
            f"- [{item['evidence_id']}] {item['quote']} "
            f"（来源：{item['source']}，状态：{item['verification_status']}）"
            for item in evidence
        ],
        "",
        "> 当前状态为待人工审核，不能将本报告视为已确认的事实结论。",
    ]
    return {
        "event_id": state["event_id"],
        "title": summary["title"],
        "summary": report_text,
        "recommendation": recommendation,
        "provider": provider,
        "warnings": [*warnings, *quality_warnings],
        "quality_gate": quality_gate,
        "repair_attempt": attempt,
        "repair_history": history,
        "risk_score": risk["risk_score"],
        "risk_level": risk["risk_level"],
        "reasons": risk["reasons"],
        "aspect_summary": sentiment["aspect_summary"],
        "evidence_ids": [item["evidence_id"] for item in evidence],
        "markdown": "\n".join(markdown),
    }


class TemplateReportGenerator:
    """Deterministic report contract with an optional local narrative provider."""

    def __init__(self, narrative_provider: NarrativeProvider | None = None) -> None:
        self._narrative_provider = narrative_provider

    async def __call__(self, state: OpinionState) -> dict[str, Any]:
        summary = state["event_summary"]
        sentiment = state["sentiment_review"]
        fallback_text = (
            f"本事件聚合 {summary['document_count']} 条文本，"
            f"覆盖 {summary['source_count']} 个来源，"
            f"其中负面文本 {sentiment['negative_count']} 条。"
            "风险等级由规则引擎计算，报告仅整理已有分析与证据。"
        )
        if self._narrative_provider:
            narrative = await self._narrative_provider.generate(state)
        else:
            narrative = Narrative(
                summary=fallback_text,
                recommendation="请人工复核原始证据、来源可靠性和风险等级后再决定处置方式。",
                provider="template",
            )
        return {
            "report": assemble_report(
                state,
                report_text=narrative.summary,
                recommendation=narrative.recommendation,
                provider=narrative.provider,
                warnings=narrative.warnings,
            ),
            "review_status": EventStatus.PENDING_REVIEW,
        }


class ReportRepairAgent:
    def __init__(self, narrative_provider: NarrativeProvider) -> None:
        self._narrative_provider = narrative_provider

    async def __call__(self, state: OpinionState) -> dict[str, Any]:
        current = state["report"]
        violations = current["quality_gate"]["violations"]
        attempt = state.get("repair_attempt", 0) + 1
        history_entry = {
            "attempt": attempt,
            "before_status": current["quality_gate"]["status"],
            "violations": violations,
        }
        try:
            narrative = await self._narrative_provider.repair(state, violations)
        except Exception as exc:
            history_entry.update(
                {
                    "status": "FAILED",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            return {
                "repair_attempt": attempt,
                "report": {
                    **current,
                    "repair_attempt": attempt,
                    "repair_history": [
                        *current.get("repair_history", []),
                        history_entry,
                    ],
                    "warnings": [
                        *current["warnings"],
                        f"REPAIR_FAILED: {type(exc).__name__}: {exc}",
                    ],
                },
            }
        history_entry["status"] = "SUCCEEDED"
        base_warnings = [
            warning
            for warning in current["warnings"]
            if not warning.startswith(("QUALITY_GATE", "REPAIR_FAILED"))
        ]
        repaired = assemble_report(
            state,
            report_text=narrative.summary,
            recommendation=narrative.recommendation,
            provider=narrative.provider,
            warnings=base_warnings,
            repair_attempt=attempt,
            repair_history=[*current.get("repair_history", []), history_entry],
        )
        repaired["repair_history"][-1]["after_status"] = repaired["quality_gate"]["status"]
        return {"report": repaired, "repair_attempt": attempt}
