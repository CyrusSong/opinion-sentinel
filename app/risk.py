from dataclasses import dataclass

from app.domain import RiskLevel, SentimentLabel
from app.sentiment import HeuristicSentimentAnalyzer


@dataclass(slots=True)
class RiskResult:
    risk_score: float
    risk_level: RiskLevel
    rule_version: str
    reasons: list[str]
    factors: dict[str, float]
    requires_human_review: bool


class RuleBasedRiskEngine:
    """Explainable initial rules. Calibrate weights and thresholds with labeled events."""

    version = "risk-rules-v0.1"

    def evaluate(self, documents: list[dict]) -> RiskResult:
        if not documents:
            raise ValueError("Risk evaluation requires at least one document")

        count = len(documents)
        negative_count = sum(doc["sentiment"] == SentimentLabel.NEGATIVE for doc in documents)
        negative_ratio = negative_count / count
        sources = {doc["source"] for doc in documents}
        source_diversity = min(len(sources) / 3, 1.0)
        volume_signal = min(count / 10, 1.0)
        severity = max(HeuristicSentimentAnalyzer.severity(doc["content"]) for doc in documents)
        average_confidence = sum(doc["confidence"] for doc in documents) / count

        if negative_count == 0:
            score = 0.0
        else:
            score = (
                0.45 * negative_ratio
                + 0.20 * source_diversity
                + 0.15 * volume_signal
                + 0.20 * severity
            )
        score = round(max(0.0, min(score, 1.0)), 4)
        if score >= 0.65:
            level = RiskLevel.HIGH
        elif score >= 0.35:
            level = RiskLevel.MEDIUM
        else:
            level = RiskLevel.LOW

        reasons: list[str] = []
        if negative_ratio >= 0.4:
            reasons.append(f"负面文本占比为 {negative_ratio:.0%}")
        if len(sources) >= 2:
            reasons.append(f"相关信息来自 {len(sources)} 个不同来源")
        if count >= 5:
            reasons.append(f"事件已聚合 {count} 条文本")
        if severity:
            reasons.append("文本包含安全类高风险关键词")
        if not reasons:
            reasons.append("当前未达到显著风险阈值，继续保持监测")

        low_confidence_negative = any(
            doc["sentiment"] == SentimentLabel.NEGATIVE and doc["confidence"] < 0.60
            for doc in documents
        )
        return RiskResult(
            risk_score=score,
            risk_level=level,
            rule_version=self.version,
            reasons=reasons,
            factors={
                "negative_ratio": round(negative_ratio, 4),
                "source_diversity": round(source_diversity, 4),
                "volume_signal": round(volume_signal, 4),
                "severity": severity,
                "average_confidence": round(average_confidence, 4),
            },
            requires_human_review=level != RiskLevel.LOW or low_confidence_negative,
        )
