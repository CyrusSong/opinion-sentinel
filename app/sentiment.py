import asyncio
from typing import Any, Protocol

from app.domain import AspectSentiment, SentimentLabel, SentimentResult


class SentimentAnalyzer(Protocol):
    async def analyze(self, text: str) -> SentimentResult: ...


class HeuristicSentimentAnalyzer:
    """Offline development baseline; replace with a trained model for evaluation."""

    version = "heuristic-zh-v0.1"
    positive_words = {"满意", "优秀", "推荐", "可靠", "好评", "惊喜", "不错", "喜欢"}
    negative_words = {
        "失望", "投诉", "差评", "故障", "失控", "自燃", "起火", "拖延", "推诿",
        "失灵", "虚假宣传", "拒绝", "召回", "漏水", "退车", "维权", "敷衍",
    }
    aspect_keywords = {
        "安全": {"自燃", "起火", "刹车失灵", "失控", "召回", "安全隐患"},
        "续航": {"续航", "虚标", "掉电", "充电"},
        "售后": {"售后", "客服", "推诿", "敷衍", "维修", "拒绝"},
        "价格": {"价格", "降价", "涨价", "背刺", "权益"},
        "交付": {"交付", "提车", "延期", "拖延"},
    }
    severe_keywords = {"自燃", "起火", "刹车失灵", "失控", "召回", "安全隐患"}

    async def analyze(self, text: str) -> SentimentResult:
        positive_hits = {word for word in self.positive_words if word in text}
        negative_hits = {word for word in self.negative_words if word in text}
        polarity = max(-1.0, min(1.0, (len(positive_hits) - len(negative_hits)) / 3))
        sentiment = (
            SentimentLabel.POSITIVE
            if polarity > 0
            else SentimentLabel.NEGATIVE
            if polarity < 0
            else SentimentLabel.NEUTRAL
        )
        confidence = min(0.95, 0.50 + abs(polarity) * 0.45)
        aspects: list[AspectSentiment] = []
        for aspect, keywords in self.aspect_keywords.items():
            hits = sorted(keyword for keyword in keywords if keyword in text)
            if hits:
                aspects.append(
                    AspectSentiment(
                        aspect=aspect,
                        sentiment=sentiment,
                        keywords=hits,
                    )
                )
        return SentimentResult(
            sentiment=sentiment,
            polarity=polarity,
            confidence=confidence,
            aspects=aspects,
            model_version=self.version,
        )

    @classmethod
    def severity(cls, text: str) -> float:
        return 1.0 if any(keyword in text for keyword in cls.severe_keywords) else 0.0


class TransformersSentimentAnalyzer:
    """Optional Hugging Face adapter. Label mapping is model-specific."""

    def __init__(self, model_name: str, label_map: dict[str, SentimentLabel] | None = None) -> None:
        if not model_name:
            raise ValueError("SENTIMENT_MODEL_NAME is required for the transformers provider")
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError("Install the ML extra: pip install -e '.[ml]'") from exc
        self._classifier = pipeline("text-classification", model=model_name, top_k=None)
        self._model_name = model_name
        self._label_map = label_map or {
            "POS": SentimentLabel.POSITIVE,
            "POSITIVE": SentimentLabel.POSITIVE,
            "NEG": SentimentLabel.NEGATIVE,
            "NEGATIVE": SentimentLabel.NEGATIVE,
            "NEU": SentimentLabel.NEUTRAL,
            "NEUTRAL": SentimentLabel.NEUTRAL,
        }

    async def analyze(self, text: str) -> SentimentResult:
        import asyncio

        raw: Any = await asyncio.to_thread(self._classifier, text, truncation=True)
        scores = raw[0] if raw and isinstance(raw[0], list) else raw
        best = max(scores, key=lambda item: item["score"])
        label = self._label_map.get(str(best["label"]).upper())
        if label is None:
            raise ValueError(f"Unmapped model label: {best['label']}")
        polarity = float(best["score"]) * (
            1 if label == SentimentLabel.POSITIVE else -1 if label == SentimentLabel.NEGATIVE else 0
        )
        return SentimentResult(
            sentiment=label,
            polarity=polarity,
            confidence=float(best["score"]),
            aspects=[],
            model_version=self._model_name,
        )


class HybridSentimentAnalyzer:
    """Use a real model for polarity and a replaceable extractor for aspect keywords."""

    def __init__(self, base: SentimentAnalyzer) -> None:
        self._base = base
        self._aspect_extractor = HeuristicSentimentAnalyzer()

    async def analyze(self, text: str) -> SentimentResult:
        result, heuristic = await asyncio.gather(
            self._base.analyze(text),
            self._aspect_extractor.analyze(text),
        )
        result.aspects = [
            AspectSentiment(
                aspect=aspect.aspect,
                sentiment=result.sentiment,
                keywords=aspect.keywords,
            )
            for aspect in heuristic.aspects
        ]
        return result
