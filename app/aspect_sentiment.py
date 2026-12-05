import json
from typing import Any

import httpx
from pydantic import BaseModel, Field, field_validator

from app.domain import AspectSentiment, SentimentLabel, SentimentResult
from app.sentiment import HeuristicSentimentAnalyzer


def normalize_sentiment(value: Any) -> str:
    labels = {
        "正面": "POSITIVE",
        "中性": "NEUTRAL",
        "负面": "NEGATIVE",
    }
    normalized = str(value).strip().upper()
    return labels.get(str(value).strip(), normalized)


class AspectOutput(BaseModel):
    aspect: str
    sentiment: SentimentLabel
    evidence: str

    @field_validator("sentiment", mode="before")
    @classmethod
    def normalize_label(cls, value: Any) -> str:
        return normalize_sentiment(value)


class AspectAnalysisOutput(BaseModel):
    sentiment: SentimentLabel
    confidence: float = Field(default=0.5, ge=0, le=1)
    aspects: list[AspectOutput]

    @field_validator("sentiment", mode="before")
    @classmethod
    def normalize_label(cls, value: Any) -> str:
        return normalize_sentiment(value)


class OllamaAspectSentimentAnalyzer:
    """Local structured aspect+sentiment+evidence extraction with one repair attempt."""

    allowed_aspects = {"安全", "售后", "续航", "价格", "交付", "其他"}

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: float = 90,
        fallback_to_heuristic: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = httpx.Timeout(timeout_seconds)
        self._fallback_to_heuristic = fallback_to_heuristic
        self._transport = transport

    @staticmethod
    def _extract_json(content: str) -> dict[str, Any]:
        stripped = content.strip()
        if stripped.startswith("```"):
            stripped = stripped.strip("`").removeprefix("json").strip()
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Model response does not contain a JSON object")
        return json.loads(stripped[start : end + 1])

    async def _call_model(self, text: str, previous_error: str | None) -> AspectAnalysisOutput:
        repair = (
            f"\n上一次输出有错误：{previous_error}\n请修正并只返回符合要求的 JSON。"
            if previous_error
            else ""
        )
        body = {
            "model": self._model,
            "stream": False,
            "format": "json",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是方面级情感分析器。只允许使用方面：安全、售后、续航、价格、交付、其他。"
                        "情感只允许 POSITIVE、NEUTRAL、NEGATIVE。允许同一文本有多个方面，"
                        "也允许同一方面有多条不同情感。每条方面记录的 evidence 必须是原文连续子串，"
                        "不得编造原文不存在的内容。事实是否属实与情感分开处理。"
                        "只输出 JSON：{\"sentiment\":\"NEGATIVE\",\"confidence\":0.8,"
                        "\"aspects\":[{\"aspect\":\"售后\",\"sentiment\":\"NEGATIVE\","
                        "\"evidence\":\"原文证据\"}]}。没有方面时 aspects 为 []。"
                    ),
                },
                {"role": "user", "content": f"原文：{text}{repair}"},
            ],
            "options": {"temperature": 0.0, "num_predict": 512},
            "think": False,
        }
        async with httpx.AsyncClient(
            base_url=self._base_url,
            timeout=self._timeout,
            transport=self._transport,
        ) as client:
            response = await client.post("/api/chat", json=body)
            response.raise_for_status()
        content = response.json()["message"]["content"]
        return AspectAnalysisOutput.model_validate(self._extract_json(content))

    async def analyze(self, text: str) -> SentimentResult:
        errors: list[str] = []
        for _ in range(2):
            try:
                output = await self._call_model(
                    text,
                    previous_error=errors[-1] if errors else None,
                )
                aspects = []
                for item in output.aspects:
                    if item.aspect not in self.allowed_aspects:
                        raise ValueError(f"Unsupported aspect: {item.aspect}")
                    if not item.evidence or item.evidence not in text:
                        raise ValueError(
                            f"Aspect evidence is not an original-text substring: {item.evidence}"
                        )
                    aspects.append(
                        AspectSentiment(
                            aspect=item.aspect,
                            sentiment=item.sentiment,
                            keywords=[item.evidence],
                            evidence=item.evidence,
                        )
                    )
                polarity = (
                    output.confidence
                    if output.sentiment == SentimentLabel.POSITIVE
                    else -output.confidence
                    if output.sentiment == SentimentLabel.NEGATIVE
                    else 0.0
                )
                return SentimentResult(
                    sentiment=output.sentiment,
                    polarity=polarity,
                    confidence=output.confidence,
                    aspects=aspects,
                    model_version=f"ollama-aspect:{self._model}",
                )
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")

        if self._fallback_to_heuristic:
            result = await HeuristicSentimentAnalyzer().analyze(text)
            result.model_version = f"heuristic-fallback:{self._model}"
            return result
        raise ValueError(f"Ollama aspect analysis failed: {errors}")
