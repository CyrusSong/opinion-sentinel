import json
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from app.agents.state import OpinionState


@dataclass(slots=True)
class Narrative:
    summary: str
    recommendation: str
    provider: str
    warnings: list[str] = field(default_factory=list)


class NarrativeProvider(Protocol):
    async def generate(self, state: OpinionState) -> Narrative: ...

    async def repair(
        self,
        state: OpinionState,
        violations: list[dict],
    ) -> Narrative: ...


class OllamaNarrativeProvider:
    """Local LLM adapter restricted to narrative text, never risk computation."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: float = 90,
        fallback_to_template: bool = True,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = httpx.Timeout(timeout_seconds)
        self._fallback_to_template = fallback_to_template

    async def generate(self, state: OpinionState) -> Narrative:
        summary = state["event_summary"]
        sentiment = state["sentiment_review"]
        fallback = Narrative(
            summary=(
                f"本事件聚合 {summary['document_count']} 条文本，"
                f"覆盖 {summary['source_count']} 个来源，"
                f"其中负面文本 {sentiment['negative_count']} 条。"
                "风险等级由规则引擎计算，报告仅整理已有分析与证据。"
            ),
            recommendation="请人工复核原始证据、来源可靠性和风险等级后再决定处置方式。",
            provider="template",
        )
        payload = {
            "event_summary": summary,
            "sentiment_review": sentiment,
            "risk_result": state["risk_result"],
            "evidence": state["evidence"],
        }
        request_body = {
            "model": self._model,
            "stream": False,
            "format": "json",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是舆情报告助手。只能依据输入 JSON 撰写内容，不得补充新事实、数字或结论。"
                        "不得修改风险等级。证据仅表示来源已记录，不表示事实已证实。"
                        "输出 JSON：{\"summary\":\"100字以内中文摘要\","
                        "\"recommendation\":\"80字以内人工复核与处置建议\"}。"
                    ),
                },
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            "options": {"temperature": 0.1},
        }
        try:
            async with httpx.AsyncClient(base_url=self._base_url, timeout=self._timeout) as client:
                response = await client.post("/api/chat", json=request_body)
                response.raise_for_status()
            content = response.json()["message"]["content"]
            parsed = json.loads(content)
            summary_text = str(parsed["summary"]).strip()
            recommendation = str(parsed["recommendation"]).strip()
            if not summary_text or not recommendation:
                raise ValueError("Ollama returned empty narrative fields")
            return Narrative(
                summary=summary_text,
                recommendation=recommendation,
                provider=f"ollama:{self._model}",
            )
        except Exception as exc:
            if not self._fallback_to_template:
                raise
            fallback.provider = "template-fallback"
            fallback.warnings = [f"Ollama unavailable: {type(exc).__name__}: {exc}"]
            return fallback

    async def repair(
        self,
        state: OpinionState,
        violations: list[dict],
    ) -> Narrative:
        current = state["report"]
        payload = {
            "event_summary": state["event_summary"],
            "sentiment_review": state["sentiment_review"],
            "risk_result": state["risk_result"],
            "evidence": state["evidence"],
            "current_report": {
                "summary": current["summary"],
                "recommendation": current["recommendation"],
            },
            "violations": violations,
        }
        request_body = {
            "model": self._model,
            "stream": False,
            "format": "json",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是舆情报告修复助手。只能依据输入 JSON 和原始证据修复报告。"
                        "必须覆盖 event_summary.aspects 中的全部问题方面，不得增加新事实或数字。"
                        "建议必须包含具体核查、沟通或处置动作，不得只复述风险指标或写占位语句。"
                        "不得建议删除负面信息、删帖、投诉或隐瞒证据。不得修改风险等级。"
                        "输出 JSON：{\"summary\":\"120字以内中文摘要\","
                        "\"recommendation\":\"100字以内具体人工复核与处置建议\"}。"
                    ),
                },
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            "options": {"temperature": 0.0},
        }
        async with httpx.AsyncClient(base_url=self._base_url, timeout=self._timeout) as client:
            response = await client.post("/api/chat", json=request_body)
            response.raise_for_status()
        parsed = json.loads(response.json()["message"]["content"])
        summary = str(parsed["summary"]).strip()
        recommendation = str(parsed["recommendation"]).strip()
        if not summary or not recommendation:
            raise ValueError("Ollama returned empty repaired narrative fields")
        return Narrative(
            summary=summary,
            recommendation=recommendation,
            provider=f"ollama:{self._model}",
        )
