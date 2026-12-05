from dataclasses import asdict
from uuid import uuid4

from app.agents.nodes import EventUnderstandingAgent, TemplateReportGenerator
from app.agents.state import OpinionState
from app.agents.tracing import trace_node
from app.reporting import NarrativeProvider
from app.risk import RuleBasedRiskEngine


async def run_single_agent_analysis(
    event_id: int,
    documents: list[dict],
    risk_engine: RuleBasedRiskEngine | None = None,
    narrative_provider: NarrativeProvider | None = None,
) -> OpinionState:
    """One consolidated structural agent, intentionally without repost grouping."""

    async def execute(state: OpinionState) -> dict:
        state.update(await EventUnderstandingAgent()(state))
        sentiment_review = {
            "negative_count": sum(doc["sentiment"] == "NEGATIVE" for doc in documents),
            "low_confidence_document_ids": [
                doc["id"] for doc in documents if doc["confidence"] < 0.60
            ],
            "aspect_summary": {},
        }
        risk_result = asdict((risk_engine or RuleBasedRiskEngine()).evaluate(documents))
        evidence = [
            {
                "evidence_id": f"E{index}",
                "document_id": document["id"],
                "source": document["source"],
                "url": document.get("url"),
                "quote": document["content"][:180],
                "duplicate_sources": [document["source"]],
                "verification_status": "SOURCE_RECORDED",
                "note": "结构基线未执行转载归并",
            }
            for index, document in enumerate(documents, start=1)
        ]
        state.update(
            {
                "sentiment_review": sentiment_review,
                "risk_result": risk_result,
                "evidence": evidence,
            }
        )
        report_result = await TemplateReportGenerator(narrative_provider)(state)
        if narrative_provider is None:
            report_result["report"]["provider"] = "single-agent-structure-baseline"
        return {
            "event_summary": state["event_summary"],
            "sentiment_review": sentiment_review,
            "risk_result": risk_result,
            "evidence": evidence,
            **report_result,
        }

    state: OpinionState = {
        "event_id": event_id,
        "trace_id": uuid4().hex,
        "documents": documents,
        "node_traces": [],
        "errors": [],
    }
    return await trace_node("single_agent", "单节点整合 Agent", execute)(state)
