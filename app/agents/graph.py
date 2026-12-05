from dataclasses import asdict
from uuid import uuid4

from langgraph.graph import END, StateGraph

from app.agents.nodes import (
    EventUnderstandingAgent,
    EvidenceVerificationAgent,
    ReportRepairAgent,
    SentimentReviewAgent,
    TemplateReportGenerator,
)
from app.agents.state import OpinionState
from app.agents.tracing import trace_node
from app.reporting import NarrativeProvider
from app.risk import RuleBasedRiskEngine

GRAPH_VERSION = "opinion-graph-v0.4"


def build_opinion_graph(
    risk_engine: RuleBasedRiskEngine,
    narrative_provider: NarrativeProvider | None = None,
):
    async def calculate_risk(state: OpinionState):
        result = risk_engine.evaluate(state["documents"])
        return {"risk_result": asdict(result)}

    def route_report(state: OpinionState) -> str:
        report = state["report"]
        if (
            report["quality_gate"]["status"] == "PASS"
            or state.get("repair_attempt", 0) >= 1
            or narrative_provider is None
            or report["provider"] == "template-fallback"
        ):
            return END
        return "report_repair"

    builder = StateGraph(OpinionState)
    builder.add_node(
        "event_understanding",
        trace_node("event_understanding", "事件理解 Agent", EventUnderstandingAgent()),
    )
    builder.add_node(
        "sentiment_review",
        trace_node("sentiment_review", "情感复核 Agent", SentimentReviewAgent()),
    )
    builder.add_node(
        "evidence_verification",
        trace_node("evidence_verification", "证据归并 Agent", EvidenceVerificationAgent()),
    )
    builder.add_node(
        "risk_engine",
        trace_node("risk_engine", "确定性风险规则（非 Agent）", calculate_risk),
    )
    builder.add_node(
        "report_generation",
        trace_node(
            "report_generation",
            "报告生成 Agent",
            TemplateReportGenerator(narrative_provider),
        ),
    )

    builder.set_entry_point("event_understanding")
    builder.add_edge("event_understanding", "sentiment_review")
    builder.add_edge("sentiment_review", "evidence_verification")
    builder.add_edge("evidence_verification", "risk_engine")
    builder.add_edge("risk_engine", "report_generation")
    if narrative_provider is not None:
        builder.add_node(
            "report_repair",
            trace_node(
                "report_repair",
                "报告修复 Agent（最多一次）",
                ReportRepairAgent(narrative_provider),
            ),
        )
        builder.add_edge("report_repair", END)
    builder.add_conditional_edges("report_generation", route_report)
    return builder.compile()


async def run_opinion_analysis(
    event_id: int,
    documents: list[dict],
    risk_engine: RuleBasedRiskEngine | None = None,
    narrative_provider: NarrativeProvider | None = None,
) -> OpinionState:
    graph = build_opinion_graph(
        risk_engine or RuleBasedRiskEngine(),
        narrative_provider=narrative_provider,
    )
    initial_state: OpinionState = {
        "event_id": event_id,
        "trace_id": uuid4().hex,
        "documents": documents,
        "node_traces": [],
        "repair_attempt": 0,
        "errors": [],
    }
    return await graph.ainvoke(initial_state)
