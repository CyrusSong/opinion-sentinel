import operator
from typing import Annotated, Any, TypedDict


class OpinionState(TypedDict, total=False):
    event_id: int
    trace_id: str
    documents: list[dict[str, Any]]
    event_summary: dict[str, Any]
    sentiment_review: dict[str, Any]
    evidence: list[dict[str, Any]]
    risk_result: dict[str, Any]
    report: dict[str, Any]
    review_status: str
    repair_attempt: int
    node_traces: Annotated[list[dict[str, Any]], operator.add]
    errors: list[str]
