from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from time import perf_counter
from typing import Any

from app.agents.state import OpinionState


class AgentNodeError(RuntimeError):
    def __init__(
        self,
        *,
        node: str,
        trace_id: str,
        node_traces: list[dict[str, Any]],
        cause: Exception,
    ) -> None:
        super().__init__(f"{node} failed: {cause}")
        self.node = node
        self.trace_id = trace_id
        self.node_traces = node_traces
        self.cause = cause


def _output_summary(result: dict[str, Any]) -> dict[str, Any]:
    if "event_summary" in result:
        summary = result["event_summary"]
        return {
            "document_count": summary["document_count"],
            "source_count": summary["source_count"],
            "aspects": summary["aspects"],
        }
    if "sentiment_review" in result:
        review = result["sentiment_review"]
        return {
            "negative_count": review["negative_count"],
            "low_confidence_count": len(review["low_confidence_document_ids"]),
            "aspect_count": len(review["aspect_summary"]),
        }
    if "evidence" in result:
        return {
            "evidence_count": len(result["evidence"]),
            "source_reference_count": sum(
                len(item["duplicate_sources"]) for item in result["evidence"]
            ),
        }
    if "risk_result" in result:
        risk = result["risk_result"]
        return {
            "risk_score": risk["risk_score"],
            "risk_level": risk["risk_level"],
            "rule_version": risk["rule_version"],
        }
    if "report" in result:
        report = result["report"]
        return {
            "provider": report["provider"],
            "evidence_count": len(report["evidence_ids"]),
            "warning_count": len(report["warnings"]),
            "quality_gate_status": report.get("quality_gate", {}).get("status", "UNKNOWN"),
        }
    return {"output_keys": sorted(result)}


def trace_node(
    node: str,
    role: str,
    handler: Callable[[OpinionState], Awaitable[dict[str, Any]]],
) -> Callable[[OpinionState], Awaitable[dict[str, Any]]]:
    async def run(state: OpinionState) -> dict[str, Any]:
        previous = list(state.get("node_traces", []))
        started_at = datetime.now(UTC)
        started = perf_counter()
        trace: dict[str, Any] = {
            "sequence": len(previous) + 1,
            "node": node,
            "role": role,
            "status": "SUCCEEDED",
            "started_at": started_at.isoformat(),
            "input": {"document_count": len(state["documents"])},
        }
        try:
            result = await handler(state)
        except Exception as exc:
            trace.update(
                {
                    "status": "FAILED",
                    "finished_at": datetime.now(UTC).isoformat(),
                    "duration_ms": round((perf_counter() - started) * 1000, 2),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            raise AgentNodeError(
                node=node,
                trace_id=state["trace_id"],
                node_traces=[*previous, trace],
                cause=exc,
            ) from exc
        status = (
            "DEGRADED"
            if result.get("report", {}).get("provider") == "template-fallback"
            else "SUCCEEDED"
        )
        trace.update(
            {
                "status": status,
                "finished_at": datetime.now(UTC).isoformat(),
                "duration_ms": round((perf_counter() - started) * 1000, 2),
                "output": _output_summary(result),
            }
        )
        if status == "DEGRADED":
            trace["warnings"] = result["report"]["warnings"]
        return {**result, "node_traces": [trace]}

    return run
