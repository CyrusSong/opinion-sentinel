from collections import Counter


def summarize_events(events: list[dict], documents: list[dict]) -> dict[str, int]:
    return {
        "documents": len(documents),
        "analyzed_documents": sum(item.get("analysis") is not None for item in documents),
        "events": len(events),
        "pending_review": sum(item.get("status") == "PENDING_REVIEW" for item in events),
        "high_risk": sum(item.get("risk_level") == "HIGH" for item in events),
    }


def risk_distribution(events: list[dict]) -> dict[str, int]:
    counts = Counter(item.get("risk_level", "UNRATED") for item in events)
    return {level: counts[level] for level in ["HIGH", "MEDIUM", "LOW", "UNRATED"]}
