import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SENTIMENT_LABELS = {"POSITIVE", "NEUTRAL", "NEGATIVE"}


def load_annotation_tasks(path: Path) -> list[dict[str, Any]]:
    tasks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    for task in tasks:
        annotations = task.get("annotations", [])
        if len(annotations) != 2:
            raise ValueError(f"{task['sample_id']}: exactly two annotations are required")
        if annotations[0]["annotator"] == annotations[1]["annotator"]:
            raise ValueError(f"{task['sample_id']}: annotators must be different")
        if not task.get("event_id"):
            raise ValueError(f"{task['sample_id']}: event_id is required for grouped splitting")
    return tasks


def aspect_pairs(annotation: dict[str, Any]) -> Counter:
    return Counter(
        (record["aspect"], record["sentiment"])
        for record in annotation.get("aspect_sentiments", [])
    )


def evidence_map(annotation: dict[str, Any]) -> dict[tuple[str, str], list[str]]:
    result: dict[tuple[str, str], list[str]] = defaultdict(list)
    for record in annotation.get("aspect_sentiments", []):
        key = (record["aspect"], record["sentiment"])
        result[key].append(" ".join(record.get("evidence", "").split()))
    return result


def cohens_kappa(left: list[str], right: list[str], labels: set[str]) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("Kappa requires two non-empty label lists of equal length")
    observed = sum(a == b for a, b in zip(left, right, strict=True)) / len(left)
    left_counts = Counter(left)
    right_counts = Counter(right)
    total = len(left)
    expected = sum((left_counts[label] / total) * (right_counts[label] / total) for label in labels)
    return 1.0 if expected == observed == 1.0 else (observed - expected) / (1 - expected)


def pair_metrics(left: Counter, right: Counter) -> dict[str, float]:
    true_positive = sum((left & right).values())
    false_positive = sum((right - left).values())
    false_negative = sum((left - right).values())
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }


def agreement_report(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    overall_left: list[str] = []
    overall_right: list[str] = []
    pair_left = Counter()
    pair_right = Counter()
    pair_labels_left: list[str] = []
    pair_labels_right: list[str] = []
    exact_label = 0
    exact_pairs = 0
    exact_evidence = 0
    conflicts = []

    for task in tasks:
        first, second = task["annotations"]
        first_pairs = aspect_pairs(first)
        second_pairs = aspect_pairs(second)
        overall_left.append(first["sentiment"])
        overall_right.append(second["sentiment"])
        pair_left.update(first_pairs)
        pair_right.update(second_pairs)
        pair_labels_left.extend(sorted(f"{aspect}:{label}" for aspect, label in first_pairs.elements()))
        pair_labels_right.extend(sorted(f"{aspect}:{label}" for aspect, label in second_pairs.elements()))
        label_same = first["sentiment"] == second["sentiment"]
        pairs_same = first_pairs == second_pairs
        evidence_same = evidence_map(first) == evidence_map(second)
        exact_label += int(label_same)
        exact_pairs += int(pairs_same)
        exact_evidence += int(evidence_same)
        types = []
        if not label_same:
            types.append("OVERALL_SENTIMENT")
        if not pairs_same:
            types.append("ASPECT_SENTIMENT")
        if not evidence_same:
            types.append("EVIDENCE")
        if types or first.get("needs_review") or second.get("needs_review"):
            conflicts.append(
                {
                    "sample_id": task["sample_id"],
                    "event_id": task["event_id"],
                    "text": task["text"],
                    "conflict_types": types or ["NEEDS_REVIEW"],
                    "first": first,
                    "second": second,
                }
            )

    count = len(tasks)
    aspect_kappa_comparable = len(pair_labels_left) == len(pair_labels_right)
    return {
        "sample_count": count,
        "overall_label_agreement_rate": exact_label / count if count else 0.0,
        "aspect_pair_exact_agreement_rate": exact_pairs / count if count else 0.0,
        "evidence_exact_agreement_rate": exact_evidence / count if count else 0.0,
        "overall_sentiment_kappa": cohens_kappa(overall_left, overall_right, SENTIMENT_LABELS) if count else 0.0,
        "aspect_sentiment_kappa": (
            cohens_kappa(
                pair_labels_left,
                pair_labels_right,
                set(pair_labels_left) | set(pair_labels_right),
            )
            if aspect_kappa_comparable and pair_labels_left
            else 0.0
        ),
        "aspect_kappa_comparable": aspect_kappa_comparable,
        "aspect_pair_f1": pair_metrics(pair_left, pair_right),
        "conflict_count": len(conflicts),
        "conflicts": conflicts,
    }


def validate_arbitration(task: dict[str, Any], arbitration: dict[str, Any]) -> None:
    arbitrator = arbitration.get("arbitrator", "").strip()
    annotators = {annotation["annotator"] for annotation in task["annotations"]}
    if not arbitrator:
        raise ValueError("arbitrator is required")
    if arbitrator in annotators:
        raise ValueError("arbitrator must be different from both original annotators")
    if arbitration.get("decision") not in {"RESOLVED", "NEEDS_REVIEW"}:
        raise ValueError("decision must be RESOLVED or NEEDS_REVIEW")
    if arbitration["decision"] == "NEEDS_REVIEW":
        return
    if arbitration.get("sentiment") not in SENTIMENT_LABELS:
        raise ValueError("a valid sentiment is required when arbitration resolves a sample")
    for record in arbitration.get("aspect_sentiments", []):
        aspect = record.get("aspect", "").strip()
        evidence = record.get("evidence", "")
        if not aspect:
            raise ValueError("arbitration aspect cannot be empty")
        if record.get("sentiment") not in SENTIMENT_LABELS:
            raise ValueError("arbitration aspect sentiment is invalid")
        if not evidence or evidence not in task["text"]:
            raise ValueError("arbitration evidence must be a continuous substring of the source text")


def arbitrated_sample(task: dict[str, Any], arbitration: dict[str, Any]) -> dict[str, Any]:
    return {
        "sample_id": task["sample_id"],
        "event_id": task["event_id"],
        "text": task["text"],
        "sentiment": arbitration["sentiment"],
        "aspects": sorted({record["aspect"] for record in arbitration.get("aspect_sentiments", [])}),
        "aspect_sentiments": arbitration.get("aspect_sentiments", []),
        "difficulty": task.get("difficulty", "normal"),
        "source": task.get("source", "synthetic"),
        "needs_review": False,
        "resolution_status": "ARBITRATED",
        "arbitration": arbitration,
    }


def resolve_tasks(
    tasks: list[dict[str, Any]],
    arbitrations: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    latest_arbitrations = {record["sample_id"]: record for record in arbitrations or []}
    resolved = []
    needs_review = []
    for task in tasks:
        first, second = task["annotations"]
        agreed = (
            first["sentiment"] == second["sentiment"]
            and aspect_pairs(first) == aspect_pairs(second)
            and evidence_map(first) == evidence_map(second)
            and not first.get("needs_review")
            and not second.get("needs_review")
        )
        arbitration = latest_arbitrations.get(task["sample_id"])
        if arbitration is not None:
            validate_arbitration(task, arbitration)
        if agreed:
            resolved.append(
                {
                    "sample_id": task["sample_id"],
                    "event_id": task["event_id"],
                    "text": task["text"],
                    "sentiment": first["sentiment"],
                    "aspects": task.get("aspects", []),
                    "aspect_sentiments": first.get("aspect_sentiments", []),
                    "difficulty": task.get("difficulty", "normal"),
                    "source": task.get("source", "synthetic"),
                    "needs_review": False,
                    "resolution_status": "AGREED",
                }
            )
        elif arbitration and arbitration["decision"] == "RESOLVED":
            resolved.append(arbitrated_sample(task, arbitration))
        else:
            needs_review.append(
                {
                    **task,
                    "needs_review": True,
                    "resolution_status": "NEEDS_REVIEW",
                    **({"arbitration": arbitration} if arbitration else {}),
                }
            )
    return resolved, needs_review


def split_dataset(
    samples: list[dict[str, Any]],
    train_ratio: float = 0.7,
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    if train_ratio <= 0 or validation_ratio < 0 or test_ratio < 0:
        raise ValueError("Split ratios must be positive or zero")
    if abs(train_ratio + validation_ratio + test_ratio - 1.0) > 1e-9:
        raise ValueError("Split ratios must sum to 1.0")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        if not sample.get("needs_review"):
            grouped[sample["event_id"]].append(sample)
    event_ids = sorted(grouped)
    random.Random(seed).shuffle(event_ids)
    train_end = int(len(event_ids) * train_ratio)
    validation_end = train_end + int(len(event_ids) * validation_ratio)
    return {
        "train": [sample for event_id in event_ids[:train_end] for sample in grouped[event_id]],
        "validation": [sample for event_id in event_ids[train_end:validation_end] for sample in grouped[event_id]],
        "test": [sample for event_id in event_ids[validation_end:] for sample in grouped[event_id]],
    }


def build_dataset(
    tasks: list[dict[str, Any]],
    seed: int = 42,
    arbitrations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    resolved, needs_review = resolve_tasks(tasks, arbitrations=arbitrations)
    return {
        "agreement": agreement_report(tasks),
        "resolved_samples": resolved,
        "needs_review": needs_review,
        "arbitrated_count": sum(
            sample["resolution_status"] == "ARBITRATED" for sample in resolved
        ),
        "splits": split_dataset(resolved, seed=seed),
    }


def write_jsonl(path: Path, samples: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(sample, ensure_ascii=False) + "\n" for sample in samples),
        encoding="utf-8",
        newline="\n",
    )
