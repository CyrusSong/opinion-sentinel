import csv
import json
from pathlib import Path
from typing import Any

SENTIMENT_LABELS = {"POSITIVE", "NEUTRAL", "NEGATIVE"}
ASPECT_LABELS = {"安全", "售后", "续航", "价格", "交付", "其他"}


def validate_aspect_sample(sample: dict[str, Any]) -> None:
    if not sample.get("sample_id") or not sample.get("text"):
        raise ValueError("sample_id and text are required")
    if sample.get("sentiment") not in SENTIMENT_LABELS:
        raise ValueError(f"Invalid overall sentiment: {sample.get('sentiment')}")
    records = sample.get("aspect_sentiments", [])
    sample_aspects = set(sample.get("aspects", []))
    record_aspects = {record.get("aspect") for record in records}
    if sample_aspects != record_aspects:
        raise ValueError(f"{sample['sample_id']}: aspects and aspect_sentiments differ")
    for record in records:
        if record.get("aspect") not in ASPECT_LABELS:
            raise ValueError(f"Invalid aspect: {record.get('aspect')}")
        if record.get("sentiment") not in SENTIMENT_LABELS:
            raise ValueError(f"Invalid aspect sentiment: {record.get('sentiment')}")
        evidence = record.get("evidence", "")
        if evidence and evidence not in sample["text"]:
            raise ValueError(f"{sample['sample_id']}: evidence must be a substring of text")


def load_aspect_samples(path: Path) -> list[dict[str, Any]]:
    samples = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    for sample in samples:
        validate_aspect_sample(sample)
    return samples


def load_annotation_csv(path: Path) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            sample_id = row["sample_id"].strip()
            if not sample_id:
                raise ValueError("CSV row has empty sample_id")
            sample = grouped.setdefault(
                sample_id,
                {
                    "sample_id": sample_id,
                    "text": row["text"],
                    "sentiment": row["sentiment"],
                    "aspects": [],
                    "aspect_sentiments": [],
                    "difficulty": row.get("difficulty") or "normal",
                    "source": row.get("source") or "authorized",
                    "url": row.get("url") or None,
                    "published_at": row.get("published_at") or None,
                    "brand": row.get("brand") or None,
                    "product": row.get("product") or None,
                    "annotator": row.get("annotator") or None,
                    "needs_review": str(row.get("needs_review", "")).lower()
                    in {"1", "true", "yes"},
                    "notes": row.get("notes") or "",
                },
            )
            aspect = row.get("aspect", "").strip()
            if not aspect:
                continue
            if aspect not in sample["aspects"]:
                sample["aspects"].append(aspect)
            sample["aspect_sentiments"].append(
                {
                    "aspect": aspect,
                    "sentiment": row["aspect_sentiment"],
                    "evidence": row.get("evidence", ""),
                }
            )
    samples = list(grouped.values())
    for sample in samples:
        validate_aspect_sample(sample)
    return samples


def export_annotation_csv(samples: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "sample_id", "text", "sentiment", "aspect", "aspect_sentiment", "evidence",
        "difficulty", "source", "url", "published_at", "brand", "product",
        "annotator", "needs_review", "notes",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for sample in samples:
            validate_aspect_sample(sample)
            records = sample["aspect_sentiments"] or [
                {"aspect": "", "sentiment": "", "evidence": ""}
            ]
            for record in records:
                writer.writerow(
                    {
                        "sample_id": sample["sample_id"],
                        "text": sample["text"],
                        "sentiment": sample["sentiment"],
                        "aspect": record["aspect"],
                        "aspect_sentiment": record["sentiment"],
                        "evidence": record["evidence"],
                        "difficulty": sample.get("difficulty", "normal"),
                        "source": sample.get("source", "authorized"),
                        "url": sample.get("url") or "",
                        "published_at": sample.get("published_at") or "",
                        "brand": sample.get("brand") or "",
                        "product": sample.get("product") or "",
                        "annotator": sample.get("annotator") or "",
                        "needs_review": sample.get("needs_review", False),
                        "notes": sample.get("notes", ""),
                    }
                )
