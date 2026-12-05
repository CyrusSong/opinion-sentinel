from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class SentimentLabel(StrEnum):
    POSITIVE = "POSITIVE"
    NEUTRAL = "NEUTRAL"
    NEGATIVE = "NEGATIVE"


class RiskLevel(StrEnum):
    UNRATED = "UNRATED"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class EventStatus(StrEnum):
    NEW = "NEW"
    PENDING_REVIEW = "PENDING_REVIEW"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


@dataclass(slots=True)
class AspectSentiment:
    aspect: str
    sentiment: SentimentLabel
    keywords: list[str] = field(default_factory=list)
    evidence: str | None = None


@dataclass(slots=True)
class SentimentResult:
    sentiment: SentimentLabel
    polarity: float
    confidence: float
    aspects: list[AspectSentiment]
    model_version: str


@dataclass(slots=True)
class DocumentInput:
    source: str
    external_id: str | None
    content: str
    url: str | None = None
    author: str | None = None
    published_at: datetime | None = None
    collected_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    brand: str | None = None
    product: str | None = None


@dataclass(slots=True)
class IngestResult:
    document: Any
    created: bool


@dataclass(slots=True)
class EventMessage:
    topic: str
    key: str
    value: dict[str, Any]
