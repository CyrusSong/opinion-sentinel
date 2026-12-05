from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class DocumentCreate(BaseModel):
    source: str = "manual"
    external_id: str | None = None
    content: str = Field(min_length=1)
    url: str | None = None
    author: str | None = None
    published_at: datetime | None = None
    brand: str | None = None
    product: str | None = None


class DocumentOut(BaseModel):
    id: int
    source: str
    external_id: str | None
    content: str
    url: str | None
    brand: str | None
    product: str | None
    content_hash: str


class EventCreate(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    document_ids: list[int] = Field(min_length=1)
    brand: str | None = None
    product: str | None = None


class ReviewCreate(BaseModel):
    reviewer: str = Field(min_length=1, max_length=100)
    decision: Literal["APPROVED", "REJECTED"]
    comment: str | None = None


class CollectionSourceCreate(BaseModel):
    name: str = Field(min_length=1, max_length=150)
    source_type: Literal["rss", "csv"]
    uri: str = Field(min_length=1)
    enabled: bool = True
    interval_seconds: int = Field(default=3600, ge=30)
    config: dict[str, Any] = Field(default_factory=dict)


class AggregationRuleCreate(BaseModel):
    name: str = Field(min_length=1, max_length=150)
    brand: str = Field(min_length=1, max_length=100)
    product: str | None = Field(default=None, max_length=100)
    aspect: str | None = Field(default=None, max_length=100)
    window_minutes: int = Field(default=60, ge=1)
    min_documents: int = Field(default=3, ge=1)
    min_distinct_sources: int = Field(default=1, ge=1)
    enabled: bool = True
    auto_analyze: bool = True
    interval_seconds: int = Field(default=60, ge=30)


class EvaluationRunCreate(BaseModel):
    provider: Literal["heuristic", "transformers", "ollama"] = "transformers"


class AnnotationBuildCreate(BaseModel):
    seed: int = Field(default=42, ge=1)


class ArbitrationAspectCreate(BaseModel):
    aspect: str = Field(min_length=1, max_length=100)
    sentiment: Literal["POSITIVE", "NEUTRAL", "NEGATIVE"]
    evidence: str = Field(min_length=1, max_length=1000)


class AnnotationArbitrateCreate(BaseModel):
    sample_id: str = Field(min_length=1, max_length=100)
    arbitrator: str = Field(min_length=1, max_length=100)
    decision: Literal["RESOLVED", "NEEDS_REVIEW"]
    sentiment: Literal["POSITIVE", "NEUTRAL", "NEGATIVE"] | None = None
    aspect_sentiments: list[ArbitrationAspectCreate] = Field(default_factory=list)
    note: str = Field(default="", max_length=2000)


class AnnotationDocumentImportCreate(BaseModel):
    document_ids: list[int] = Field(min_length=1)
    authorization_reference: str = Field(min_length=1, max_length=500)
    authorization_confirmed: bool
    annotator_a: str = Field(default="A", min_length=1, max_length=100)
    annotator_b: str = Field(default="B", min_length=1, max_length=100)
    synthetic: bool = False


class AnnotationSubmissionCreate(BaseModel):
    annotator: str = Field(min_length=1, max_length=100)
    sentiment: Literal["POSITIVE", "NEUTRAL", "NEGATIVE"]
    aspect_sentiments: list[ArbitrationAspectCreate] = Field(default_factory=list)
    needs_review: bool = False


class AnnotationAssignCreate(BaseModel):
    annotator_a: str = Field(min_length=1, max_length=100)
    annotator_b: str = Field(min_length=1, max_length=100)


class LoginCreate(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=200)


class UserCreate(BaseModel):
    username: str = Field(min_length=2, max_length=100)
    display_name: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=12, max_length=200)
    role: Literal["ADMIN", "ANNOTATOR", "ARBITRATOR", "VIEWER"]
