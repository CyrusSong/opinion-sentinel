from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utc_now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class RawDocument(TimestampMixin, Base):
    __tablename__ = "raw_document"
    __table_args__ = (
        UniqueConstraint("source", "external_id", name="uq_document_source_external"),
        UniqueConstraint("source", "content_hash", name="uq_document_source_hash"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    source: Mapped[str] = mapped_column(String(50), index=True)
    external_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    url: Mapped[str | None] = mapped_column(Text, nullable=True)
    author: Mapped[str | None] = mapped_column(String(200), nullable=True)
    content: Mapped[str] = mapped_column(Text)
    content_hash: Mapped[str] = mapped_column(String(64), index=True)
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    collected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    brand: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    product: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)


class DocumentAnalysis(TimestampMixin, Base):
    __tablename__ = "document_analysis"

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("raw_document.id", ondelete="CASCADE"), unique=True, index=True
    )
    clean_content: Mapped[str] = mapped_column(Text)
    sentiment: Mapped[str] = mapped_column(String(20), index=True)
    polarity: Mapped[float] = mapped_column(Float)
    confidence: Mapped[float] = mapped_column(Float)
    aspects: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    model_version: Mapped[str] = mapped_column(String(200))


class OpinionEvent(TimestampMixin, Base):
    __tablename__ = "opinion_event"

    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(300))
    brand: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    product: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(30), default="NEW", index=True)
    risk_level: Mapped[str] = mapped_column(String(20), default="UNRATED", index=True)
    summary: Mapped[str] = mapped_column(Text, default="")
    aggregation_key: Mapped[str | None] = mapped_column(
        String(300), nullable=True, unique=True, index=True
    )
    rule_id: Mapped[int | None] = mapped_column(
        ForeignKey("aggregation_rule.id", ondelete="SET NULL"), nullable=True
    )
    window_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    window_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    aspect: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    document_signature: Mapped[str | None] = mapped_column(String(64), nullable=True)
    analysis_status: Mapped[str] = mapped_column(String(30), default="PENDING", index=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )


class EventDocument(Base):
    __tablename__ = "event_document"
    __table_args__ = (UniqueConstraint("event_id", "document_id", name="uq_event_document"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    event_id: Mapped[int] = mapped_column(
        ForeignKey("opinion_event.id", ondelete="CASCADE"), index=True
    )
    document_id: Mapped[int] = mapped_column(
        ForeignKey("raw_document.id", ondelete="CASCADE"), index=True
    )
    relation_reason: Mapped[str] = mapped_column(String(300), default="manual_seed")


class RiskAssessment(TimestampMixin, Base):
    __tablename__ = "risk_assessment"

    id: Mapped[int] = mapped_column(primary_key=True)
    event_id: Mapped[int] = mapped_column(
        ForeignKey("opinion_event.id", ondelete="CASCADE"), index=True
    )
    risk_score: Mapped[float] = mapped_column(Float)
    risk_level: Mapped[str] = mapped_column(String(20))
    rule_version: Mapped[str] = mapped_column(String(50))
    reasons: Mapped[list[str]] = mapped_column(JSON, default=list)
    factors: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    requires_human_review: Mapped[bool] = mapped_column(Boolean, default=True)


class AgentRun(TimestampMixin, Base):
    __tablename__ = "agent_run"

    id: Mapped[int] = mapped_column(primary_key=True)
    event_id: Mapped[int] = mapped_column(
        ForeignKey("opinion_event.id", ondelete="CASCADE"), index=True
    )
    trace_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    graph_version: Mapped[str] = mapped_column(String(50))
    status: Mapped[str] = mapped_column(String(30))
    output: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)


class ReviewTask(TimestampMixin, Base):
    __tablename__ = "review_task"

    id: Mapped[int] = mapped_column(primary_key=True)
    event_id: Mapped[int] = mapped_column(
        ForeignKey("opinion_event.id", ondelete="CASCADE"), index=True
    )
    reviewer: Mapped[str] = mapped_column(String(100))
    decision: Mapped[str] = mapped_column(String(20))
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)


class OutboxEvent(TimestampMixin, Base):
    __tablename__ = "outbox_event"

    id: Mapped[int] = mapped_column(primary_key=True)
    topic: Mapped[str] = mapped_column(String(150), index=True)
    event_key: Mapped[str] = mapped_column(String(200))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    published: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    attempts: Mapped[int] = mapped_column(default=0)
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)


class CollectionSource(TimestampMixin, Base):
    __tablename__ = "collection_source"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(150), unique=True)
    source_type: Mapped[str] = mapped_column(String(20))
    uri: Mapped[str] = mapped_column(Text)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    interval_seconds: Mapped[int] = mapped_column(default=3600)
    config: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    next_run_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    last_run_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )


class CollectionRun(TimestampMixin, Base):
    __tablename__ = "collection_run"

    id: Mapped[int] = mapped_column(primary_key=True)
    source_id: Mapped[int] = mapped_column(
        ForeignKey("collection_source.id", ondelete="CASCADE"), index=True
    )
    trace_id: Mapped[str] = mapped_column(String(64), unique=True)
    status: Mapped[str] = mapped_column(String(30), index=True)
    fetched_count: Mapped[int] = mapped_column(default=0)
    inserted_count: Mapped[int] = mapped_column(default=0)
    duplicate_count: Mapped[int] = mapped_column(default=0)
    error_count: Mapped[int] = mapped_column(default=0)
    errors: Mapped[list[str]] = mapped_column(JSON, default=list)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AggregationRule(TimestampMixin, Base):
    __tablename__ = "aggregation_rule"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(150), unique=True)
    brand: Mapped[str] = mapped_column(String(100), index=True)
    product: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    aspect: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    window_minutes: Mapped[int] = mapped_column(default=60)
    min_documents: Mapped[int] = mapped_column(default=3)
    min_distinct_sources: Mapped[int] = mapped_column(default=1)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    auto_analyze: Mapped[bool] = mapped_column(Boolean, default=True)
    interval_seconds: Mapped[int] = mapped_column(default=60)
    next_run_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    last_run_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )


class AggregationRun(TimestampMixin, Base):
    __tablename__ = "aggregation_run"

    id: Mapped[int] = mapped_column(primary_key=True)
    rule_id: Mapped[int] = mapped_column(
        ForeignKey("aggregation_rule.id", ondelete="CASCADE"), index=True
    )
    trace_id: Mapped[str] = mapped_column(String(64), unique=True)
    status: Mapped[str] = mapped_column(String(30), index=True)
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    window_end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    candidate_count: Mapped[int] = mapped_column(default=0)
    created_event_count: Mapped[int] = mapped_column(default=0)
    updated_event_count: Mapped[int] = mapped_column(default=0)
    analyzed_event_count: Mapped[int] = mapped_column(default=0)
    errors: Mapped[list[str]] = mapped_column(JSON, default=list)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AnnotationTask(TimestampMixin, Base):
    __tablename__ = "annotation_task"

    id: Mapped[int] = mapped_column(primary_key=True)
    sample_id: Mapped[str] = mapped_column(String(100), unique=True, index=True)
    event_id: Mapped[str] = mapped_column(String(200), index=True)
    text: Mapped[str] = mapped_column(Text)
    sentiment: Mapped[str | None] = mapped_column(String(20), nullable=True)
    aspects: Mapped[list[str]] = mapped_column(JSON, default=list)
    difficulty: Mapped[str] = mapped_column(String(50), default="normal")
    source: Mapped[str] = mapped_column(String(100), default="manual")
    source_document_id: Mapped[int | None] = mapped_column(
        ForeignKey("raw_document.id", ondelete="SET NULL"), nullable=True, unique=True
    )
    url: Mapped[str | None] = mapped_column(Text, nullable=True)
    brand: Mapped[str | None] = mapped_column(String(100), nullable=True)
    product: Mapped[str | None] = mapped_column(String(100), nullable=True)
    synthetic: Mapped[bool] = mapped_column(Boolean, default=False)
    authorization_reference: Mapped[str | None] = mapped_column(String(500), nullable=True)
    authorization_confirmed: Mapped[bool] = mapped_column(Boolean, default=False)
    annotations: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    status: Mapped[str] = mapped_column(String(20), default="DRAFT", index=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )


class AnnotationSubmission(TimestampMixin, Base):
    __tablename__ = "annotation_submission"

    id: Mapped[int] = mapped_column(primary_key=True)
    submission_id: Mapped[str] = mapped_column(String(64), unique=True)
    sample_id: Mapped[str] = mapped_column(
        ForeignKey("annotation_task.sample_id", ondelete="CASCADE"), index=True
    )
    annotator: Mapped[str] = mapped_column(String(100))
    sentiment: Mapped[str] = mapped_column(String(20))
    aspect_sentiments: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    needs_review: Mapped[bool] = mapped_column(Boolean, default=False)


class AnnotationArbitration(TimestampMixin, Base):
    __tablename__ = "annotation_arbitration"

    id: Mapped[int] = mapped_column(primary_key=True)
    arbitration_id: Mapped[str] = mapped_column(String(64), unique=True)
    sample_id: Mapped[str] = mapped_column(
        ForeignKey("annotation_task.sample_id", ondelete="CASCADE"), index=True
    )
    arbitrator: Mapped[str] = mapped_column(String(100))
    decision: Mapped[str] = mapped_column(String(20))
    sentiment: Mapped[str | None] = mapped_column(String(20), nullable=True)
    aspect_sentiments: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    note: Mapped[str] = mapped_column(Text, default="")


class AnnotationDatasetVersion(TimestampMixin, Base):
    __tablename__ = "annotation_dataset_version"

    id: Mapped[int] = mapped_column(primary_key=True)
    version: Mapped[str] = mapped_column(String(20), unique=True, index=True)
    parent_version: Mapped[str | None] = mapped_column(String(20), nullable=True)
    seed: Mapped[int] = mapped_column(default=42)
    tasks_sha256: Mapped[str] = mapped_column(String(64))
    arbitrations_sha256: Mapped[str] = mapped_column(String(64))
    manifest: Mapped[dict[str, Any]] = mapped_column(JSON)


class AnnotationUser(TimestampMixin, Base):
    __tablename__ = "annotation_user"

    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(100), unique=True, index=True)
    display_name: Mapped[str] = mapped_column(String(100))
    password_hash: Mapped[str] = mapped_column(String(256))
    role: Mapped[str] = mapped_column(String(20), index=True)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
