import hashlib
from dataclasses import asdict
from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.graph import GRAPH_VERSION, run_opinion_analysis
from app.agents.tracing import AgentNodeError
from app.cache import CacheLocks
from app.domain import DocumentInput, EventStatus, IngestResult, RiskLevel
from app.events import (
    TOPIC_ALERT,
    TOPIC_ANALYZED,
    TOPIC_RAW,
    EventBus,
)
from app.models import (
    AgentRun,
    DocumentAnalysis,
    EventDocument,
    OpinionEvent,
    OutboxEvent,
    RawDocument,
    ReviewTask,
    RiskAssessment,
)
from app.reporting import NarrativeProvider
from app.risk import RuleBasedRiskEngine
from app.sentiment import SentimentAnalyzer


class EventAnalysisInProgress(RuntimeError):
    pass


class OpinionService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        analyzer: SentimentAnalyzer,
        event_bus: EventBus,
        locks: CacheLocks,
        risk_engine: RuleBasedRiskEngine | None = None,
        narrative_provider: NarrativeProvider | None = None,
        lock_ttl_seconds: int = 60,
    ) -> None:
        self._sessions = session_factory
        self._analyzer = analyzer
        self._event_bus = event_bus
        self._locks = locks
        self._risk_engine = risk_engine or RuleBasedRiskEngine()
        self._narrative_provider = narrative_provider
        self._lock_ttl = lock_ttl_seconds

    @staticmethod
    def _content_hash(content: str) -> str:
        normalized = " ".join(content.split())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    @staticmethod
    def _enqueue(
        session: AsyncSession,
        topic: str,
        key: str,
        payload: dict,
    ) -> None:
        session.add(OutboxEvent(topic=topic, event_key=key, payload=payload))

    async def ingest_document(self, data: DocumentInput) -> RawDocument:
        result = await self.ingest_document_result(data)
        return result.document

    async def ingest_document_result(self, data: DocumentInput) -> IngestResult:
        content_hash = self._content_hash(data.content)
        async with self._sessions() as session:
            conditions = []
            if data.url:
                conditions.append(RawDocument.url == data.url)
            if data.external_id:
                conditions.append(
                    and_(
                        RawDocument.source == data.source,
                        or_(
                            RawDocument.external_id == data.external_id,
                            RawDocument.content_hash == content_hash,
                        ),
                    )
                )
            else:
                conditions.append(
                    and_(
                        RawDocument.source == data.source,
                        RawDocument.content_hash == content_hash,
                    )
                )
            existing = await session.scalar(select(RawDocument).where(or_(*conditions)))
            if existing:
                return IngestResult(document=existing, created=False)

            document = RawDocument(
                source=data.source,
                external_id=data.external_id,
                url=data.url,
                author=data.author,
                content=data.content,
                content_hash=content_hash,
                published_at=data.published_at,
                collected_at=data.collected_at,
                brand=data.brand,
                product=data.product,
            )
            session.add(document)
            await session.flush()
            self._enqueue(
                session,
                TOPIC_RAW,
                str(document.id),
                {"document_id": document.id, "content_hash": content_hash},
            )
            await session.commit()
            return IngestResult(document=document, created=True)

    async def process_document(self, document_id: int) -> DocumentAnalysis:
        async with self._sessions() as session:
            existing = await session.scalar(
                select(DocumentAnalysis).where(DocumentAnalysis.document_id == document_id)
            )
            if existing:
                return existing
            document = await session.get(RawDocument, document_id)
            if document is None:
                raise ValueError(f"Document {document_id} does not exist")

            clean_content = " ".join(document.content.split())
            result = await self._analyzer.analyze(clean_content)
            analysis = DocumentAnalysis(
                document_id=document.id,
                clean_content=clean_content,
                sentiment=result.sentiment,
                polarity=result.polarity,
                confidence=result.confidence,
                aspects=[asdict(aspect) for aspect in result.aspects],
                model_version=result.model_version,
            )
            session.add(analysis)
            self._enqueue(
                session,
                TOPIC_ANALYZED,
                str(document.id),
                {
                    "document_id": document.id,
                    "sentiment": result.sentiment,
                    "model_version": result.model_version,
                },
            )
            await session.commit()
            return analysis

    async def create_event(
        self,
        title: str,
        document_ids: list[int],
        brand: str | None = None,
        product: str | None = None,
    ) -> OpinionEvent:
        async with self._sessions() as session:
            documents = list(
                await session.scalars(select(RawDocument).where(RawDocument.id.in_(document_ids)))
            )
            if len(documents) != len(set(document_ids)):
                raise ValueError("One or more documents do not exist")
            analyses = list(
                await session.scalars(
                    select(DocumentAnalysis).where(DocumentAnalysis.document_id.in_(document_ids))
                )
            )
            if len(analyses) != len(set(document_ids)):
                raise ValueError("Analyze every document before creating an event")

            event = OpinionEvent(title=title, brand=brand, product=product)
            session.add(event)
            await session.flush()
            for document_id in set(document_ids):
                session.add(EventDocument(event_id=event.id, document_id=document_id))
            await session.commit()
            return event

    async def analyze_event(self, event_id: int) -> dict:
        token = uuid4().hex
        acquired = await self._locks.acquire_lock(
            f"lock:event:{event_id}", token, self._lock_ttl
        )
        if not acquired:
            raise EventAnalysisInProgress(f"Event {event_id} is already being analyzed")
        try:
            async with self._sessions() as session:
                event = await session.get(OpinionEvent, event_id)
                if event is None:
                    raise ValueError(f"Event {event_id} does not exist")
                rows = (
                    await session.execute(
                        select(RawDocument, DocumentAnalysis)
                        .join(DocumentAnalysis, DocumentAnalysis.document_id == RawDocument.id)
                        .join(EventDocument, EventDocument.document_id == RawDocument.id)
                        .where(EventDocument.event_id == event_id)
                    )
                ).all()
                if not rows:
                    raise ValueError("The event has no analyzed documents")
                documents = [
                    {
                        "id": document.id,
                        "source": document.source,
                        "url": document.url,
                        "content": analysis.clean_content,
                        "content_hash": document.content_hash,
                        "brand": document.brand,
                        "product": document.product,
                        "published_at": (
                            document.published_at.isoformat() if document.published_at else None
                        ),
                        "sentiment": analysis.sentiment,
                        "polarity": analysis.polarity,
                        "confidence": analysis.confidence,
                        "aspects": analysis.aspects,
                    }
                    for document, analysis in rows
                ]
                try:
                    output = await run_opinion_analysis(
                        event_id=event_id,
                        documents=documents,
                        risk_engine=self._risk_engine,
                        narrative_provider=self._narrative_provider,
                    )
                except Exception as exc:
                    event.analysis_status = "FAILED"
                    failure_output = (
                        {
                            "node_traces": exc.node_traces,
                            "failed_node": exc.node,
                        }
                        if isinstance(exc, AgentNodeError)
                        else {}
                    )
                    session.add(
                        AgentRun(
                            event_id=event_id,
                            trace_id=(
                                exc.trace_id
                                if isinstance(exc, AgentNodeError)
                                else uuid4().hex
                            ),
                            graph_version=GRAPH_VERSION,
                            status="FAILED",
                            output=failure_output,
                            error=str(exc),
                        )
                    )
                    await session.commit()
                    raise

                risk = output["risk_result"]
                session.add(
                    RiskAssessment(
                        event_id=event_id,
                        risk_score=risk["risk_score"],
                        risk_level=risk["risk_level"],
                        rule_version=risk["rule_version"],
                        reasons=risk["reasons"],
                        factors=risk["factors"],
                        requires_human_review=risk["requires_human_review"],
                    )
                )
                session.add(
                    AgentRun(
                        event_id=event_id,
                        trace_id=output["trace_id"],
                        graph_version=GRAPH_VERSION,
                        status="PENDING_REVIEW",
                        output=output,
                    )
                )
                session.add(
                    ReviewTask(
                        event_id=event_id,
                        reviewer="system-pending",
                        decision="PENDING",
                    )
                )
                event.status = EventStatus.PENDING_REVIEW
                event.analysis_status = "COMPLETED"
                event.risk_level = risk["risk_level"]
                event.summary = output["report"]["summary"]
                event.updated_at = datetime.now(UTC)
                await session.commit()
                return output
        finally:
            await self._locks.release_lock(f"lock:event:{event_id}", token)

    async def review_event(
        self,
        event_id: int,
        reviewer: str,
        decision: str,
        comment: str | None = None,
    ) -> OpinionEvent:
        if decision not in {EventStatus.APPROVED, EventStatus.REJECTED}:
            raise ValueError("Decision must be APPROVED or REJECTED")
        async with self._sessions() as session:
            event = await session.get(OpinionEvent, event_id)
            if event is None:
                raise ValueError(f"Event {event_id} does not exist")
            if event.status in {EventStatus.APPROVED, EventStatus.REJECTED}:
                if event.status == decision:
                    return event
                raise ValueError("A reviewed event cannot be reviewed again")

            session.add(
                ReviewTask(
                    event_id=event_id,
                    reviewer=reviewer,
                    decision=decision,
                    comment=comment,
                )
            )
            event.status = decision
            event.updated_at = datetime.now(UTC)
            if decision == EventStatus.APPROVED and event.risk_level != RiskLevel.LOW:
                self._enqueue(
                    session,
                    TOPIC_ALERT,
                    str(event.id),
                    {
                        "event_id": event.id,
                        "risk_level": event.risk_level,
                        "title": event.title,
                    },
                )
            await session.commit()
            return event

    async def list_documents(
        self, limit: int = 100
    ) -> list[tuple[RawDocument, DocumentAnalysis | None]]:
        async with self._sessions() as session:
            result = await session.execute(
                select(RawDocument, DocumentAnalysis)
                .outerjoin(
                    DocumentAnalysis,
                    DocumentAnalysis.document_id == RawDocument.id,
                )
                .order_by(RawDocument.id.desc())
                .limit(limit)
            )
            return list(result)

    async def get_document_analysis(self, document_id: int) -> DocumentAnalysis | None:
        async with self._sessions() as session:
            return await session.scalar(
                select(DocumentAnalysis).where(
                    DocumentAnalysis.document_id == document_id
                )
            )

    async def list_events(self) -> list[OpinionEvent]:
        async with self._sessions() as session:
            result = await session.scalars(
                select(OpinionEvent).order_by(OpinionEvent.updated_at.desc())
            )
            return list(result)

    async def event_detail(self, event_id: int) -> dict:
        async with self._sessions() as session:
            event = await session.get(OpinionEvent, event_id)
            if event is None:
                raise ValueError(f"Event {event_id} does not exist")
            documents = list(
                await session.scalars(
                    select(RawDocument)
                    .join(EventDocument, EventDocument.document_id == RawDocument.id)
                    .where(EventDocument.event_id == event_id)
                )
            )
            risks = list(
                await session.scalars(
                    select(RiskAssessment)
                    .where(RiskAssessment.event_id == event_id)
                    .order_by(RiskAssessment.id.desc())
                )
            )
            runs = list(
                await session.scalars(
                    select(AgentRun)
                    .where(AgentRun.event_id == event_id)
                    .order_by(AgentRun.id.desc())
                )
            )
            reviews = list(
                await session.scalars(
                    select(ReviewTask)
                    .where(ReviewTask.event_id == event_id)
                    .order_by(ReviewTask.id.desc())
                )
            )
            return {
                "event": {
                    "id": event.id,
                    "title": event.title,
                    "brand": event.brand,
                    "product": event.product,
                    "status": event.status,
                    "risk_level": event.risk_level,
                    "summary": event.summary,
                },
                "documents": [
                    {
                        "id": document.id,
                        "source": document.source,
                        "url": document.url,
                        "content": document.content,
                    }
                    for document in documents
                ],
                "risk_assessments": [
                    {
                        "score": risk.risk_score,
                        "level": risk.risk_level,
                        "rule_version": risk.rule_version,
                        "reasons": risk.reasons,
                        "factors": risk.factors,
                    }
                    for risk in risks
                ],
                "agent_runs": [
                    {
                        "trace_id": run.trace_id,
                        "status": run.status,
                        "graph_version": run.graph_version,
                        "output": run.output,
                        "error": run.error,
                    }
                    for run in runs
                ],
                "reviews": [
                    {
                        "reviewer": review.reviewer,
                        "decision": review.decision,
                        "comment": review.comment,
                    }
                    for review in reviews
                ],
            }
