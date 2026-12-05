import asyncio
import hashlib
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.collectors.base import ensure_utc
from app.domain import EventStatus, RiskLevel
from app.models import (
    AggregationRule,
    AggregationRun,
    DocumentAnalysis,
    EventDocument,
    OpinionEvent,
    RawDocument,
)
from app.services import OpinionService


class AggregationService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        opinion_service: OpinionService,
    ) -> None:
        self._sessions = session_factory
        self._opinion_service = opinion_service
        self._rule_locks: dict[int, asyncio.Lock] = {}

    async def create_rule(
        self,
        name: str,
        brand: str,
        product: str | None = None,
        aspect: str | None = None,
        window_minutes: int = 60,
        min_documents: int = 3,
        min_distinct_sources: int = 1,
        enabled: bool = True,
        auto_analyze: bool = True,
        interval_seconds: int = 60,
    ) -> AggregationRule:
        if min_documents < 1 or min_distinct_sources < 1 or window_minutes < 1:
            raise ValueError("Window and document thresholds must be positive")
        if interval_seconds < 30:
            raise ValueError("interval_seconds must be at least 30")
        async with self._sessions() as session:
            existing = await session.scalar(
                select(AggregationRule).where(AggregationRule.name == name)
            )
            if existing:
                raise ValueError(f"Aggregation rule {name!r} already exists")
            rule = AggregationRule(
                name=name,
                brand=brand,
                product=product,
                aspect=aspect,
                window_minutes=window_minutes,
                min_documents=min_documents,
                min_distinct_sources=min_distinct_sources,
                enabled=enabled,
                auto_analyze=auto_analyze,
                interval_seconds=interval_seconds,
                next_run_at=datetime.now(UTC),
            )
            session.add(rule)
            await session.commit()
            return rule

    async def list_rules(self) -> list[AggregationRule]:
        async with self._sessions() as session:
            result = await session.scalars(
                select(AggregationRule).order_by(AggregationRule.id.desc())
            )
            return list(result)

    async def list_runs(self, rule_id: int) -> list[AggregationRun]:
        async with self._sessions() as session:
            result = await session.scalars(
                select(AggregationRun)
                .where(AggregationRun.rule_id == rule_id)
                .order_by(AggregationRun.id.desc())
                .limit(50)
            )
            return list(result)

    @staticmethod
    def window_bounds(now: datetime, window_minutes: int) -> tuple[datetime, datetime]:
        timestamp = int(now.timestamp())
        window_seconds = window_minutes * 60
        end = datetime.fromtimestamp(timestamp // window_seconds * window_seconds, tz=UTC)
        return end - timedelta(minutes=window_minutes), end

    async def run_rule(self, rule_id: int, window_end: datetime | None = None) -> AggregationRun:
        lock = self._rule_locks.setdefault(rule_id, asyncio.Lock())
        if lock.locked():
            raise RuntimeError(f"Aggregation rule {rule_id} is already running")
        async with lock:
            return await self._run_rule_locked(rule_id, window_end)

    async def _run_rule_locked(
        self,
        rule_id: int,
        window_end: datetime | None,
    ) -> AggregationRun:
        async with self._sessions() as session:
            rule = await session.get(AggregationRule, rule_id)
            if rule is None:
                raise ValueError(f"Aggregation rule {rule_id} does not exist")
            if not rule.enabled:
                raise ValueError(f"Aggregation rule {rule_id} is disabled")
            start, end = self.window_bounds(
                ensure_utc(window_end) or datetime.now(UTC),
                rule.window_minutes,
            )
            run = AggregationRun(
                rule_id=rule.id,
                trace_id=uuid4().hex,
                status="RUNNING",
                window_start=start,
                window_end=end,
            )
            session.add(run)
            await session.commit()

        created = updated = analyzed = 0
        candidates = 0
        errors: list[str] = []
        try:
            async with self._sessions() as session:
                rule = await session.get(AggregationRule, rule_id)
                assert rule is not None
                rows = (
                    await session.execute(
                        select(RawDocument, DocumentAnalysis)
                        .join(
                            DocumentAnalysis,
                            DocumentAnalysis.document_id == RawDocument.id,
                        )
                        .where(RawDocument.brand == rule.brand)
                    )
                ).all()
                documents = [
                    (document, analysis)
                    for document, analysis in rows
                    if self._matches(rule, document, analysis, start, end)
                ]
                sources = {document.source for document, _ in documents}
                if (
                    len(documents) >= rule.min_documents
                    and len(sources) >= rule.min_distinct_sources
                ):
                    candidates = 1
                    event, changed = await self._upsert_event(
                        session,
                        rule,
                        documents,
                        start,
                        end,
                    )
                    await session.commit()
                    created += int(changed == "created")
                    updated += int(changed == "updated")

                    if changed != "unchanged" and rule.auto_analyze:
                        await self._opinion_service.analyze_event(event.id)
                        analyzed += 1
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")

        async with self._sessions() as session:
            rule = await session.get(AggregationRule, rule_id)
            run = await session.get(AggregationRun, run.id)
            assert rule is not None and run is not None
            now = datetime.now(UTC)
            run.candidate_count = candidates
            run.created_event_count = created
            run.updated_event_count = updated
            run.analyzed_event_count = analyzed
            run.errors = errors
            run.finished_at = now
            run.status = "FAILED" if errors else "SUCCESS"
            rule.last_run_at = now
            rule.last_error = errors[-1] if errors else None
            rule.next_run_at = now + timedelta(seconds=rule.interval_seconds)
            rule.updated_at = now
            await session.commit()
            return run

    @staticmethod
    def _matches(
        rule: AggregationRule,
        document: RawDocument,
        analysis: DocumentAnalysis,
        start: datetime,
        end: datetime,
    ) -> bool:
        if rule.product and document.product != rule.product:
            return False
        event_time = ensure_utc(document.published_at or document.collected_at)
        if not event_time or not (start <= event_time < end):
            return False
        if not rule.aspect or rule.aspect == "全部":
            return True
        return any(
            item.get("aspect") == rule.aspect
            for item in (analysis.aspects or [])
        )

    async def _upsert_event(
        self,
        session: AsyncSession,
        rule: AggregationRule,
        documents: list[tuple[RawDocument, DocumentAnalysis]],
        start: datetime,
        end: datetime,
    ) -> tuple[OpinionEvent, str]:
        document_ids = sorted(document.id for document, _ in documents)
        signature = hashlib.sha256(
            ",".join(map(str, document_ids)).encode("utf-8")
        ).hexdigest()
        aspect = rule.aspect or "全部"
        key = f"{rule.id}:{end.isoformat()}:{aspect}"
        event = await session.scalar(
            select(OpinionEvent).where(OpinionEvent.aggregation_key == key)
        )
        if event and event.document_signature == signature:
            return event, "unchanged"

        if event is None:
            event = OpinionEvent(
                title=f"{rule.brand}｜{aspect}｜{end:%Y-%m-%d %H:%M} 舆情事件",
                brand=rule.brand,
                product=rule.product,
                aggregation_key=key,
                rule_id=rule.id,
                window_start=start,
                window_end=end,
                aspect=aspect,
                document_signature=signature,
                analysis_status="PENDING",
            )
            session.add(event)
            await session.flush()
            changed = "created"
        else:
            event.document_signature = signature
            event.status = EventStatus.NEW
            event.risk_level = RiskLevel.UNRATED
            event.summary = ""
            event.analysis_status = "PENDING"
            event.updated_at = datetime.now(UTC)
            changed = "updated"

        existing_ids = set(
            await session.scalars(
                select(EventDocument.document_id).where(EventDocument.event_id == event.id)
            )
        )
        for document_id in document_ids:
            if document_id not in existing_ids:
                session.add(
                    EventDocument(
                        event_id=event.id,
                        document_id=document_id,
                        relation_reason=f"auto:{rule.name}:{aspect}",
                    )
                )
        return event, changed

    async def run_due_rules(self) -> list[AggregationRun]:
        async with self._sessions() as session:
            rules = list(
                await session.scalars(
                    select(AggregationRule).where(AggregationRule.enabled.is_(True))
                )
            )
        now = datetime.now(UTC)
        runs: list[AggregationRun] = []
        for rule in rules:
            next_run = ensure_utc(rule.next_run_at)
            if next_run and next_run <= now:
                runs.append(await self.run_rule(rule.id))
        return runs


class AggregationScheduler:
    def __init__(self, service: AggregationService, poll_seconds: int = 60) -> None:
        self._service = service
        self._poll_seconds = max(5, poll_seconds)

    async def run_forever(self) -> None:
        while True:
            try:
                runs = await self._service.run_due_rules()
                if runs:
                    print(f"Aggregation cycle completed: {len(runs)} rule(s)", flush=True)
            except Exception as exc:
                print(f"Aggregation cycle failed: {type(exc).__name__}: {exc}", flush=True)
            await asyncio.sleep(self._poll_seconds)
