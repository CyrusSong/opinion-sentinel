import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.collectors.base import CollectionBatch, Connector, ensure_utc
from app.collectors.csv_source import CsvConnector
from app.collectors.rss import RssConnector
from app.models import CollectionRun, CollectionSource
from app.services import OpinionService


class CollectionService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        opinion_service: OpinionService,
    ) -> None:
        self._sessions = session_factory
        self._opinion_service = opinion_service
        self._connectors: dict[str, Connector] = {
            "rss": RssConnector(),
            "csv": CsvConnector(),
        }
        self._source_locks: dict[int, asyncio.Lock] = {}

    async def create_source(
        self,
        name: str,
        source_type: str,
        uri: str,
        enabled: bool = True,
        interval_seconds: int = 3600,
        config: dict[str, Any] | None = None,
    ) -> CollectionSource:
        if source_type not in self._connectors:
            raise ValueError(f"Unsupported source type: {source_type}")
        if interval_seconds < 30:
            raise ValueError("interval_seconds must be at least 30")
        async with self._sessions() as session:
            existing = await session.scalar(
                select(CollectionSource).where(CollectionSource.name == name)
            )
            if existing:
                raise ValueError(f"Collection source {name!r} already exists")
            source = CollectionSource(
                name=name,
                source_type=source_type,
                uri=uri,
                enabled=enabled,
                interval_seconds=interval_seconds,
                config=config or {},
                next_run_at=datetime.now(UTC),
            )
            session.add(source)
            await session.commit()
            return source

    async def list_sources(self) -> list[CollectionSource]:
        async with self._sessions() as session:
            result = await session.scalars(
                select(CollectionSource).order_by(CollectionSource.id.desc())
            )
            return list(result)

    async def list_runs(self, source_id: int) -> list[CollectionRun]:
        async with self._sessions() as session:
            result = await session.scalars(
                select(CollectionRun)
                .where(CollectionRun.source_id == source_id)
                .order_by(CollectionRun.id.desc())
                .limit(50)
            )
            return list(result)

    async def run_source(self, source_id: int) -> CollectionRun:
        lock = self._source_locks.setdefault(source_id, asyncio.Lock())
        if lock.locked():
            raise RuntimeError(f"Collection source {source_id} is already running")
        async with lock:
            return await self._run_source_locked(source_id)

    async def _run_source_locked(self, source_id: int) -> CollectionRun:
        async with self._sessions() as session:
            source = await session.get(CollectionSource, source_id)
            if source is None:
                raise ValueError(f"Collection source {source_id} does not exist")
            if not source.enabled:
                raise ValueError(f"Collection source {source_id} is disabled")
            run = CollectionRun(source_id=source.id, trace_id=uuid4().hex, status="RUNNING")
            session.add(run)
            await session.commit()
            source_type = source.source_type
            uri = source.uri
            config = dict(source.config or {})
            interval_seconds = source.interval_seconds

        fetched = inserted = duplicates = 0
        errors: list[str] = []
        previous_seen_ids = set(config.get("seen_ids", []))
        seen_ids = set(previous_seen_ids)
        try:
            batch: CollectionBatch = await self._connectors[source_type].collect(uri, config)
            fetched = len(batch.documents)
            errors.extend(batch.errors)
            seen_ids.update(batch.cursor.get("seen_ids", []))
            for document in batch.documents:
                fingerprint = document.external_id or f"text:{hash(document.content)}"
                if fingerprint in previous_seen_ids:
                    duplicates += 1
                    continue
                result = await self._opinion_service.ingest_document_result(document)
                if result.created:
                    inserted += 1
                    if config.get("analyze", False):
                        await self._opinion_service.process_document(result.document.id)
                else:
                    duplicates += 1
                seen_ids.add(fingerprint)
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")

        async with self._sessions() as session:
            source = await session.get(CollectionSource, source_id)
            run = await session.get(CollectionRun, run.id)
            now = datetime.now(UTC)
            assert source is not None and run is not None
            run.fetched_count = fetched
            run.inserted_count = inserted
            run.duplicate_count = duplicates
            run.error_count = len(errors)
            run.errors = errors
            run.finished_at = now
            run.status = (
                "FAILED"
                if fetched == 0 and inserted == 0 and errors
                else "PARTIAL"
                if errors
                else "SUCCESS"
            )
            config["seen_ids"] = list(seen_ids)[-500:]
            source.config = config
            source.last_run_at = now
            source.next_run_at = now + timedelta(seconds=interval_seconds)
            source.updated_at = now
            await session.commit()
            return run

    async def run_due_sources(self) -> list[CollectionRun]:
        async with self._sessions() as session:
            sources = list(
                await session.scalars(
                    select(CollectionSource).where(CollectionSource.enabled.is_(True))
                )
            )
        now = datetime.now(UTC)
        runs: list[CollectionRun] = []
        for source in sources:
            next_run = ensure_utc(source.next_run_at)
            if next_run and next_run <= now:
                runs.append(await self.run_source(source.id))
        return runs


class CollectionScheduler:
    def __init__(self, service: CollectionService, poll_seconds: int = 60) -> None:
        self._service = service
        self._poll_seconds = max(5, poll_seconds)

    async def run_forever(self) -> None:
        while True:
            try:
                runs = await self._service.run_due_sources()
                if runs:
                    print(
                        f"Collection cycle completed: {len(runs)} source(s)",
                        flush=True,
                    )
            except Exception as exc:
                print(f"Collection cycle failed: {type(exc).__name__}: {exc}", flush=True)
            await asyncio.sleep(self._poll_seconds)
