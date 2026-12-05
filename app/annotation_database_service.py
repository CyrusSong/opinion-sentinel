import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.annotation_review import (
    SENTIMENT_LABELS,
    agreement_report,
    build_dataset,
    validate_arbitration,
)
from app.annotation_review_service import AnnotationReviewService
from app.models import (
    AnnotationArbitration,
    AnnotationDatasetVersion,
    AnnotationSubmission,
    AnnotationTask,
    AnnotationUser,
    RawDocument,
)


def _task_dict(task: AnnotationTask) -> dict[str, Any]:
    return {
        "sample_id": task.sample_id,
        "event_id": task.event_id,
        "text": task.text,
        "sentiment": task.sentiment,
        "aspects": task.aspects,
        "difficulty": task.difficulty,
        "source": task.source,
        "source_document_id": task.source_document_id,
        "url": task.url,
        "brand": task.brand,
        "product": task.product,
        "synthetic": task.synthetic,
        "authorization_reference": task.authorization_reference,
        "authorization_confirmed": task.authorization_confirmed,
        "status": task.status,
        "annotations": task.annotations,
    }


def _arbitration_dict(record: AnnotationArbitration) -> dict[str, Any]:
    return {
        "arbitration_id": record.arbitration_id,
        "sample_id": record.sample_id,
        "arbitrator": record.arbitrator,
        "decision": record.decision,
        "sentiment": record.sentiment,
        "aspect_sentiments": record.aspect_sentiments,
        "note": record.note,
        "created_at": record.created_at.isoformat(),
    }


def _snapshot_hash(records: list[dict[str, Any]]) -> str:
    content = "".join(
        json.dumps(record, ensure_ascii=False) + "\n" for record in records
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _validate_aspects(text: str, aspects: list[dict[str, Any]]) -> None:
    for record in aspects:
        if not record.get("aspect", "").strip():
            raise ValueError("Annotation aspect cannot be empty")
        if record.get("sentiment") not in SENTIMENT_LABELS:
            raise ValueError("Annotation aspect sentiment is invalid")
        evidence = record.get("evidence", "")
        if not evidence or evidence not in text:
            raise ValueError("Annotation evidence must be a continuous substring of the source text")


class DatabaseAnnotationReviewService:
    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        project_root: Path,
    ) -> None:
        self._sessions = sessions
        self._artifact_service = AnnotationReviewService(project_root)

    async def _ready_tasks(
        self,
        session: AsyncSession,
    ) -> list[dict[str, Any]]:
        rows = await session.scalars(
            select(AnnotationTask)
            .where(AnnotationTask.status == "READY")
            .order_by(AnnotationTask.id)
        )
        return [_task_dict(task) for task in rows]

    async def _arbitrations(
        self,
        session: AsyncSession,
    ) -> list[dict[str, Any]]:
        rows = await session.scalars(
            select(AnnotationArbitration).order_by(AnnotationArbitration.id)
        )
        return [_arbitration_dict(record) for record in rows]

    @staticmethod
    async def _validate_assignees(
        session: AsyncSession,
        annotator_a: str,
        annotator_b: str,
    ) -> None:
        users = list(
            await session.scalars(
                select(AnnotationUser).where(
                    AnnotationUser.username.in_([annotator_a, annotator_b]),
                    AnnotationUser.active.is_(True),
                    AnnotationUser.role == "ANNOTATOR",
                )
            )
        )
        if {user.username for user in users} != {annotator_a, annotator_b}:
            raise ValueError("Both assignees must be active annotator accounts")

    async def list_tasks(
        self,
        *,
        actor_name: str | None = None,
        actor_role: str = "ADMIN",
    ) -> list[dict[str, Any]]:
        async with self._sessions() as session:
            rows = await session.scalars(select(AnnotationTask).order_by(AnnotationTask.id))
            tasks = [_task_dict(task) for task in rows]
            if actor_role != "ANNOTATOR":
                return tasks
            return [
                task
                for task in tasks
                if any(
                    annotation["annotator"] == actor_name
                    for annotation in task["annotations"]
                )
            ]

    async def list_submissions(self) -> list[dict[str, Any]]:
        async with self._sessions() as session:
            rows = await session.scalars(
                select(AnnotationSubmission).order_by(AnnotationSubmission.id)
            )
            return [
                {
                    "submission_id": row.submission_id,
                    "sample_id": row.sample_id,
                    "annotator": row.annotator,
                    "sentiment": row.sentiment,
                    "aspect_sentiments": row.aspect_sentiments,
                    "needs_review": row.needs_review,
                    "created_at": row.created_at.isoformat(),
                }
                for row in rows
            ]

    async def import_documents(
        self,
        *,
        document_ids: list[int],
        authorization_reference: str,
        authorization_confirmed: bool,
        annotator_a: str = "A",
        annotator_b: str = "B",
        synthetic: bool = False,
        validate_users: bool = False,
    ) -> dict[str, Any]:
        if not authorization_confirmed:
            raise ValueError("Authorization must be explicitly confirmed before import")
        if not authorization_reference.strip():
            raise ValueError("An authorization reference is required")
        if annotator_a == annotator_b:
            raise ValueError("The two annotators must be different")
        unique_ids = list(dict.fromkeys(document_ids))
        if not unique_ids:
            raise ValueError("At least one document id is required")
        async with self._sessions() as session:
            if validate_users:
                await self._validate_assignees(session, annotator_a, annotator_b)
            documents = list(
                await session.scalars(
                    select(RawDocument).where(RawDocument.id.in_(unique_ids))
                )
            )
            documents_by_id = {document.id: document for document in documents}
            missing = sorted(set(unique_ids) - set(documents_by_id))
            if missing:
                raise ValueError(f"Documents not found: {missing}")
            existing_ids = set(
                await session.scalars(
                    select(AnnotationTask.source_document_id).where(
                        AnnotationTask.source_document_id.in_(unique_ids)
                    )
                )
            )
            imported = []
            for document_id in unique_ids:
                if document_id in existing_ids:
                    continue
                document = documents_by_id[document_id]
                task = AnnotationTask(
                    sample_id=f"doc-{document.id}",
                    event_id=f"document-{document.id}",
                    text=document.content,
                    sentiment=None,
                    aspects=[],
                    difficulty="normal",
                    source=document.source,
                    source_document_id=document.id,
                    url=document.url,
                    brand=document.brand,
                    product=document.product,
                    synthetic=synthetic,
                    authorization_reference=authorization_reference.strip(),
                    authorization_confirmed=True,
                    annotations=[
                        {
                            "annotator": annotator_a,
                            "sentiment": None,
                            "aspect_sentiments": [],
                            "needs_review": True,
                        },
                        {
                            "annotator": annotator_b,
                            "sentiment": None,
                            "aspect_sentiments": [],
                            "needs_review": True,
                        },
                    ],
                    status="DRAFT",
                )
                session.add(task)
                imported.append(task.sample_id)
            await session.commit()
            return {
                "imported_count": len(imported),
                "duplicate_count": len(unique_ids) - len(imported),
                "sample_ids": imported,
                "status": "DRAFT" if imported else "EXISTING",
            }

    async def assign_task(
        self,
        *,
        sample_id: str,
        annotator_a: str,
        annotator_b: str,
        validate_users: bool = False,
    ) -> dict[str, Any]:
        if annotator_a == annotator_b:
            raise ValueError("The two annotators must be different")
        async with self._sessions() as session:
            task = await session.scalar(
                select(AnnotationTask).where(AnnotationTask.sample_id == sample_id)
            )
            if task is None:
                raise ValueError(f"Unknown annotation sample: {sample_id}")
            existing_submission = await session.scalar(
                select(AnnotationSubmission.id)
                .where(AnnotationSubmission.sample_id == sample_id)
                .limit(1)
            )
            if existing_submission is not None:
                raise ValueError("A task with submissions cannot be reassigned")
            if validate_users:
                await self._validate_assignees(session, annotator_a, annotator_b)
            annotations = [dict(annotation) for annotation in task.annotations]
            for annotation, username in zip(
                annotations,
                [annotator_a, annotator_b],
                strict=True,
            ):
                annotation["annotator"] = username
            task.annotations = annotations
            await session.commit()
            return _task_dict(task)

    async def submit_annotation(
        self,
        *,
        sample_id: str,
        annotator: str,
        sentiment: str,
        aspect_sentiments: list[dict[str, Any]],
        needs_review: bool,
        actor_name: str | None = None,
    ) -> dict[str, Any]:
        if actor_name is not None and actor_name != annotator:
            raise PermissionError("You can only submit your own assigned annotation")
        if sentiment not in SENTIMENT_LABELS:
            raise ValueError("A valid sentiment is required")
        async with self._sessions() as session:
            task = await session.scalar(
                select(AnnotationTask).where(AnnotationTask.sample_id == sample_id)
            )
            if task is None:
                raise ValueError(f"Unknown annotation sample: {sample_id}")
            _validate_aspects(task.text, aspect_sentiments)
            annotations = [dict(annotation) for annotation in task.annotations]
            positions = {
                annotation["annotator"]: index for index, annotation in enumerate(annotations)
            }
            if annotator not in positions:
                raise ValueError("Annotator is not assigned to this task")
            annotations[positions[annotator]] = {
                "annotator": annotator,
                "sentiment": sentiment,
                "aspect_sentiments": aspect_sentiments,
                "needs_review": needs_review,
            }
            submission = AnnotationSubmission(
                submission_id=f"SUB-{uuid4().hex}",
                sample_id=sample_id,
                annotator=annotator,
                sentiment=sentiment,
                aspect_sentiments=aspect_sentiments,
                needs_review=needs_review,
            )
            session.add(submission)
            task.annotations = annotations
            ready = all(
                annotation.get("sentiment") in SENTIMENT_LABELS
                for annotation in annotations
            )
            task.status = "READY" if ready else "DRAFT"
            task.sentiment = (
                annotations[0]["sentiment"]
                if ready and annotations[0]["sentiment"] == annotations[1]["sentiment"]
                else None
            )
            task.aspects = sorted(
                {
                    record["aspect"]
                    for annotation in annotations
                    for record in annotation.get("aspect_sentiments", [])
                }
            )
            await session.commit()
            return {
                "submission_id": submission.submission_id,
                "sample_id": sample_id,
                "annotator": annotator,
                "status": task.status,
                "created_at": submission.created_at.isoformat(),
            }

    async def migrate_legacy(
        self,
        *,
        tasks: list[dict[str, Any]],
        arbitrations: list[dict[str, Any]],
        versions: list[dict[str, Any]],
    ) -> dict[str, int]:
        async with self._sessions() as session:
            existing_tasks = set(
                await session.scalars(select(AnnotationTask.sample_id))
            )
            tasks_by_id = {task["sample_id"]: task for task in tasks}
            inserted_tasks = 0
            for task in tasks:
                if task["sample_id"] in existing_tasks:
                    continue
                session.add(
                    AnnotationTask(
                        sample_id=task["sample_id"],
                        event_id=task["event_id"],
                        text=task["text"],
                        sentiment=task.get("sentiment"),
                        aspects=task.get("aspects", []),
                        difficulty=task.get("difficulty", "normal"),
                        source=task.get("source", "synthetic"),
                        source_document_id=None,
                        url=task.get("url"),
                        brand=task.get("brand"),
                        product=task.get("product"),
                        synthetic=task.get("source") == "synthetic",
                        authorization_reference="legacy-synthetic-sample",
                        authorization_confirmed=False,
                        annotations=task["annotations"],
                        status="READY",
                    )
                )
                inserted_tasks += 1
            existing_arbitrations = set(
                await session.scalars(select(AnnotationArbitration.arbitration_id))
            )
            inserted_arbitrations = 0
            for record in arbitrations:
                if record["arbitration_id"] in existing_arbitrations:
                    continue
                validate_arbitration(tasks_by_id[record["sample_id"]], record)
                session.add(
                    AnnotationArbitration(
                        arbitration_id=record["arbitration_id"],
                        sample_id=record["sample_id"],
                        arbitrator=record["arbitrator"],
                        decision=record["decision"],
                        sentiment=record.get("sentiment"),
                        aspect_sentiments=record.get("aspect_sentiments", []),
                        note=record.get("note", ""),
                        created_at=datetime.fromisoformat(record["created_at"]),
                    )
                )
                inserted_arbitrations += 1
            existing_versions = set(
                await session.scalars(select(AnnotationDatasetVersion.version))
            )
            inserted_versions = 0
            for manifest in versions:
                if manifest["version"] in existing_versions:
                    continue
                session.add(
                    AnnotationDatasetVersion(
                        version=manifest["version"],
                        parent_version=manifest.get("parent_version"),
                        seed=manifest["seed"],
                        tasks_sha256=manifest["sources"]["tasks_sha256"],
                        arbitrations_sha256=manifest["sources"]["arbitrations_sha256"],
                        manifest=manifest,
                        created_at=datetime.fromisoformat(manifest["created_at"]),
                    )
                )
                inserted_versions += 1
            await session.commit()
            return {
                "tasks": inserted_tasks,
                "arbitrations": inserted_arbitrations,
                "versions": inserted_versions,
            }

    async def get_agreement(self) -> dict[str, Any]:
        async with self._sessions() as session:
            return agreement_report(await self._ready_tasks(session))

    async def get_review_tasks(self) -> list[dict[str, Any]]:
        async with self._sessions() as session:
            tasks = await self._ready_tasks(session)
            arbitrations = await self._arbitrations(session)
            return build_dataset(tasks, arbitrations=arbitrations)["needs_review"]

    async def list_arbitrations(self) -> list[dict[str, Any]]:
        async with self._sessions() as session:
            return await self._arbitrations(session)

    async def arbitrate(
        self,
        *,
        sample_id: str,
        arbitrator: str,
        decision: str,
        sentiment: str | None,
        aspect_sentiments: list[dict[str, Any]],
        note: str = "",
        actor_name: str | None = None,
    ) -> dict[str, Any]:
        if actor_name is not None and actor_name != arbitrator:
            raise PermissionError("Arbitrator must match the authenticated user")
        async with self._sessions() as session:
            tasks = await self._ready_tasks(session)
            tasks_by_id = {task["sample_id"]: task for task in tasks}
            task = tasks_by_id.get(sample_id)
            if task is None:
                raise ValueError(f"Unknown or incomplete annotation sample: {sample_id}")
            original_conflicts = build_dataset(tasks)["needs_review"]
            if sample_id not in {item["sample_id"] for item in original_conflicts}:
                raise ValueError("Only conflicted or explicitly flagged samples need arbitration")
            record = AnnotationArbitration(
                arbitration_id=f"ARB-{uuid4().hex}",
                sample_id=sample_id,
                arbitrator=arbitrator.strip(),
                decision=decision,
                sentiment=sentiment,
                aspect_sentiments=aspect_sentiments,
                note=note.strip(),
            )
            validate_arbitration(
                task,
                {
                    "arbitrator": arbitrator,
                    "decision": decision,
                    "sentiment": sentiment,
                    "aspect_sentiments": aspect_sentiments,
                },
            )
            session.add(record)
            await session.commit()
            arbitrations = await self._arbitrations(session)
            remaining = build_dataset(tasks, arbitrations=arbitrations)["needs_review"]
            return {
                **_arbitration_dict(record),
                "remaining_review_count": len(remaining),
            }

    async def build(self, seed: int = 42) -> dict[str, Any]:
        async with self._sessions() as session:
            tasks = await self._ready_tasks(session)
            arbitrations = await self._arbitrations(session)
            sources = {
                "tasks": "database:annotation_task",
                "tasks_sha256": _snapshot_hash(tasks),
                "arbitrations": "database:annotation_arbitration",
                "arbitrations_sha256": _snapshot_hash(arbitrations),
            }
            result = self._artifact_service.build_from_data(
                tasks,
                arbitrations,
                seed=seed,
                sources=sources,
            )
            manifest = result["manifest"]
            session.add(
                AnnotationDatasetVersion(
                    version=manifest["version"],
                    parent_version=manifest["parent_version"],
                    seed=seed,
                    tasks_sha256=sources["tasks_sha256"],
                    arbitrations_sha256=sources["arbitrations_sha256"],
                    manifest=manifest,
                )
            )
            await session.commit()
            return result

    async def list_versions(self) -> list[dict[str, Any]]:
        async with self._sessions() as session:
            rows = await session.scalars(
                select(AnnotationDatasetVersion).order_by(AnnotationDatasetVersion.id)
            )
            return [row.manifest for row in rows]

    async def get_version(self, version: str) -> dict[str, Any]:
        if not re.fullmatch(r"v\d{4}", version):
            raise ValueError("Version must use the form v0001")
        async with self._sessions() as session:
            row = await session.scalar(
                select(AnnotationDatasetVersion).where(
                    AnnotationDatasetVersion.version == version
                )
            )
            if row is None:
                raise FileNotFoundError(f"Dataset version not found: {version}")
            return row.manifest
