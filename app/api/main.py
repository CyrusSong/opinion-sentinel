from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app import __version__
from app.auth import Actor
from app.config import get_settings
from app.container import build_container
from app.db import init_db
from app.domain import DocumentInput
from app.models import RawDocument
from app.outbox import publish_pending_events
from app.schemas import (
    AggregationRuleCreate,
    AnnotationArbitrateCreate,
    AnnotationAssignCreate,
    AnnotationBuildCreate,
    AnnotationDocumentImportCreate,
    AnnotationSubmissionCreate,
    CollectionSourceCreate,
    DocumentCreate,
    DocumentOut,
    EvaluationRunCreate,
    EventCreate,
    LoginCreate,
    ReviewCreate,
    UserCreate,
)
from app.services import EventAnalysisInProgress, OpinionService


@asynccontextmanager
async def lifespan(app: FastAPI):
    container = build_container(get_settings())
    await init_db(container.engine)
    app.state.container = container
    try:
        yield
    finally:
        await container.close()


app = FastAPI(
    title="Opinion Sentinel",
    version=__version__,
    description="Multi-source opinion monitoring and multi-agent risk assessment",
    lifespan=lifespan,
)


bearer = HTTPBearer(auto_error=False)


async def get_current_actor(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
) -> Actor:
    container = request.app.state.container
    if not container.settings.auth_enabled:
        return Actor(username="local-admin", display_name="Local Admin", role="ADMIN")
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication is required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        return await container.auth_service.verify_token(credentials.credentials)
    except PermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def require_roles(*roles: str):
    async def dependency(actor: Actor = Depends(get_current_actor)) -> Actor:
        if actor.role not in roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Required role: {' or '.join(roles)}",
            )
        return actor

    return dependency


def get_service(request: Request) -> OpinionService:
    return request.app.state.container.service


def document_out(document: RawDocument) -> DocumentOut:
    return DocumentOut(
        id=document.id,
        source=document.source,
        external_id=document.external_id,
        content=document.content,
        url=document.url,
        brand=document.brand,
        product=document.product,
        content_hash=document.content_hash,
    )


@app.get("/health")
async def health(request: Request):
    container = request.app.state.container
    return {
        "status": "ok",
        "version": __version__,
        "event_bus": container.settings.event_bus_backend,
        "cache": container.settings.cache_backend,
        "sentiment_provider": container.settings.sentiment_provider,
        "report_provider": container.settings.report_provider,
        "auth_enabled": container.settings.auth_enabled,
    }


@app.post("/documents", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
async def create_document(payload: DocumentCreate, request: Request):
    document = await get_service(request).ingest_document(
        DocumentInput(**payload.model_dump())
    )
    return document_out(document)


@app.post("/documents/{document_id}/analyze")
async def analyze_document(document_id: int, request: Request):
    try:
        analysis = await get_service(request).process_document(document_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "document_id": analysis.document_id,
        "sentiment": analysis.sentiment,
        "polarity": analysis.polarity,
        "confidence": analysis.confidence,
        "aspects": analysis.aspects,
        "model_version": analysis.model_version,
    }


@app.post("/events", status_code=status.HTTP_201_CREATED)
async def create_event(payload: EventCreate, request: Request):
    try:
        event = await get_service(request).create_event(**payload.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"id": event.id, "title": event.title, "status": event.status}


@app.post("/events/{event_id}/analyze")
async def analyze_event(event_id: int, request: Request):
    try:
        return await get_service(request).analyze_event(event_id)
    except EventAnalysisInProgress as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/events")
async def list_events(request: Request):
    events = await get_service(request).list_events()
    return [
        {
            "id": event.id,
            "title": event.title,
            "brand": event.brand,
            "product": event.product,
            "status": event.status,
            "risk_level": event.risk_level,
            "summary": event.summary,
            "updated_at": event.updated_at,
        }
        for event in events
    ]


@app.get("/events/{event_id}")
async def event_detail(event_id: int, request: Request):
    try:
        return await get_service(request).event_detail(event_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/events/{event_id}/review")
async def review_event(event_id: int, payload: ReviewCreate, request: Request):
    try:
        event = await get_service(request).review_event(
            event_id=event_id,
            **payload.model_dump(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "event_id": event.id,
        "status": event.status,
        "risk_level": event.risk_level,
    }


@app.post("/admin/outbox/publish")
async def publish_outbox(request: Request):
    container = request.app.state.container
    if container.settings.environment != "local":
        raise HTTPException(status_code=403, detail="Use the standalone outbox worker")
    count = await publish_pending_events(
        container.sessions,
        container.event_bus,
        container.settings.outbox_batch_size,
    )
    return {"published": count}


@app.get("/documents")
async def list_documents(request: Request, limit: int = 100):
    rows = await get_service(request).list_documents(limit=max(1, min(limit, 500)))
    return [
        {
            "id": document.id,
            "source": document.source,
            "external_id": document.external_id,
            "url": document.url,
            "content": document.content,
            "brand": document.brand,
            "product": document.product,
            "published_at": document.published_at,
            "collected_at": document.collected_at,
            "analysis": (
                {
                    "sentiment": analysis.sentiment,
                    "confidence": analysis.confidence,
                    "model_version": analysis.model_version,
                }
                if analysis
                else None
            ),
        }
        for document, analysis in rows
    ]


@app.get("/documents/{document_id}/analysis")
async def get_document_analysis(document_id: int, request: Request):
    analysis = await get_service(request).get_document_analysis(document_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis is not ready")
    return {
        "document_id": analysis.document_id,
        "sentiment": analysis.sentiment,
        "confidence": analysis.confidence,
        "aspects": analysis.aspects,
        "model_version": analysis.model_version,
    }


@app.post("/sources", status_code=status.HTTP_201_CREATED)
async def create_collection_source(payload: CollectionSourceCreate, request: Request):
    try:
        source = await request.app.state.container.collection_service.create_source(
            **payload.model_dump()
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "id": source.id,
        "name": source.name,
        "source_type": source.source_type,
        "enabled": source.enabled,
        "next_run_at": source.next_run_at,
    }


@app.get("/sources")
async def list_collection_sources(request: Request):
    sources = await request.app.state.container.collection_service.list_sources()
    return [
        {
            "id": source.id,
            "name": source.name,
            "source_type": source.source_type,
            "uri": source.uri,
            "enabled": source.enabled,
            "interval_seconds": source.interval_seconds,
            "next_run_at": source.next_run_at,
            "last_run_at": source.last_run_at,
        }
        for source in sources
    ]


@app.post("/sources/{source_id}/collect")
async def collect_source(source_id: int, request: Request):
    try:
        run = await request.app.state.container.collection_service.run_source(source_id)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "id": run.id,
        "trace_id": run.trace_id,
        "status": run.status,
        "fetched_count": run.fetched_count,
        "inserted_count": run.inserted_count,
        "duplicate_count": run.duplicate_count,
        "error_count": run.error_count,
        "errors": run.errors,
    }


@app.get("/sources/{source_id}/runs")
async def list_collection_runs(source_id: int, request: Request):
    runs = await request.app.state.container.collection_service.list_runs(source_id)
    return [
        {
            "id": run.id,
            "trace_id": run.trace_id,
            "status": run.status,
            "fetched_count": run.fetched_count,
            "inserted_count": run.inserted_count,
            "duplicate_count": run.duplicate_count,
            "error_count": run.error_count,
            "errors": run.errors,
            "started_at": run.started_at,
            "finished_at": run.finished_at,
        }
        for run in runs
    ]


@app.post("/aggregation-rules", status_code=status.HTTP_201_CREATED)
async def create_aggregation_rule(payload: AggregationRuleCreate, request: Request):
    try:
        rule = await request.app.state.container.aggregation_service.create_rule(
            **payload.model_dump()
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "id": rule.id,
        "name": rule.name,
        "enabled": rule.enabled,
        "next_run_at": rule.next_run_at,
    }


@app.get("/aggregation-rules")
async def list_aggregation_rules(request: Request):
    rules = await request.app.state.container.aggregation_service.list_rules()
    return [
        {
            "id": rule.id,
            "name": rule.name,
            "brand": rule.brand,
            "product": rule.product,
            "aspect": rule.aspect,
            "window_minutes": rule.window_minutes,
            "min_documents": rule.min_documents,
            "min_distinct_sources": rule.min_distinct_sources,
            "enabled": rule.enabled,
            "auto_analyze": rule.auto_analyze,
            "interval_seconds": rule.interval_seconds,
            "next_run_at": rule.next_run_at,
            "last_run_at": rule.last_run_at,
            "last_error": rule.last_error,
        }
        for rule in rules
    ]


@app.post("/aggregation-rules/{rule_id}/run")
async def run_aggregation_rule(
    rule_id: int,
    request: Request,
    window_end: str | None = None,
):
    from datetime import datetime

    parsed_window_end = datetime.fromisoformat(window_end) if window_end else None
    try:
        run = await request.app.state.container.aggregation_service.run_rule(
            rule_id,
            parsed_window_end,
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "id": run.id,
        "trace_id": run.trace_id,
        "status": run.status,
        "window_start": run.window_start,
        "window_end": run.window_end,
        "candidate_count": run.candidate_count,
        "created_event_count": run.created_event_count,
        "updated_event_count": run.updated_event_count,
        "analyzed_event_count": run.analyzed_event_count,
        "errors": run.errors,
    }


@app.post("/aggregation/run")
async def run_due_aggregation_rules(request: Request):
    runs = await request.app.state.container.aggregation_service.run_due_rules()
    return {
        "count": len(runs),
        "trace_ids": [run.trace_id for run in runs],
        "analyzed_event_count": sum(run.analyzed_event_count for run in runs),
    }


@app.get("/aggregation-rules/{rule_id}/runs")
async def list_aggregation_runs(rule_id: int, request: Request):
    runs = await request.app.state.container.aggregation_service.list_runs(rule_id)
    return [
        {
            "id": run.id,
            "trace_id": run.trace_id,
            "status": run.status,
            "window_start": run.window_start,
            "window_end": run.window_end,
            "candidate_count": run.candidate_count,
            "created_event_count": run.created_event_count,
            "updated_event_count": run.updated_event_count,
            "analyzed_event_count": run.analyzed_event_count,
            "errors": run.errors,
            "started_at": run.started_at,
            "finished_at": run.finished_at,
        }
        for run in runs
    ]


@app.get("/evaluation/reports")
async def list_evaluation_reports(request: Request):
    return request.app.state.container.evaluation_service.list_reports()


@app.get("/evaluation/reports/{report_id}")
async def get_evaluation_report(report_id: str, request: Request):
    try:
        return request.app.state.container.evaluation_service.get_report(report_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/evaluation/run")
async def run_evaluation(payload: EvaluationRunCreate, request: Request):
    try:
        return await request.app.state.container.evaluation_service.run(payload.provider)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/auth/login")
async def login(payload: LoginCreate, request: Request):
    result = await request.app.state.container.auth_service.authenticate(
        payload.username,
        payload.password,
    )
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )
    return result


@app.get("/auth/me")
async def get_authenticated_user(actor: Actor = Depends(get_current_actor)):
    return {
        "username": actor.username,
        "display_name": actor.display_name,
        "role": actor.role,
    }


@app.post("/auth/users")
async def create_annotation_user(
    payload: UserCreate,
    request: Request,
    _actor: Actor = Depends(require_roles("ADMIN")),
):
    try:
        return await request.app.state.container.auth_service.create_user(
            **payload.model_dump()
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/auth/users")
async def list_annotation_users(
    request: Request,
    _actor: Actor = Depends(require_roles("ADMIN")),
):
    return await request.app.state.container.auth_service.list_users()


@app.post("/annotation/tasks/import")
async def import_annotation_documents(
    payload: AnnotationDocumentImportCreate,
    request: Request,
    _actor: Actor = Depends(require_roles("ADMIN")),
):
    try:
        return await request.app.state.container.annotation_review_service.import_documents(
            **payload.model_dump(),
            validate_users=request.app.state.container.settings.auth_enabled,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/annotation/tasks")
async def list_annotation_tasks(
    request: Request,
    actor: Actor = Depends(get_current_actor),
):
    return await request.app.state.container.annotation_review_service.list_tasks(
        actor_name=actor.username,
        actor_role=actor.role,
    )


@app.post("/annotation/tasks/{sample_id}/assign")
async def assign_annotation_task(
    sample_id: str,
    payload: AnnotationAssignCreate,
    request: Request,
    _actor: Actor = Depends(require_roles("ADMIN")),
):
    try:
        return await request.app.state.container.annotation_review_service.assign_task(
            sample_id=sample_id,
            **payload.model_dump(),
            validate_users=request.app.state.container.settings.auth_enabled,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/annotation/tasks/{sample_id}/annotations")
async def submit_annotation(
    sample_id: str,
    payload: AnnotationSubmissionCreate,
    request: Request,
    actor: Actor = Depends(require_roles("ADMIN", "ANNOTATOR")),
):
    try:
        return await request.app.state.container.annotation_review_service.submit_annotation(
            sample_id=sample_id,
            **payload.model_dump(),
            actor_name=(
                actor.username
                if request.app.state.container.settings.auth_enabled
                else None
            ),
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/annotation/submissions")
async def list_annotation_submissions(
    request: Request,
    _actor: Actor = Depends(require_roles("ADMIN", "ARBITRATOR", "VIEWER")),
):
    return await request.app.state.container.annotation_review_service.list_submissions()


@app.get("/annotation/agreement")
async def get_annotation_agreement(
    request: Request,
    _actor: Actor = Depends(get_current_actor),
):
    return await request.app.state.container.annotation_review_service.get_agreement()


@app.get("/annotation/review-tasks")
async def get_annotation_review_tasks(
    request: Request,
    _actor: Actor = Depends(require_roles("ADMIN", "ARBITRATOR", "VIEWER")),
):
    return await request.app.state.container.annotation_review_service.get_review_tasks()


@app.get("/annotation/arbitrations")
async def list_annotation_arbitrations(
    request: Request,
    _actor: Actor = Depends(require_roles("ADMIN", "ARBITRATOR", "VIEWER")),
):
    return await request.app.state.container.annotation_review_service.list_arbitrations()


@app.post("/annotation/arbitrate")
async def arbitrate_annotation(
    payload: AnnotationArbitrateCreate,
    request: Request,
    actor: Actor = Depends(require_roles("ADMIN", "ARBITRATOR")),
):
    try:
        return await request.app.state.container.annotation_review_service.arbitrate(
            **payload.model_dump(),
            actor_name=(
                actor.username
                if request.app.state.container.settings.auth_enabled
                else None
            ),
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/annotation/versions")
async def list_annotation_versions(
    request: Request,
    _actor: Actor = Depends(get_current_actor),
):
    return await request.app.state.container.annotation_review_service.list_versions()


@app.get("/annotation/versions/{version}")
async def get_annotation_version(
    version: str,
    request: Request,
    _actor: Actor = Depends(get_current_actor),
):
    try:
        return await request.app.state.container.annotation_review_service.get_version(version)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/annotation/build")
async def build_annotation_dataset(
    request: Request,
    payload: AnnotationBuildCreate,
    _actor: Actor = Depends(require_roles("ADMIN", "ARBITRATOR")),
):
    return await request.app.state.container.annotation_review_service.build(seed=payload.seed)
