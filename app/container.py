from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.aggregation import AggregationService
from app.annotation_database_service import DatabaseAnnotationReviewService
from app.aspect_sentiment import OllamaAspectSentimentAnalyzer
from app.auth import AuthService
from app.cache import CacheLocks, InMemoryCacheLocks, RedisCacheLocks
from app.collection import CollectionService
from app.config import Settings
from app.db import create_engine, create_session_factory
from app.evaluation_service import EvaluationService
from app.events import EventBus, InMemoryEventBus, KafkaEventBus
from app.reporting import NarrativeProvider, OllamaNarrativeProvider
from app.sentiment import (
    HeuristicSentimentAnalyzer,
    HybridSentimentAnalyzer,
    SentimentAnalyzer,
    TransformersSentimentAnalyzer,
)
from app.services import OpinionService


@dataclass(slots=True)
class Container:
    settings: Settings
    engine: AsyncEngine
    sessions: async_sessionmaker[AsyncSession]
    event_bus: EventBus
    locks: CacheLocks
    analyzer: SentimentAnalyzer
    service: OpinionService
    collection_service: CollectionService
    aggregation_service: AggregationService
    evaluation_service: EvaluationService
    annotation_review_service: DatabaseAnnotationReviewService
    auth_service: AuthService

    async def close(self) -> None:
        await self.event_bus.close()
        await self.locks.close()
        await self.engine.dispose()


def build_container(settings: Settings) -> Container:
    engine = create_engine(settings.database_url)
    sessions = create_session_factory(engine)

    if settings.event_bus_backend == "kafka":
        event_bus: EventBus = KafkaEventBus(
            settings.kafka_bootstrap_servers,
            settings.kafka_client_id,
        )
    else:
        event_bus = InMemoryEventBus()

    if settings.cache_backend == "redis":
        locks: CacheLocks = RedisCacheLocks(settings.redis_url)
    else:
        locks = InMemoryCacheLocks()

    if settings.sentiment_provider == "transformers":
        analyzer: SentimentAnalyzer = HybridSentimentAnalyzer(
            TransformersSentimentAnalyzer(settings.sentiment_model_name)
        )
    elif settings.sentiment_provider == "ollama":
        analyzer = OllamaAspectSentimentAnalyzer(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
            fallback_to_heuristic=settings.aspect_ollama_fallback_to_heuristic,
        )
    else:
        analyzer = HeuristicSentimentAnalyzer()

    narrative_provider: NarrativeProvider | None = None
    if settings.report_provider == "ollama":
        narrative_provider = OllamaNarrativeProvider(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
            fallback_to_template=settings.ollama_fallback_to_template,
        )

    service = OpinionService(
        session_factory=sessions,
        analyzer=analyzer,
        event_bus=event_bus,
        locks=locks,
        narrative_provider=narrative_provider,
        lock_ttl_seconds=settings.event_analysis_lock_ttl_seconds,
    )
    collection_service = CollectionService(
        session_factory=sessions,
        opinion_service=service,
    )
    aggregation_service = AggregationService(
        session_factory=sessions,
        opinion_service=service,
    )
    evaluation_service = EvaluationService(
        settings=settings,
        analyzer=analyzer,
    )
    annotation_review_service = DatabaseAnnotationReviewService(
        sessions=sessions,
        project_root=settings.project_root.resolve(),
    )
    auth_service = AuthService(sessions=sessions, settings=settings)
    return Container(
        settings=settings,
        engine=engine,
        sessions=sessions,
        event_bus=event_bus,
        locks=locks,
        analyzer=analyzer,
        service=service,
        collection_service=collection_service,
        aggregation_service=aggregation_service,
        evaluation_service=evaluation_service,
        annotation_review_service=annotation_review_service,
        auth_service=auth_service,
    )
