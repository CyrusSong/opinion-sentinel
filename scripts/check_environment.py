import argparse
import asyncio
import sys

import httpx
from redis.asyncio import Redis
from sqlalchemy import text

from app.aspect_sentiment import OllamaAspectSentimentAnalyzer
from app.config import Settings, get_settings
from app.container import build_container
from app.sentiment import HybridSentimentAnalyzer, TransformersSentimentAnalyzer


async def check_sentiment(settings: Settings) -> None:
    if settings.sentiment_provider == "ollama":
        analyzer = OllamaAspectSentimentAnalyzer(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
        )
    else:
        analyzer = HybridSentimentAnalyzer(
            TransformersSentimentAnalyzer(settings.sentiment_model_name)
        )
    result = await analyzer.analyze("售后一直推诿，车主非常失望")
    assert result.aspects, "Aspect extraction returned no aspects"
    print(
        f"[PASS] sentiment model={result.model_version} "
        f"label={result.sentiment} confidence={result.confidence:.4f}"
    )


async def check_ollama(settings: Settings) -> None:
    async with httpx.AsyncClient(
        base_url=settings.ollama_base_url,
        timeout=10,
    ) as client:
        response = await client.get("/api/tags")
        response.raise_for_status()
    models = [item.get("name", "") for item in response.json().get("models", [])]
    assert any(
        name == settings.ollama_model or name.startswith(f"{settings.ollama_model}:")
        for name in models
    ), f"Model {settings.ollama_model} is not pulled. Available: {models}"
    print(f"[PASS] Ollama model={settings.ollama_model}")


async def check_infrastructure(settings: Settings) -> None:
    container = build_container(settings)
    try:
        async with container.engine.connect() as connection:
            await connection.execute(text("SELECT 1"))
        print(f"[PASS] database={settings.database_url.split(':', 1)[0]}")

        if settings.event_bus_backend == "kafka":
            await container.event_bus.publish(
                "opinion.health",
                "environment-check",
                {"source": "check_environment.py"},
            )
            print("[PASS] Kafka producer")
        if settings.cache_backend == "redis":
            redis = Redis.from_url(settings.redis_url)
            try:
                assert await redis.ping()
            finally:
                await redis.aclose()
            print("[PASS] Redis ping")
    finally:
        await container.close()


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sentiment-only", action="store_true")
    parser.add_argument("--include-models", action="store_true")
    args = parser.parse_args()
    settings = get_settings()
    try:
        if args.sentiment_only:
            await check_sentiment(settings)
            return 0
        await check_infrastructure(settings)
        if args.include_models:
            if settings.sentiment_provider in {"transformers", "ollama"}:
                await check_sentiment(settings)
            if settings.report_provider == "ollama":
                await check_ollama(settings)
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
