from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Opinion Sentinel"
    environment: str = "local"
    database_url: str = "sqlite+aiosqlite:///./opinion_sentinel.db"

    event_bus_backend: str = "memory"
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_client_id: str = "opinion-sentinel"

    cache_backend: str = "memory"
    redis_url: str = "redis://localhost:6379/0"

    sentiment_provider: str = "heuristic"
    sentiment_model_name: str = "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment"
    report_provider: str = "template"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:0.5b"
    ollama_timeout_seconds: float = 90
    ollama_fallback_to_template: bool = True
    aspect_ollama_fallback_to_heuristic: bool = False

    outbox_batch_size: int = 50
    event_analysis_lock_ttl_seconds: int = 60
    collection_poll_seconds: int = 60
    aggregation_poll_seconds: int = 60
    project_root: Path = Field(default_factory=Path.cwd)
    evaluation_report_root: str = "evaluation/reports"

    auth_enabled: bool = False
    auth_secret_key: SecretStr = SecretStr("")
    auth_token_expire_minutes: int = 480


@lru_cache
def get_settings() -> Settings:
    return Settings()
