from collections.abc import AsyncIterator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.models import Base


def create_engine(database_url: str) -> AsyncEngine:
    return create_async_engine(database_url, pool_pre_ping=True)


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)


POSTGRES_PATCHES = {
    "aggregation_key": "VARCHAR(300)",
    "rule_id": "INTEGER",
    "window_start": "TIMESTAMPTZ",
    "window_end": "TIMESTAMPTZ",
    "aspect": "VARCHAR(100)",
    "document_signature": "VARCHAR(64)",
    "analysis_status": "VARCHAR(30) NOT NULL DEFAULT 'PENDING'",
}


async def init_db(engine: AsyncEngine) -> None:
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
        if engine.dialect.name == "postgresql":
            for column, definition in POSTGRES_PATCHES.items():
                await connection.execute(
                    text(
                        f"ALTER TABLE opinion_event "
                        f"ADD COLUMN IF NOT EXISTS {column} {definition}"
                    )
                )
            await connection.execute(
                text(
                    """
                    DO $$
                    BEGIN
                        IF NOT EXISTS (
                            SELECT 1 FROM pg_constraint
                            WHERE conname = 'opinion_event_aggregation_key_key'
                        ) AND NOT EXISTS (
                            SELECT 1 FROM pg_indexes
                            WHERE indexname = 'uq_opinion_event_aggregation_key'
                        ) THEN
                            CREATE UNIQUE INDEX uq_opinion_event_aggregation_key
                            ON opinion_event(aggregation_key);
                        END IF;
                    END $$;
                    """
                )
            )


async def get_session(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    async with session_factory() as session:
        yield session
