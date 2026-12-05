from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.events import EventBus
from app.models import OutboxEvent


async def publish_pending_events(
    session_factory: async_sessionmaker[AsyncSession],
    event_bus: EventBus,
    batch_size: int = 50,
) -> int:
    """Run one or more publishers only after adding locking/leader election."""

    published_count = 0
    async with session_factory() as session:
        result = await session.execute(
            select(OutboxEvent)
            .where(OutboxEvent.published.is_(False))
            .order_by(OutboxEvent.id)
            .limit(batch_size)
        )
        pending = list(result.scalars())
        for event in pending:
            try:
                await event_bus.publish(event.topic, event.event_key, event.payload)
            except Exception as exc:  # Keep the event for a later retry.
                event.attempts += 1
                event.last_error = str(exc)
                await session.commit()
                continue
            event.published = True
            event.attempts += 1
            event.last_error = None
            event.published_at = datetime.now(UTC)
            published_count += 1
        await session.commit()
    return published_count
