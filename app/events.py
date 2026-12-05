import asyncio
import json
from collections import defaultdict
from collections.abc import AsyncIterator
from typing import Protocol

from aiokafka import AIOKafkaConsumer, AIOKafkaProducer

from app.domain import EventMessage

TOPIC_RAW = "opinion.raw"
TOPIC_ANALYZED = "opinion.analyzed"
TOPIC_REVIEW_REQUIRED = "opinion.review.required"
TOPIC_ALERT = "opinion.alert"


class EventBus(Protocol):
    async def publish(self, topic: str, key: str, value: dict) -> None: ...

    def messages(self, topic: str, group_id: str) -> AsyncIterator[EventMessage]: ...

    async def close(self) -> None: ...


class InMemoryEventBus:
    def __init__(self) -> None:
        self._topics: dict[str, asyncio.Queue[EventMessage]] = defaultdict(asyncio.Queue)

    async def publish(self, topic: str, key: str, value: dict) -> None:
        await self._topics[topic].put(EventMessage(topic=topic, key=key, value=value))

    async def messages(self, topic: str, group_id: str) -> AsyncIterator[EventMessage]:
        del group_id
        while True:
            yield await self._topics[topic].get()

    async def close(self) -> None:
        return None


class KafkaEventBus:
    def __init__(self, bootstrap_servers: str, client_id: str) -> None:
        self._bootstrap_servers = bootstrap_servers
        self._client_id = client_id
        self._producer: AIOKafkaProducer | None = None

    async def _get_producer(self) -> AIOKafkaProducer:
        if self._producer is None:
            self._producer = AIOKafkaProducer(
                bootstrap_servers=self._bootstrap_servers,
                client_id=self._client_id,
                enable_idempotence=True,
                value_serializer=lambda value: json.dumps(
                    value, ensure_ascii=False, default=str
                ).encode("utf-8"),
                key_serializer=lambda value: value.encode("utf-8"),
            )
            await self._producer.start()
        return self._producer

    async def publish(self, topic: str, key: str, value: dict) -> None:
        producer = await self._get_producer()
        await producer.send_and_wait(topic, key=key, value=value)

    async def messages(self, topic: str, group_id: str) -> AsyncIterator[EventMessage]:
        consumer = AIOKafkaConsumer(
            topic,
            bootstrap_servers=self._bootstrap_servers,
            group_id=group_id,
            enable_auto_commit=False,
            auto_offset_reset="earliest",
            value_deserializer=lambda value: json.loads(value.decode("utf-8")),
            key_deserializer=lambda value: value.decode("utf-8") if value else "",
        )
        await consumer.start()
        try:
            async for message in consumer:
                yield EventMessage(
                    topic=message.topic,
                    key=message.key or "",
                    value=message.value,
                )
                # The worker commits only after its database transaction succeeds.
                await consumer.commit()
        finally:
            await consumer.stop()

    async def close(self) -> None:
        if self._producer is not None:
            await self._producer.stop()
            self._producer = None
