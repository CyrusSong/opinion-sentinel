import asyncio
import logging

from app.config import get_settings
from app.container import build_container
from app.db import init_db
from app.events import TOPIC_RAW

logger = logging.getLogger(__name__)


async def run() -> None:
    container = build_container(get_settings())
    await init_db(container.engine)
    try:
        async for message in container.event_bus.messages(
            TOPIC_RAW,
            group_id="opinion-analysis-worker",
        ):
            document_id = int(message.value["document_id"])
            try:
                analysis = await container.service.process_document(document_id)
                logger.info(
                    "Analyzed document %s with %s",
                    document_id,
                    analysis.model_version,
                )
            except Exception:
                # Do not request the next message, so Kafka does not commit this offset.
                logger.exception("Failed to analyze document %s", document_id)
                raise
    finally:
        await container.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run())


if __name__ == "__main__":
    main()
