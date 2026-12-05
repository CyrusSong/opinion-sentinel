import argparse
import asyncio

from app.config import get_settings
from app.container import build_container
from app.db import init_db
from app.outbox import publish_pending_events


async def run(once: bool) -> None:
    settings = get_settings()
    container = build_container(settings)
    await init_db(container.engine)
    try:
        while True:
            count = await publish_pending_events(
                container.sessions,
                container.event_bus,
                settings.outbox_batch_size,
            )
            print(f"Published {count} outbox events")
            if once:
                break
            await asyncio.sleep(1 if count == 0 else 0.1)
    finally:
        await container.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args.once))


if __name__ == "__main__":
    main()
