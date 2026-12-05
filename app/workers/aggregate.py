import asyncio

from app.aggregation import AggregationScheduler
from app.config import get_settings
from app.container import build_container
from app.db import init_db


async def run(once: bool = False) -> None:
    settings = get_settings()
    container = build_container(settings)
    await init_db(container.engine)
    try:
        if once:
            runs = await container.aggregation_service.run_due_rules()
            print(f"Completed {len(runs)} aggregation run(s)")
        else:
            scheduler = AggregationScheduler(
                container.aggregation_service,
                poll_seconds=settings.aggregation_poll_seconds,
            )
            await scheduler.run_forever()
    finally:
        await container.close()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args.once))


if __name__ == "__main__":
    main()
