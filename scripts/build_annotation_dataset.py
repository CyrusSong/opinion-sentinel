import argparse
import asyncio
import json

from app.config import get_settings
from app.container import build_container
from app.db import init_db


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    container = build_container(get_settings())
    try:
        await init_db(container.engine)
        result = await container.annotation_review_service.build(seed=args.seed)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        await container.close()


if __name__ == "__main__":
    asyncio.run(main())
