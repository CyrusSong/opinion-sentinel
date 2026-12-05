import argparse
import asyncio
import getpass
import json
import os

from app.config import get_settings
from app.container import build_container
from app.db import init_db


async def main() -> None:
    parser = argparse.ArgumentParser(description="Create one annotation platform user")
    parser.add_argument("--username", required=True)
    parser.add_argument("--display-name", required=True)
    parser.add_argument(
        "--role",
        required=True,
        choices=["ADMIN", "ANNOTATOR", "ARBITRATOR", "VIEWER"],
    )
    args = parser.parse_args()
    password = os.getenv("ANNOTATION_BOOTSTRAP_PASSWORD")
    if not password:
        password = getpass.getpass("Password (at least 12 characters): ")
    container = build_container(get_settings())
    try:
        await init_db(container.engine)
        user = await container.auth_service.create_user(
            username=args.username,
            display_name=args.display_name,
            password=password,
            role=args.role,
        )
        print(json.dumps(user, ensure_ascii=False, indent=2))
        print("Password was not written to logs or project files.")
    finally:
        await container.close()


if __name__ == "__main__":
    asyncio.run(main())
