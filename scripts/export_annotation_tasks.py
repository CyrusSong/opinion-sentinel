import argparse
from pathlib import Path

from sqlalchemy import select

from app.annotation_review import write_jsonl
from app.config import get_settings
from app.container import build_container
from app.models import RawDocument

ROOT = Path(__file__).parents[1]


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--output", type=Path, default=ROOT / "annotation" / "tasks_from_documents.jsonl")
    args = parser.parse_args()
    container = build_container(get_settings())
    try:
        async with container.sessions() as session:
            documents = list(
                await session.scalars(
                    select(RawDocument).order_by(RawDocument.id.desc()).limit(args.limit)
                )
            )
        tasks = []
        for document in documents:
            tasks.append(
                {
                    "sample_id": f"doc-{document.id}",
                    "event_id": f"document-{document.id}",
                    "text": document.content,
                    "sentiment": None,
                    "aspects": [],
                    "difficulty": "normal",
                    "source": document.source,
                    "url": document.url,
                    "published_at": document.published_at.isoformat() if document.published_at else None,
                    "brand": document.brand,
                    "product": document.product,
                    "annotations": [
                        {"annotator": "A", "sentiment": None, "aspect_sentiments": [], "needs_review": False},
                        {"annotator": "B", "sentiment": None, "aspect_sentiments": [], "needs_review": False},
                    ],
                }
            )
        write_jsonl(args.output, tasks)
        print(f"Exported {len(tasks)} annotation tasks to {args.output}")
    finally:
        await container.close()


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
