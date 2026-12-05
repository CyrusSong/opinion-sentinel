import csv
import io
from typing import Any

from app.collectors.base import CollectionBatch, canonicalize_url, parse_datetime, read_text
from app.domain import DocumentInput


class CsvConnector:
    async def collect(self, uri: str, config: dict[str, Any]) -> CollectionBatch:
        content = await read_text(uri, timeout_seconds=int(config.get("timeout_seconds", 30)))
        reader = csv.DictReader(io.StringIO(content))
        content_column = str(config.get("content_column", "content"))
        if not reader.fieldnames or content_column not in reader.fieldnames:
            raise ValueError(f"CSV must contain the {content_column!r} column")

        batch = CollectionBatch()
        source_name = str(config.get("source_name", "csv"))
        limit = int(config.get("limit", 1000))
        for row_number, row in enumerate(reader, start=2):
            if len(batch.documents) >= limit:
                break
            try:
                text = (row.get(content_column) or "").strip()
                if not text:
                    batch.errors.append(f"Row {row_number}: empty content")
                    continue
                external_id = (
                    row.get(str(config.get("id_column", "external_id")))
                    or row.get(str(config.get("url_column", "url")))
                    or f"row:{row_number}"
                )
                batch.documents.append(
                    DocumentInput(
                        source=str(config.get("source_name", source_name)),
                        external_id=external_id,
                        content=text,
                        url=canonicalize_url(row.get(str(config.get("url_column", "url")))),
                        author=row.get(str(config.get("author_column", "author"))) or None,
                        published_at=parse_datetime(
                            row.get(str(config.get("published_at_column", "published_at")))
                        ),
                        brand=row.get("brand") or config.get("brand"),
                        product=row.get("product") or config.get("product"),
                    )
                )
            except Exception as exc:
                batch.errors.append(f"Row {row_number}: {type(exc).__name__}: {exc}")
        return batch
