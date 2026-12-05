from datetime import UTC, datetime
from typing import Any

import feedparser

from app.collectors.base import CollectionBatch, canonicalize_url, plain_text, read_text
from app.domain import DocumentInput


class RssConnector:
    async def collect(self, uri: str, config: dict[str, Any]) -> CollectionBatch:
        content = await read_text(uri, timeout_seconds=int(config.get("timeout_seconds", 30)))
        feed = feedparser.parse(content)
        if feed.bozo and not feed.entries:
            raise ValueError(f"Cannot parse RSS/Atom feed: {feed.bozo_exception}")

        batch = CollectionBatch()
        source_name = str(config.get("source_name", "rss"))
        limit = int(config.get("limit", 100))
        seen_ids = set(config.get("seen_ids", []))
        new_seen_ids = list(seen_ids)

        for entry in feed.entries[:limit]:
            try:
                url = canonicalize_url(entry.get("link"))
                external_id = str(entry.get("id") or entry.get("guid") or url or "")
                title = plain_text(entry.get("title", ""))
                body = plain_text(entry.get("summary", ""))
                if not body and entry.get("content"):
                    body = plain_text(entry["content"][0].get("value", ""))
                text = "\n".join(part for part in (title, body) if part).strip()
                if not text:
                    batch.errors.append("Skipped an entry without text or URL")
                    continue
                if not external_id:
                    external_id = f"text:{hash(text)}"
                if external_id in seen_ids:
                    continue

                published_at = None
                time_struct = entry.get("published_parsed") or entry.get("updated_parsed")
                if time_struct:
                    published_at = datetime.fromtimestamp(
                        datetime(*time_struct[:6], tzinfo=UTC).timestamp(),
                        tz=UTC,
                    )
                batch.documents.append(
                    DocumentInput(
                        source=source_name,
                        external_id=external_id,
                        content=text,
                        url=url,
                        author=entry.get("author"),
                        published_at=published_at,
                        brand=config.get("brand"),
                        product=config.get("product"),
                    )
                )
                new_seen_ids.append(external_id)
            except Exception as exc:
                batch.errors.append(f"RSS entry error: {type(exc).__name__}: {exc}")

        batch.cursor = {
            "etag": feed.get("etag"),
            "last_modified": feed.get("modified"),
            "seen_ids": new_seen_ids[-500:],
        }
        return batch
