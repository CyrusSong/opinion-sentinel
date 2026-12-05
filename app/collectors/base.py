import html
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from app.domain import DocumentInput


@dataclass(slots=True)
class CollectionBatch:
    documents: list[DocumentInput] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    cursor: dict[str, Any] = field(default_factory=dict)


class Connector(Protocol):
    async def collect(self, uri: str, config: dict[str, Any]) -> CollectionBatch: ...


def canonicalize_url(url: str | None) -> str | None:
    if not url:
        return None
    parts = urlsplit(url.strip())
    if not parts.scheme or not parts.netloc:
        return None
    blocked_prefixes = ("utm_",)
    blocked_names = {"spm", "from", "share", "share_source", "ref", "ref_src"}
    query = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not key.lower().startswith(blocked_prefixes) and key.lower() not in blocked_names
    ]
    path = parts.path.rstrip("/") or "/"
    return urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), path, urlencode(query), "")
    )


def parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    normalized = value.strip().replace("Z", "+00:00")
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def ensure_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def plain_text(value: str) -> str:
    without_tags = re.sub(r"<[^>]+>", " ", value or "")
    return " ".join(html.unescape(without_tags).split())


async def read_text(uri: str, timeout_seconds: int = 30) -> str:
    if uri.startswith("file://"):
        return Path(uri[7:]).read_text(encoding="utf-8-sig")
    if uri.startswith(("http://", "https://")):
        async with httpx.AsyncClient(
            follow_redirects=True,
            timeout=timeout_seconds,
            headers={"User-Agent": "OpinionSentinel/0.1 (+authorized-feed-reader)"},
        ) as client:
            response = await client.get(uri)
            response.raise_for_status()
            return response.text
    return Path(uri).read_text(encoding="utf-8-sig")
