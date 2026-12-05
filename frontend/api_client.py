import os
from typing import Any

import httpx


class ApiClient:
    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = 120,
        token: str | None = None,
    ) -> None:
        self.base_url = (
            base_url or os.getenv("OPINION_API_URL", "http://127.0.0.1:8000")
        ).rstrip("/")
        self.timeout = timeout
        self.token = token

    def get(self, path: str, **params) -> Any:
        return self._request("GET", path, params=params or None)

    def post(self, path: str, payload: dict[str, Any] | None = None) -> Any:
        return self._request("POST", path, json=payload)

    def _request(self, method: str, path: str, **kwargs) -> Any:
        headers = kwargs.pop("headers", {})
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        with httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout,
        ) as client:
            response = client.request(method, path, headers=headers, **kwargs)
            if response.is_error:
                try:
                    detail = response.json().get("detail", response.text)
                except ValueError:
                    detail = response.text
                raise RuntimeError(f"{response.status_code}: {detail}") from None
            return response.json()

    def health(self) -> dict:
        return self.get("/health")

    def events(self) -> list[dict]:
        return self.get("/events")

    def event(self, event_id: int) -> dict:
        return self.get(f"/events/{event_id}")

    def documents(self, limit: int = 100) -> list[dict]:
        return self.get("/documents", limit=limit)

    def sources(self) -> list[dict]:
        return self.get("/sources")

    def rules(self) -> list[dict]:
        return self.get("/aggregation-rules")
