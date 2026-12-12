"""Shared HTTP client: generic User-Agent, polite pacing, and retries with exponential backoff."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, TypeVar

import httpx
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from wit.config import Ingest

T = TypeVar("T")


class BadResponse(Exception):
    """The server answered 200 but the body is not what we asked for (e.g. an HTML error page)."""


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, BadResponse | httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False


class PoliteClient:
    """Wraps httpx.Client so every request waits `request_delay_s` since the previous one."""

    def __init__(
        self,
        cfg: Ingest,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = httpx.Client(
            headers={"User-Agent": cfg.user_agent},
            timeout=cfg.timeout_s,
            transport=transport,
            follow_redirects=True,
        )
        self._delay = cfg.request_delay_s
        self._sleep = sleep
        self._last: float | None = None
        self._retry = retry(
            retry=retry_if_exception(_retryable),
            stop=stop_after_attempt(cfg.max_retries + 1),
            wait=wait_exponential(multiplier=self._delay, max=120),
            sleep=sleep,
            reraise=True,
        )

    def _pace(self) -> None:
        if self._last is not None:
            wait = self._delay - (time.monotonic() - self._last)
            if wait > 0:
                self._sleep(wait)
        self._last = time.monotonic()

    def get(self, url: str, params: dict[str, Any], check: Callable[[httpx.Response], T]) -> T:
        """GET with pacing and retries. `check` parses the response, raising BadResponse if bad."""

        def attempt() -> T:
            self._pace()
            r = self._client.get(url, params=params)
            r.raise_for_status()
            return check(r)

        result: T = self._retry(attempt)()
        return result

    def close(self) -> None:
        self._client.close()
