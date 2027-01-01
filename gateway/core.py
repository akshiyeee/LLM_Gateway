"""The gateway itself: cache lookup, then try each target until one answers."""
import json
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx

from .breaker import CircuitBreaker
from .cache import ResponseCache
from .config import Config, Target
from .router import plan

# The request itself is fine, so another provider may still be able to answer it.
FAILOVER_STATUS = {401, 402, 403, 404, 408, 409, 425, 429}


class GatewayError(Exception):
    def __init__(self, status: int, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.status, self.message, self.retry_after = status, message, retry_after


class UpstreamRejected(Exception):
    """The provider says the request is invalid, so trying another one won't help."""

    def __init__(self, status: int, body: bytes, content_type: str):
        self.status, self.body, self.content_type = status, body, content_type


def parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())


class Gateway:
    def __init__(self, config: Config, client: httpx.AsyncClient, clock=time.monotonic):
        self.config, self.client = config, client
        self.cache = ResponseCache(config.cache_ttl_seconds, config.cache_max_entries, clock)
        self.breakers = defaultdict(
            lambda: CircuitBreaker(config.breaker_failures, config.breaker_cooldown_seconds, clock)
        )
        self.stats = Counter()

    async def _send(self, target: Target, body: dict) -> httpx.Response:
        provider = self.config.providers[target.provider]
        headers = {"Authorization": f"Bearer {provider.api_key}"} if provider.api_key else {}
        request = self.client.build_request(
            "POST",
            f"{provider.base_url}/chat/completions",
            json={**body, "model": target.model},
            headers=headers,
            timeout=self.config.timeout_seconds,
        )
        return await self.client.send(request, stream=True)

    async def _first_answer(self, body: dict, read_json: bool):
        """Try targets in order. Returns (target, response or parsed JSON)."""
        targets = plan(self.config, body["model"], body["messages"])
        if not targets:
            raise GatewayError(503, "No provider for this model has an API key set")
        tried = 0
        for target in targets:
            breaker = self.breakers[target]
            if not breaker.acquire():
                continue
            if tried:
                self.stats["failovers"] += 1
            tried += 1
            response, keep_open = None, False
            try:
                response = await self._send(target, body)
                status = response.status_code
                if status in FAILOVER_STATUS or status >= 500:
                    self.stats["upstream_errors"] += 1
                    breaker.failure(parse_retry_after(response.headers.get("retry-after")))
                    continue
                if status >= 400:
                    await response.aread()
                    breaker.success()
                    raise UpstreamRejected(
                        status, response.content,
                        response.headers.get("content-type", "application/json"),
                    )
                if read_json:
                    await response.aread()
                    result = response.json()
                else:
                    result, keep_open = response, True
                breaker.success()
                return target, result
            except (httpx.HTTPError, json.JSONDecodeError, UnicodeDecodeError):
                self.stats["upstream_errors"] += 1
                breaker.failure()
            finally:
                breaker.release()
                if response is not None and not keep_open:
                    await response.aclose()
        if tried:
            raise GatewayError(502, "Every available provider failed to answer")
        wait = min(self.breakers[t].seconds_left() for t in targets)
        raise GatewayError(503, "Every provider is paused after repeated failures", wait)

    async def complete(self, body: dict, use_cache: bool = True) -> tuple[dict, str, str]:
        """Returns (response JSON, who served it, 'hit' | 'miss' | 'bypass')."""
        self.stats["requests"] += 1
        key = ResponseCache.key(body)
        if use_cache and (cached := self.cache.get(key)) is not None:
            self.stats["cache_hits"] += 1
            return cached, "cache", "hit"
        target, data = await self._first_answer(body, read_json=True)
        if use_cache:
            self.cache.set(key, data)
        return data, str(target), "miss" if use_cache else "bypass"

    async def stream(self, body: dict):
        """Returns (who serves it, async iterator of raw SSE bytes).

        Failover happens before the first byte. After that the client has seen part of
        an answer, so a dropped connection is reported instead of silently restarted.
        """
        self.stats["requests"] += 1
        target, response = await self._first_answer(body, read_json=False)

        async def chunks():
            try:
                async for chunk in response.aiter_bytes():
                    yield chunk
            except httpx.HTTPError:
                self.stats["upstream_errors"] += 1
                self.breakers[target].failure()
                error = {"error": {"message": "Provider disconnected mid-stream", "type": "gateway_error"}}
                yield f"\n\ndata: {json.dumps(error)}\n\n".encode()
            finally:
                await response.aclose()

        return str(target), chunks()
