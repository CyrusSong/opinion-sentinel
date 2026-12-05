import time
from typing import Protocol

from redis.asyncio import Redis


class CacheLocks(Protocol):
    async def acquire_lock(self, name: str, token: str, ttl_seconds: int) -> bool: ...

    async def release_lock(self, name: str, token: str) -> bool: ...

    async def close(self) -> None: ...


class InMemoryCacheLocks:
    def __init__(self) -> None:
        self._locks: dict[str, tuple[str, float]] = {}

    async def acquire_lock(self, name: str, token: str, ttl_seconds: int) -> bool:
        now = time.monotonic()
        current = self._locks.get(name)
        if current and current[1] > now:
            return False
        self._locks[name] = (token, now + ttl_seconds)
        return True

    async def release_lock(self, name: str, token: str) -> bool:
        current = self._locks.get(name)
        if not current or current[0] != token:
            return False
        del self._locks[name]
        return True

    async def close(self) -> None:
        return None


class RedisCacheLocks:
    _release_script = """
    if redis.call('get', KEYS[1]) == ARGV[1] then
        return redis.call('del', KEYS[1])
    end
    return 0
    """

    def __init__(self, redis_url: str) -> None:
        self._client = Redis.from_url(redis_url, decode_responses=True)

    async def acquire_lock(self, name: str, token: str, ttl_seconds: int) -> bool:
        result = await self._client.set(name, token, nx=True, ex=ttl_seconds)
        return bool(result)

    async def release_lock(self, name: str, token: str) -> bool:
        result = await self._client.eval(self._release_script, 1, name, token)
        return bool(result)

    async def close(self) -> None:
        await self._client.aclose()
