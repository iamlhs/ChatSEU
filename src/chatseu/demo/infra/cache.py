"""Cache, single-flight and rate limiting primitives.

The demo runs entirely locally with ``TTLCache`` and ``LocalRateLimiter``.
When ``REDIS_URL`` is configured and ``redis`` is installed, the same public
surface is backed by a real Redis instance: JSON values with TTL, SETNX based
single-flight locks and a Lua-scripted ZSET sliding-window limiter.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any, Callable, Protocol


class CacheBackend(Protocol):
    backend_name: str

    def get(self, key: str) -> Any | None: ...
    def set(self, key: str, value: Any, ttl: float | None = None) -> None: ...
    def delete(self, key: str) -> None: ...
    def get_or_set(self, key: str, loader: Callable[[], Any], ttl: float | None = None) -> Any: ...
    def stats(self) -> dict[str, Any]: ...


class RateLimiter(Protocol):
    backend_name: str

    def allow(self, key: str, limit: int, window: float) -> "RateLimitDecision": ...


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    limit: int
    remaining: int
    reset_at: float
    retry_after: float = 0.0


class TTLCache:
    """Thread-safe in-process TTL cache with LRU eviction and single-flight loading."""

    backend_name = "local-ttl-lru"

    def __init__(self, *, max_entries: int = 256, default_ttl: float = 60.0) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self._max_entries = max_entries
        self._default_ttl = default_ttl
        self._entries: "OrderedDict[str, tuple[float, Any]]" = OrderedDict()
        self._lock = threading.RLock()
        self._inflight_guard = threading.Lock()
        self._inflight: dict[str, threading.Lock] = {}
        self._stats = {
            "hits": 0,
            "misses": 0,
            "sets": 0,
            "evictions": 0,
            "expired": 0,
            "singleflight_loads": 0,
            "singleflight_waits": 0,
        }

    def _get_unlocked(self, key: str, now: float) -> tuple[bool, Any]:
        entry = self._entries.get(key)
        if entry is None:
            return False, None
        expires_at, value = entry
        if expires_at <= now:
            self._entries.pop(key, None)
            self._stats["expired"] += 1
            return False, None
        self._entries.move_to_end(key)
        return True, value

    def get(self, key: str) -> Any | None:
        with self._lock:
            found, value = self._get_unlocked(key, time.monotonic())
            if found:
                self._stats["hits"] += 1
                return value
            self._stats["misses"] += 1
            return None

    def set(self, key: str, value: Any, ttl: float | None = None) -> None:
        expires_at = time.monotonic() + (self._default_ttl if ttl is None else ttl)
        with self._lock:
            self._entries[key] = (expires_at, value)
            self._entries.move_to_end(key)
            self._stats["sets"] += 1
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
                self._stats["evictions"] += 1

    def delete(self, key: str) -> None:
        with self._lock:
            self._entries.pop(key, None)

    def _key_lock(self, key: str) -> threading.Lock:
        with self._inflight_guard:
            return self._inflight.setdefault(key, threading.Lock())

    def get_or_set(self, key: str, loader: Callable[[], Any], ttl: float | None = None) -> Any:
        """Cache-aside with per-key single-flight to avoid cache breakdown."""

        cached = self.get(key)
        if cached is not None:
            return cached
        key_lock = self._key_lock(key)
        if key_lock.locked():
            with self._lock:
                self._stats["singleflight_waits"] += 1
        with key_lock:
            cached = self.get(key)
            if cached is not None:
                return cached
            value = loader()
            if value is not None:
                self.set(key, value, ttl)
            with self._lock:
                self._stats["singleflight_loads"] += 1
            return value

    def stats(self) -> dict[str, Any]:
        with self._lock:
            payload = dict(self._stats)
            payload.update(
                {
                    "backend": self.backend_name,
                    "entries": len(self._entries),
                    "max_entries": self._max_entries,
                    "default_ttl": self._default_ttl,
                }
            )
            return payload


class RedisCache:
    """Redis-backed JSON cache with TTL and SETNX single-flight loading."""

    backend_name = "redis"

    def __init__(self, client: Any, *, namespace: str = "chatseu", default_ttl: float = 60.0) -> None:
        self._client = client
        self._namespace = namespace
        self._default_ttl = default_ttl
        self._stats_lock = threading.Lock()
        self._stats = {
            "hits": 0,
            "misses": 0,
            "sets": 0,
            "evictions": 0,
            "singleflight_loads": 0,
            "singleflight_waits": 0,
        }

    def _key(self, key: str) -> str:
        return f"{self._namespace}:cache:{key}"

    @staticmethod
    def _decode(raw: Any) -> Any:
        if raw is None:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(raw)

    def _bump(self, field: str) -> None:
        with self._stats_lock:
            self._stats[field] = self._stats.get(field, 0) + 1

    def get(self, key: str) -> Any | None:
        raw = self._client.get(self._key(key))
        if raw is None:
            self._bump("misses")
            return None
        self._bump("hits")
        try:
            return self._decode(raw)
        except (TypeError, ValueError):
            self._client.delete(self._key(key))
            return None

    def set(self, key: str, value: Any, ttl: float | None = None) -> None:
        ttl_seconds = max(1, int(self._default_ttl if ttl is None else ttl))
        payload = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        self._client.set(self._key(key), payload, ex=ttl_seconds)
        self._bump("sets")

    def delete(self, key: str) -> None:
        self._client.delete(self._key(key))

    def _release_lock(self, lock_key: str, token: str) -> None:
        script = (
            "if redis.call('get', KEYS[1]) == ARGV[1] then "
            "return redis.call('del', KEYS[1]) else return 0 end"
        )
        try:
            self._client.eval(script, 1, lock_key, token)
        except Exception:  # pragma: no cover - only when a client lacks EVAL
            if self._client.get(lock_key) == token:
                self._client.delete(lock_key)

    def get_or_set(self, key: str, loader: Callable[[], Any], ttl: float | None = None) -> Any:
        cached = self.get(key)
        if cached is not None:
            return cached
        lock_key = f"{self._key(key)}:lock"
        token = uuid.uuid4().hex
        acquired = bool(self._client.set(lock_key, token, nx=True, ex=10))
        if not acquired:
            self._bump("singleflight_waits")
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                time.sleep(0.03)
                cached = self.get(key)
                if cached is not None:
                    return cached
            value = loader()
            self.set(key, value, ttl)
            return value
        try:
            cached = self.get(key)
            if cached is not None:
                return cached
            value = loader()
            if value is not None:
                self.set(key, value, ttl)
            self._bump("singleflight_loads")
            return value
        finally:
            self._release_lock(lock_key, token)

    def stats(self) -> dict[str, Any]:
        with self._stats_lock:
            payload = dict(self._stats)
        payload.update({"backend": self.backend_name, "namespace": self._namespace})
        return payload


class LocalRateLimiter:
    """Per-key sliding-window limiter using monotonic request timestamps."""

    backend_name = "local-sliding-window"

    def __init__(self) -> None:
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, limit: int, window: float) -> RateLimitDecision:
        now = time.time()
        cutoff = now - window
        with self._lock:
            events = self._events.setdefault(key, deque())
            while events and events[0] <= cutoff:
                events.popleft()
            if len(events) >= limit:
                oldest = events[0]
                reset_at = oldest + window
                return RateLimitDecision(
                    allowed=False,
                    limit=limit,
                    remaining=0,
                    reset_at=reset_at,
                    retry_after=max(0.001, reset_at - now),
                )
            events.append(now)
            remaining = max(0, limit - len(events))
            reset_at = events[0] + window
            return RateLimitDecision(True, limit, remaining, reset_at)


REDIS_SLIDING_WINDOW_LUA = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]
redis.call('ZREMRANGEBYSCORE', key, 0, now - window)
local count = redis.call('ZCARD', key)
if count >= limit then
  local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
  local reset = now + window
  if oldest[2] then reset = tonumber(oldest[2]) + window end
  return {0, 0, reset, math.max(1, reset - now)}
end
redis.call('ZADD', key, now, member)
redis.call('PEXPIRE', key, window)
local reset = now + window
local first = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
if first[2] then reset = tonumber(first[2]) + window end
return {1, limit - count - 1, reset, reset - now}
"""


class RedisRateLimiter:
    """Atomic Redis ZSET sliding-window limiter (Lua keeps check+write atomic)."""

    backend_name = "redis-zset-sliding-window"

    def __init__(self, client: Any, *, namespace: str = "chatseu") -> None:
        self._client = client
        self._namespace = namespace

    def allow(self, key: str, limit: int, window: float) -> RateLimitDecision:
        now_ms = int(time.time() * 1000)
        window_ms = max(1, int(window * 1000))
        full_key = f"{self._namespace}:rl:{key}"
        member = f"{now_ms}:{uuid.uuid4().hex}"
        result = self._client.eval(
            REDIS_SLIDING_WINDOW_LUA,
            1,
            full_key,
            now_ms,
            window_ms,
            limit,
            member,
        )
        allowed, remaining, reset_ms, retry_ms = (int(float(item)) for item in result[:4])
        return RateLimitDecision(
            allowed=bool(allowed),
            limit=limit,
            remaining=max(0, remaining),
            reset_at=reset_ms / 1000.0,
            retry_after=(retry_ms / 1000.0) if not allowed else 0.0,
        )


@dataclass
class CacheLayer:
    cache: CacheBackend
    rate_limiter: RateLimiter
    backend: str
    fallback_reason: str = ""


def create_cache_layer(
    redis_url: str = "",
    *,
    namespace: str = "chatseu",
    max_entries: int = 256,
    default_ttl: float = 60.0,
) -> CacheLayer:
    """Create Redis-backed cache/limiter when reachable, else local fallback."""

    if redis_url:
        try:
            import redis  # type: ignore[import-not-found]

            client = redis.Redis.from_url(
                redis_url,
                socket_connect_timeout=1,
                socket_timeout=1,
                decode_responses=True,
            )
            client.ping()
            return CacheLayer(
                cache=RedisCache(client, namespace=namespace, default_ttl=default_ttl),
                rate_limiter=RedisRateLimiter(client, namespace=namespace),
                backend="redis",
            )
        except Exception as exc:  # noqa: BLE001 - fall back so the demo stays runnable
            reason = f"Redis 不可用，回退本地缓存/限流：{type(exc).__name__}: {exc}"
            return CacheLayer(
                cache=TTLCache(max_entries=max_entries, default_ttl=default_ttl),
                rate_limiter=LocalRateLimiter(),
                backend="local",
                fallback_reason=reason,
            )
    return CacheLayer(
        cache=TTLCache(max_entries=max_entries, default_ttl=default_ttl),
        rate_limiter=LocalRateLimiter(),
        backend="local",
    )
