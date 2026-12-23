"""Backend service combining storage, cache, idempotency and outbox dispatch."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TYPE_CHECKING

from chatseu.demo.infra.cache import CacheLayer, RateLimitDecision, create_cache_layer
from chatseu.demo.infra.storage import SQLiteStore, utc_now

if TYPE_CHECKING:  # pragma: no cover
    from chatseu.demo.engine import DemoConfig

LOGGER = logging.getLogger("chatseu.demo.backend")


@dataclass(frozen=True)
class BackendSettings:
    state_db: str = ":memory:"
    redis_url: str = ""
    cache_ttl: float = 60.0
    cache_max_entries: int = 256
    rate_limit_limit: int = 30
    rate_limit_window: float = 60.0
    max_concurrent: int = 8
    idempotency_ttl: float = 300.0
    stale_after: float = 300.0
    outbox_poll_interval: float = 1.0
    checkpoint_interval_events: int = 8

    @classmethod
    def from_config(cls, config: "DemoConfig") -> "BackendSettings":
        return cls(
            state_db=config.state_db or ":memory:",
            redis_url=config.redis_url,
            cache_ttl=config.cache_ttl,
            cache_max_entries=config.cache_max_entries,
            rate_limit_limit=config.rate_limit_limit,
            rate_limit_window=config.rate_limit_window,
            max_concurrent=config.max_concurrent,
            idempotency_ttl=config.idempotency_ttl,
            stale_after=config.stale_after,
            outbox_poll_interval=config.outbox_poll_interval,
            checkpoint_interval_events=config.checkpoint_interval_events,
        )


@dataclass
class BeginResult:
    outcome: str  # started | replay | in_flight | conflict
    request_id: str
    task_id: str
    session_id: str
    request: dict[str, Any] | None = None
    response: dict[str, Any] | None = None
    events: list[dict[str, Any]] | None = None
    detail: str = ""


class KafkaOutboxPublisher:
    """Optional Kafka publisher used when the ``kafka`` package and brokers exist."""

    def __init__(self, bootstrap_servers: str, topic: str = "chatseu.events") -> None:
        from kafka import KafkaProducer  # type: ignore[import-not-found]

        self.topic = topic
        self._producer = KafkaProducer(
            bootstrap_servers=[item.strip() for item in bootstrap_servers.split(",") if item.strip()],
            value_serializer=lambda value: json.dumps(value, ensure_ascii=False).encode("utf-8"),
            request_timeout_ms=3000,
            max_block_ms=3000,
        )

    def __call__(self, event: dict[str, Any]) -> None:
        self._producer.send(self.topic, event)
        self._producer.flush(timeout=3)


def build_outbox_publisher() -> tuple[Callable[[dict[str, Any]], None] | None, str]:
    """Return an optional Kafka publisher when configured, else local logging."""

    bootstrap = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "").strip()
    if not bootstrap:
        return None, "local-log-outbox（Kafka 未配置）"
    topic = os.environ.get("KAFKA_TOPIC", "chatseu.events").strip() or "chatseu.events"
    try:
        publisher = KafkaOutboxPublisher(bootstrap, topic)
        return publisher, f"kafka:{topic}"
    except Exception as exc:  # noqa: BLE001 - optional dependency must not break demo
        LOGGER.warning("Kafka publisher unavailable, falling back to local outbox: %s", exc)
        return None, f"local-log-outbox（Kafka 不可用：{type(exc).__name__}）"


class BackendService:
    """Facade used by FastAPI for idempotency, limits, cache, persistence and recovery."""

    def __init__(
        self,
        settings: BackendSettings | None = None,
        *,
        store: SQLiteStore | None = None,
        cache_layer: CacheLayer | None = None,
        outbox_publisher: Callable[[dict[str, Any]], None] | None = None,
        outbox_publisher_name: str = "local-log-outbox",
    ) -> None:
        self.settings = settings or BackendSettings()
        self.store = store or SQLiteStore(self.settings.state_db, stale_after=self.settings.stale_after)
        self.cache_layer = cache_layer or create_cache_layer(
            self.settings.redis_url,
            max_entries=self.settings.cache_max_entries,
            default_ttl=self.settings.cache_ttl,
        )
        self.cache = self.cache_layer.cache
        self.rate_limiter = self.cache_layer.rate_limiter
        self._outbox_publisher = outbox_publisher
        self._outbox_publisher_name = outbox_publisher_name
        self._semaphore = threading.BoundedSemaphore(self.settings.max_concurrent)
        self._active_lock = threading.Lock()
        self._active_streams = 0
        self._stop_event = threading.Event()
        self._outbox_thread: threading.Thread | None = None
        self._last_recovery: list[dict[str, Any]] = []
        self._started = False

    # ------------------------------------------------------------- Lifecycle

    def recover_on_startup(self) -> list[dict[str, Any]]:
        """Mark orphaned ``running`` tasks from a previous process as interrupted."""

        recovered = self.store.recover_stale_tasks(stale_after=0.0)
        self._last_recovery = recovered
        if recovered:
            LOGGER.warning("recovered %d stale ChatSEU tasks", len(recovered))
        return recovered

    def start_background(self) -> None:
        if self._started:
            return
        self._started = True
        self.recover_on_startup()
        self._stop_event.clear()
        self._outbox_thread = threading.Thread(
            target=self._outbox_loop,
            name="chatseu-outbox-dispatcher",
            daemon=True,
        )
        self._outbox_thread.start()

    def stop_background(self) -> None:
        self._started = False
        self._stop_event.set()
        if self._outbox_thread is not None:
            self._outbox_thread.join(timeout=2.0)
            self._outbox_thread = None

    def _outbox_loop(self) -> None:
        interval = max(0.1, self.settings.outbox_poll_interval)
        while not self._stop_event.wait(interval):
            try:
                self.dispatch_outbox_once()
            except Exception:  # noqa: BLE001 - background loop must survive
                LOGGER.exception("outbox dispatch loop failed")

    def set_outbox_publisher(self, publisher: Callable[[dict[str, Any]], None] | None, name: str) -> None:
        self._outbox_publisher = publisher
        self._outbox_publisher_name = name

    def close(self) -> None:
        self.stop_background()
        self.store.close()

    # ------------------------------------------------------------- Idempotency

    @staticmethod
    def normalize_message(message: str) -> str:
        return " ".join(message.strip().lower().split())

    @classmethod
    def fingerprint(
        cls,
        *,
        user_id: str,
        session_id: str,
        intent: str,
        message: str,
        core_params: dict[str, Any] | None = None,
    ) -> str:
        """MD5(user_id + session_id + intent + core params + normalized message)."""

        params = json.dumps(core_params or {}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        raw = f"{user_id}|{session_id}|{intent}|{params}|{cls.normalize_message(message)}"
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    def begin_request(
        self,
        *,
        request_id: str,
        idempotency_key: str | None,
        fingerprint: str,
        user_id: str,
        session_id: str,
        message: str,
        route: str,
        mode: str,
        model: str,
    ) -> BeginResult:
        task_id = uuid.uuid4().hex
        outcome, row = self.store.acquire_request(
            request_id=request_id,
            idempotency_key=idempotency_key,
            fingerprint=fingerprint,
            user_id=user_id,
            session_id=session_id,
            message=message,
            route=route,
            mode=mode,
            model=model,
            task_id=task_id,
            ttl=self.settings.idempotency_ttl,
        )
        actual_request_id = str(row.get("request_id", request_id)) if row else request_id
        if outcome == "completed":
            response = self._loads(row.get("response_json"))
            events = self._loads(row.get("events_json")) or []
            return BeginResult(
                outcome="replay",
                request_id=actual_request_id,
                task_id=self._find_task_id(actual_request_id),
                session_id=session_id,
                request=row,
                response=response,
                events=events,
                detail="该请求已完成，返回幂等重放结果。",
            )
        if outcome == "running":
            return BeginResult(
                outcome="in_flight",
                request_id=actual_request_id,
                task_id=self._find_task_id(actual_request_id),
                session_id=session_id,
                request=row,
                detail="相同请求正在处理中，请勿重复提交。",
            )
        if outcome == "conflict":
            return BeginResult(
                outcome="conflict",
                request_id=actual_request_id,
                task_id="",
                session_id=session_id,
                request=row,
                detail="幂等键已被不同请求内容占用，请更换 Idempotency-Key。",
            )
        return BeginResult(outcome="started", request_id=actual_request_id, task_id=task_id, session_id=session_id, request=row)

    @staticmethod
    def _loads(raw: Any) -> Any:
        if raw is None:
            return None
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8")
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            return None

    def _find_task_id(self, request_id: str) -> str:
        tasks = self.store._fetchall(  # noqa: SLF001 - small store helper
            "SELECT task_id FROM qa_tasks WHERE request_id = ? ORDER BY created_at DESC LIMIT 1",
            (request_id,),
        )
        return str(tasks[0]["task_id"]) if tasks else ""

    # ------------------------------------------------------------ Rate / conc.

    def check_rate_limit(self, client_key: str, *, scope: str = "chat") -> RateLimitDecision:
        return self.rate_limiter.allow(f"{scope}:{client_key}", self.settings.rate_limit_limit, self.settings.rate_limit_window)

    def try_acquire_slot(self) -> bool:
        if not self._semaphore.acquire(blocking=False):
            return False
        with self._active_lock:
            self._active_streams += 1
        return True

    def release_slot(self) -> None:
        with self._active_lock:
            if self._active_streams > 0:
                self._active_streams -= 1
        try:
            self._semaphore.release()
        except ValueError:  # pragma: no cover - defensive
            pass

    # ----------------------------------------------------------- Task lifecycle

    def checkpoint_stream(self, task_id: str, *, partial_answer: str, events: list[dict[str, Any]]) -> None:
        self.store.checkpoint_task(task_id, partial_answer=partial_answer, events=events)

    def complete_stream(
        self,
        *,
        request_id: str,
        task_id: str,
        session_id: str,
        user_id: str,
        response: dict[str, Any],
        events: list[dict[str, Any]],
        latency_ms: int,
    ) -> None:
        self.store.save_completion(
            request_id=request_id,
            task_id=task_id,
            session_id=session_id,
            user_id=user_id,
            response=response,
            events=events,
            latency_ms=latency_ms,
            ttl=self.settings.idempotency_ttl,
        )

    def fail_stream(
        self,
        *,
        request_id: str,
        task_id: str,
        session_id: str,
        user_id: str,
        error: str,
        partial_answer: str,
        events: list[dict[str, Any]],
        latency_ms: int,
    ) -> None:
        self.store.save_failure(
            request_id=request_id,
            task_id=task_id,
            session_id=session_id,
            user_id=user_id,
            error=error,
            partial_answer=partial_answer,
            events=events,
            latency_ms=latency_ms,
        )

    def interrupt_stream(
        self,
        *,
        request_id: str,
        task_id: str,
        session_id: str,
        user_id: str,
        partial_answer: str,
        events: list[dict[str, Any]],
        latency_ms: int,
    ) -> None:
        self.store.save_interrupt(
            request_id=request_id,
            task_id=task_id,
            session_id=session_id,
            user_id=user_id,
            partial_answer=partial_answer,
            events=events,
            latency_ms=latency_ms,
        )

    # -------------------------------------------------------------- Outbox / MQ

    def dispatch_outbox_once(self, *, limit: int = 50) -> int:
        events = self.store.outbox_pending(limit=limit)
        dispatched = 0
        for event in events:
            envelope = {
                "id": event["id"],
                "type": event["event_type"],
                "created_at": event["created_at"],
                "payload": event["payload"],
            }
            try:
                if self._outbox_publisher is not None:
                    self._outbox_publisher(envelope)
                else:
                    LOGGER.info("outbox event %s %s", envelope["id"], envelope["type"])
                self.store.outbox_mark_published(int(event["id"]))
                dispatched += 1
            except Exception as exc:  # noqa: BLE001 - retry later
                self.store.outbox_mark_failed(int(event["id"]), f"{type(exc).__name__}: {exc}")
        return dispatched

    # --------------------------------------------------------------- Queries

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        task = self.store.get_task(task_id)
        if task is None:
            return None
        task["events"] = self._loads(task.get("events_json")) or []
        task["event_count"] = len(task["events"])
        task.pop("events_json", None)
        return task

    def audit(self, **filters: Any) -> list[dict[str, Any]]:
        return self.store.query_audit(**filters)

    def stats(self) -> dict[str, Any]:
        with self._active_lock:
            active = self._active_streams
        return {
            "storage": self.store.stats(),
            "cache": self.cache.stats(),
            "rate_limit": {
                "backend": self.rate_limiter.backend_name,
                "limit": self.settings.rate_limit_limit,
                "window_seconds": self.settings.rate_limit_window,
                "algorithm": "sliding-window",
            },
            "idempotency": {
                "algorithm": "md5",
                "ttl_seconds": self.settings.idempotency_ttl,
                "fields": ["user_id", "session_id", "intent", "core_params", "normalized_message"],
            },
            "concurrency": {
                "max_concurrent": self.settings.max_concurrent,
                "active_streams": active,
            },
            "cache_backend": self.cache_layer.backend,
            "cache_fallback_reason": self.cache_layer.fallback_reason,
            "outbox": {
                "backend": "sqlite-transactional-outbox",
                "publisher": self._outbox_publisher_name,
                "pending": self.store.stats()["pending_outbox"],
                "checkpoint_interval_events": self.settings.checkpoint_interval_events,
            },
            "recovered_on_startup": len(self._last_recovery),
            "time": utc_now(),
        }


def default_state_path(project_root: Path, override: str = "") -> str:
    raw = (override or os.environ.get("CHATSEU_STATE_DB", "")).strip()
    if not raw:
        raw = str(project_root / "data" / "demo_state.sqlite3")
    path = Path(raw)
    if not path.is_absolute():
        path = project_root / path
    return str(path)
