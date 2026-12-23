"""SQLite WAL storage: sessions, messages, audit, idempotency, tasks, outbox."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


_SCHEMA = """
CREATE TABLE IF NOT EXISTS qa_sessions (
    session_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    title TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS qa_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    request_id TEXT,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    route TEXT,
    mode TEXT,
    model TEXT,
    latency_ms INTEGER,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_qa_messages_session ON qa_messages(session_id, id);

CREATE TABLE IF NOT EXISTS qa_tool_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    arguments_json TEXT NOT NULL,
    result_json TEXT,
    observation TEXT NOT NULL,
    ok INTEGER NOT NULL,
    latency_ms INTEGER,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_qa_tool_audit_request ON qa_tool_audit(request_id);
CREATE INDEX IF NOT EXISTS idx_qa_tool_audit_tool_time ON qa_tool_audit(tool_name, created_at);

CREATE TABLE IF NOT EXISTS qa_requests (
    request_id TEXT PRIMARY KEY,
    idempotency_key TEXT UNIQUE,
    fingerprint TEXT NOT NULL,
    user_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    message TEXT NOT NULL,
    route TEXT,
    mode TEXT,
    model TEXT,
    status TEXT NOT NULL,
    response_json TEXT,
    events_json TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_qa_requests_idem ON qa_requests(idempotency_key);
CREATE INDEX IF NOT EXISTS idx_qa_requests_expires ON qa_requests(expires_at);

CREATE TABLE IF NOT EXISTS qa_tasks (
    task_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    status TEXT NOT NULL,
    partial_answer TEXT NOT NULL DEFAULT '',
    events_json TEXT NOT NULL DEFAULT '[]',
    route TEXT,
    mode TEXT,
    model TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    heartbeat_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_qa_tasks_status ON qa_tasks(status, heartbeat_at);
CREATE INDEX IF NOT EXISTS idx_qa_tasks_request ON qa_tasks(request_id);

CREATE TABLE IF NOT EXISTS qa_outbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    created_at TEXT NOT NULL,
    published_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_qa_outbox_status ON qa_outbox(status, id);
"""


class SQLiteStore:
    """Small relational store with WAL, indexes, transactions and parameterized SQL."""

    def __init__(self, path: str | Path, *, stale_after: float = 300.0) -> None:
        self.path = str(path)
        self.stale_after = stale_after
        self._is_file = self.path not in {":memory:", ""} and not self.path.startswith("file::memory:")
        if self._is_file:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        self._local = threading.local()
        self._shared_conn: sqlite3.Connection | None = None if self._is_file else self._connect()
        self._schema_version = 1
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.path,
            timeout=5.0,
            check_same_thread=False,
            isolation_level=None,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA foreign_keys=ON")
        if self._is_file:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _conn(self) -> sqlite3.Connection:
        if self._shared_conn is not None:
            return self._shared_conn
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._connect()
            self._local.conn = conn
        return conn

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            conn = self._conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def _initialize(self) -> None:
        with self._write_lock:
            conn = self._conn()
            conn.executescript(_SCHEMA)

    def close(self) -> None:
        if self._shared_conn is not None:
            self._shared_conn.close()
            self._shared_conn = None
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    # ------------------------------------------------------------ Read helpers

    def _fetchone(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        if self._shared_conn is not None:
            with self._write_lock:
                row = self._shared_conn.execute(sql, params).fetchone()
                return dict(row) if row is not None else None
        row = self._conn().execute(sql, params).fetchone()
        return dict(row) if row is not None else None

    def _fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        if self._shared_conn is not None:
            with self._write_lock:
                return [dict(row) for row in self._shared_conn.execute(sql, params).fetchall()]
        return [dict(row) for row in self._conn().execute(sql, params).fetchall()]

    # ---------------------------------------------------------------- Sessions

    def _upsert_session(self, conn: sqlite3.Connection, session_id: str, user_id: str, message: str) -> None:
        now = utc_now()
        title = message.strip()[:40] or "新对话"
        conn.execute(
            "INSERT INTO qa_sessions(session_id, user_id, title, created_at, updated_at) "
            "VALUES(?, ?, ?, ?, ?) "
            "ON CONFLICT(session_id) DO UPDATE SET updated_at=excluded.updated_at",
            (session_id, user_id, title, now, now),
        )

    def _insert_message(
        self,
        conn: sqlite3.Connection,
        *,
        session_id: str,
        request_id: str | None,
        role: str,
        content: str,
        route: str | None = None,
        mode: str | None = None,
        model: str | None = None,
        latency_ms: int | None = None,
        created_at: str | None = None,
    ) -> int:
        cursor = conn.execute(
            "INSERT INTO qa_messages(session_id, request_id, role, content, route, mode, model, latency_ms, created_at) "
            "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (session_id, request_id, role, content, route, mode, model, latency_ms, created_at or utc_now()),
        )
        return int(cursor.lastrowid)

    def get_session(self, session_id: str, *, limit: int = 50) -> dict[str, Any] | None:
        session = self._fetchone("SELECT * FROM qa_sessions WHERE session_id = ?", (session_id,))
        if session is None:
            return None
        bounded = max(1, min(limit, 200))
        messages = self._fetchall(
            "SELECT id, request_id, role, content, route, mode, model, latency_ms, created_at "
            "FROM qa_messages WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, bounded),
        )
        messages.reverse()
        session["messages"] = messages
        return session

    def list_sessions(self, *, limit: int = 20) -> list[dict[str, Any]]:
        bounded = max(1, min(limit, 100))
        return self._fetchall(
            "SELECT s.session_id, s.user_id, s.title, s.created_at, s.updated_at, "
            "(SELECT COUNT(*) FROM qa_messages m WHERE m.session_id = s.session_id) AS message_count "
            "FROM qa_sessions s ORDER BY s.updated_at DESC LIMIT ?",
            (bounded,),
        )

    def count_messages(self, session_id: str) -> int:
        row = self._fetchone("SELECT COUNT(*) AS c FROM qa_messages WHERE session_id = ?", (session_id,))
        return int(row["c"]) if row else 0

    # ------------------------------------------------------------- Idempotency

    def acquire_request(
        self,
        *,
        request_id: str,
        idempotency_key: str | None,
        fingerprint: str,
        user_id: str,
        session_id: str,
        message: str,
        route: str | None,
        mode: str | None,
        model: str | None,
        task_id: str,
        ttl: float,
    ) -> tuple[str, dict[str, Any]]:
        """Reserve one request; returns (outcome, request_row).

        Outcomes: started, completed (replay), running (in flight), conflict.
        """

        now = time.time()
        now_text = utc_now()
        expires_at = now + ttl
        with self._write() as conn:
            conn.execute("DELETE FROM qa_requests WHERE expires_at < ?", (now,))
            existing: sqlite3.Row | None
            if idempotency_key:
                existing = conn.execute(
                    "SELECT * FROM qa_requests WHERE request_id = ? OR (idempotency_key IS NOT NULL AND idempotency_key = ?) LIMIT 1",
                    (request_id, idempotency_key),
                ).fetchone()
            else:
                existing = conn.execute(
                    "SELECT * FROM qa_requests WHERE request_id = ?",
                    (request_id,),
                ).fetchone()

            if existing is not None:
                row = dict(existing)
                if row["fingerprint"] != fingerprint:
                    return "conflict", row
                if row["status"] == "completed":
                    return "completed", row
                if row["status"] == "running":
                    return "running", row
                # failed/interrupted requests with the same fingerprint may be retried
                conn.execute(
                    "UPDATE qa_requests SET status='running', error=NULL, response_json=NULL, events_json=NULL, "
                    "updated_at=?, expires_at=? WHERE request_id=?",
                    (now_text, expires_at, row["request_id"]),
                )
                conn.execute(
                    "DELETE FROM qa_tasks WHERE request_id=? AND status IN ('running', 'interrupted', 'failed')",
                    (row["request_id"],),
                )
                conn.execute(
                    "INSERT INTO qa_tasks(task_id, request_id, session_id, status, partial_answer, events_json, "
                    "route, mode, model, created_at, updated_at, heartbeat_at) VALUES(?, ?, ?, 'running', '', '[]', ?, ?, ?, ?, ?, ?)",
                    (task_id, row["request_id"], session_id, route, mode, model, now_text, now_text, now),
                )
                refreshed = conn.execute("SELECT * FROM qa_requests WHERE request_id=?", (row["request_id"],)).fetchone()
                return "started", dict(refreshed) if refreshed is not None else row

            self._upsert_session(conn, session_id, user_id, message)
            conn.execute(
                "INSERT INTO qa_requests(request_id, idempotency_key, fingerprint, user_id, session_id, message, "
                "route, mode, model, status, created_at, updated_at, expires_at) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', ?, ?, ?)",
                (request_id, idempotency_key, fingerprint, user_id, session_id, message, route, mode, model, now_text, now_text, expires_at),
            )
            conn.execute(
                "INSERT INTO qa_tasks(task_id, request_id, session_id, status, partial_answer, events_json, "
                "route, mode, model, created_at, updated_at, heartbeat_at) VALUES(?, ?, ?, 'running', '', '[]', ?, ?, ?, ?, ?, ?)",
                (task_id, request_id, session_id, route, mode, model, now_text, now_text, now),
            )
            self._insert_message(
                conn,
                session_id=session_id,
                request_id=request_id,
                role="user",
                content=message,
                route=route,
                mode=mode,
                model=model,
                created_at=now_text,
            )
            row = conn.execute("SELECT * FROM qa_requests WHERE request_id = ?", (request_id,)).fetchone()
            return "started", dict(row) if row is not None else {}

    def get_request(self, request_id: str) -> dict[str, Any] | None:
        return self._fetchone(
            "SELECT * FROM qa_requests WHERE request_id = ? OR idempotency_key = ? ORDER BY created_at DESC LIMIT 1",
            (request_id, request_id),
        )

    # --------------------------------------------------------------- Tasks

    def checkpoint_task(self, task_id: str, *, partial_answer: str, events: list[dict[str, Any]]) -> None:
        with self._write() as conn:
            conn.execute(
                "UPDATE qa_tasks SET partial_answer=?, events_json=?, updated_at=?, heartbeat_at=? "
                "WHERE task_id=? AND status='running'",
                (partial_answer, _json(events), utc_now(), time.time(), task_id),
            )

    def complete_task(
        self,
        task_id: str,
        *,
        partial_answer: str,
        events: list[dict[str, Any]],
    ) -> None:
        with self._write() as conn:
            conn.execute(
                "UPDATE qa_tasks SET status='completed', partial_answer=?, events_json=?, error=NULL, "
                "updated_at=?, heartbeat_at=? WHERE task_id=?",
                (partial_answer, _json(events), utc_now(), time.time(), task_id),
            )

    def fail_task(self, task_id: str, *, error: str, partial_answer: str, events: list[dict[str, Any]]) -> None:
        with self._write() as conn:
            conn.execute(
                "UPDATE qa_tasks SET status='failed', error=?, partial_answer=?, events_json=?, "
                "updated_at=?, heartbeat_at=? WHERE task_id=?",
                (error[:500], partial_answer, _json(events), utc_now(), time.time(), task_id),
            )

    def interrupt_task(self, task_id: str, *, partial_answer: str, events: list[dict[str, Any]]) -> None:
        with self._write() as conn:
            conn.execute(
                "UPDATE qa_tasks SET status='interrupted', error='client_disconnected', partial_answer=?, "
                "events_json=?, updated_at=?, heartbeat_at=? WHERE task_id=? AND status='running'",
                (partial_answer, _json(events), utc_now(), time.time(), task_id),
            )

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        return self._fetchone("SELECT * FROM qa_tasks WHERE task_id = ?", (task_id,))

    def list_tasks(self, *, limit: int = 20, status: str | None = None) -> list[dict[str, Any]]:
        bounded = max(1, min(limit, 100))
        if status:
            rows = self._fetchall(
                "SELECT task_id, request_id, session_id, status, route, mode, model, error, created_at, updated_at "
                "FROM qa_tasks WHERE status=? ORDER BY updated_at DESC LIMIT ?",
                (status, bounded),
            )
        else:
            rows = self._fetchall(
                "SELECT task_id, request_id, session_id, status, route, mode, model, error, created_at, updated_at "
                "FROM qa_tasks ORDER BY updated_at DESC LIMIT ?",
                (bounded,),
            )
        return rows

    def recover_stale_tasks(self, *, stale_after: float | None = None) -> list[dict[str, Any]]:
        cutoff = time.time() - (self.stale_after if stale_after is None else stale_after)
        with self._write() as conn:
            rows = conn.execute(
                "SELECT task_id, request_id, session_id, partial_answer, error FROM qa_tasks "
                "WHERE status='running' AND heartbeat_at <= ?",
                (cutoff,),
            ).fetchall()
            recovered = [dict(row) for row in rows]
            for item in recovered:
                conn.execute(
                    "UPDATE qa_tasks SET status='interrupted', error='recovered_after_restart', updated_at=?, heartbeat_at=? "
                    "WHERE task_id=? AND status='running'",
                    (utc_now(), time.time(), item["task_id"]),
                )
                conn.execute(
                    "UPDATE qa_requests SET status='interrupted', error='recovered_after_restart', updated_at=? "
                    "WHERE request_id=? AND status='running'",
                    (utc_now(), item["request_id"]),
                )
            return recovered

    # -------------------------------------------------------------- Completion

    def _insert_tool_audits(
        self,
        conn: sqlite3.Connection,
        *,
        request_id: str,
        session_id: str,
        user_id: str,
        tool_events: list[dict[str, Any]],
    ) -> None:
        now_text = utc_now()
        for tool in tool_events:
            result_payload = {
                "data": tool.get("data"),
                "error_code": tool.get("error_code"),
                "message": tool.get("message"),
                "provenance": tool.get("provenance"),
            }
            conn.execute(
                "INSERT INTO qa_tool_audit(request_id, session_id, user_id, tool_name, arguments_json, result_json, "
                "observation, ok, latency_ms, created_at) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    request_id,
                    session_id,
                    user_id,
                    str(tool.get("name", "unknown")),
                    _json(tool.get("arguments", {})),
                    _json(result_payload),
                    str(tool.get("observation", "error")),
                    1 if tool.get("ok") else 0,
                    tool.get("latency_ms"),
                    now_text,
                ),
            )

    def _enqueue_outbox(self, conn: sqlite3.Connection, event_type: str, payload: dict[str, Any]) -> int:
        cursor = conn.execute(
            "INSERT INTO qa_outbox(event_type, payload_json, status, created_at) VALUES(?, ?, 'pending', ?)",
            (event_type, _json(payload), utc_now()),
        )
        return int(cursor.lastrowid)

    def save_completion(
        self,
        *,
        request_id: str,
        task_id: str,
        session_id: str,
        user_id: str,
        response: dict[str, Any],
        events: list[dict[str, Any]],
        latency_ms: int,
        ttl: float,
    ) -> None:
        now_text = utc_now()
        with self._write() as conn:
            answer = str(response.get("answer", ""))
            route = response.get("route")
            mode = response.get("mode")
            model = response.get("model")
            conn.execute(
                "UPDATE qa_requests SET status='completed', response_json=?, events_json=?, route=?, mode=?, model=?, "
                "error=NULL, updated_at=?, expires_at=? WHERE request_id=?",
                (_json(response), _json(events), route, mode, model, now_text, time.time() + ttl, request_id),
            )
            conn.execute(
                "UPDATE qa_tasks SET status='completed', partial_answer=?, events_json=?, error=NULL, "
                "updated_at=?, heartbeat_at=? WHERE task_id=?",
                (answer, _json(events), now_text, time.time(), task_id),
            )
            self._insert_message(
                conn,
                session_id=session_id,
                request_id=request_id,
                role="assistant",
                content=answer,
                route=route,
                mode=mode,
                model=model,
                latency_ms=latency_ms,
                created_at=now_text,
            )
            self._insert_tool_audits(
                conn,
                request_id=request_id,
                session_id=session_id,
                user_id=user_id,
                tool_events=[event for event in events if event.get("type") == "tool"],
            )
            self._enqueue_outbox(
                conn,
                "chat.completed",
                {
                    "request_id": request_id,
                    "task_id": task_id,
                    "session_id": session_id,
                    "user_id": user_id,
                    "route": route,
                    "mode": mode,
                    "model": model,
                    "status": response.get("status"),
                    "latency_ms": latency_ms,
                    "citations": len(response.get("citations") or []),
                    "tool_calls": len(response.get("tool_trace") or []),
                    "answer_chars": len(answer),
                },
            )

    def save_failure(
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
        now_text = utc_now()
        with self._write() as conn:
            conn.execute(
                "UPDATE qa_requests SET status='failed', error=?, events_json=?, updated_at=? WHERE request_id=?",
                (error[:500], _json(events), now_text, request_id),
            )
            conn.execute(
                "UPDATE qa_tasks SET status='failed', error=?, partial_answer=?, events_json=?, "
                "updated_at=?, heartbeat_at=? WHERE task_id=?",
                (error[:500], partial_answer, _json(events), now_text, time.time(), task_id),
            )
            self._enqueue_outbox(
                conn,
                "chat.failed",
                {"request_id": request_id, "session_id": session_id, "user_id": user_id, "error": error[:200], "latency_ms": latency_ms},
            )

    def save_interrupt(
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
        now_text = utc_now()
        with self._write() as conn:
            conn.execute(
                "UPDATE qa_requests SET status='interrupted', error='client_disconnected', events_json=?, updated_at=? "
                "WHERE request_id=? AND status='running'",
                (_json(events), now_text, request_id),
            )
            conn.execute(
                "UPDATE qa_tasks SET status='interrupted', error='client_disconnected', partial_answer=?, events_json=?, "
                "updated_at=?, heartbeat_at=? WHERE task_id=? AND status='running'",
                (partial_answer, _json(events), now_text, time.time(), task_id),
            )
            self._enqueue_outbox(
                conn,
                "chat.interrupted",
                {
                    "request_id": request_id,
                    "session_id": session_id,
                    "user_id": user_id,
                    "latency_ms": latency_ms,
                    "answer_chars": len(partial_answer),
                },
            )

    # ------------------------------------------------------------------ Audit

    def query_audit(
        self,
        *,
        limit: int = 20,
        tool: str | None = None,
        request_id: str | None = None,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        bounded = max(1, min(limit, 100))
        clauses: list[str] = []
        params: list[Any] = []
        if tool:
            clauses.append("tool_name = ?")
            params.append(tool)
        if request_id:
            clauses.append("request_id = ?")
            params.append(request_id)
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = (
            "SELECT id, request_id, session_id, user_id, tool_name, arguments_json, result_json, "
            "observation, ok, latency_ms, created_at FROM qa_tool_audit"
            + where
            + " ORDER BY id DESC LIMIT ?"
        )
        params.append(bounded)
        rows = self._fetchall(sql, tuple(params))
        for row in rows:
            try:
                row["arguments"] = json.loads(row.pop("arguments_json"))
            except (TypeError, ValueError):
                row["arguments"] = row.pop("arguments_json")
            try:
                row["result"] = json.loads(row.pop("result_json")) if row["result_json"] else None
            except (TypeError, ValueError):
                row["result"] = row.get("result_json")
            row.pop("result_json", None)
            row["ok"] = bool(row["ok"])
        return rows

    # ------------------------------------------------------------ Outbox / MQ

    def outbox_pending(self, *, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._fetchall(
            "SELECT id, event_type, payload_json, attempts, created_at FROM qa_outbox "
            "WHERE status='pending' ORDER BY id ASC LIMIT ?",
            (max(1, min(limit, 200)),),
        )
        for row in rows:
            try:
                row["payload"] = json.loads(row.pop("payload_json"))
            except (TypeError, ValueError):
                row["payload"] = {"raw": row.pop("payload_json")}
        return rows

    def outbox_mark_published(self, event_id: int) -> None:
        with self._write() as conn:
            conn.execute(
                "UPDATE qa_outbox SET status='published', published_at=?, attempts=attempts+1, last_error=NULL WHERE id=?",
                (utc_now(), event_id),
            )

    def outbox_mark_failed(self, event_id: int, error: str) -> None:
        with self._write() as conn:
            conn.execute(
                "UPDATE qa_outbox SET attempts=attempts+1, last_error=? WHERE id=?",
                (error[:300], event_id),
            )

    # ------------------------------------------------------------------ Stats

    def table_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for table in ("qa_sessions", "qa_messages", "qa_tool_audit", "qa_requests", "qa_tasks", "qa_outbox"):
            row = self._fetchone(f"SELECT COUNT(*) AS c FROM {table}")
            counts[table] = int(row["c"]) if row else 0
        return counts

    def stats(self) -> dict[str, Any]:
        conn = self._conn()
        journal = conn.execute("PRAGMA journal_mode").fetchone()
        size_bytes = os.path.getsize(self.path) if self._is_file and os.path.exists(self.path) else 0
        pending = self._fetchone("SELECT COUNT(*) AS c FROM qa_outbox WHERE status='pending'")
        tasks = self._fetchall("SELECT status, COUNT(*) AS c FROM qa_tasks GROUP BY status")
        return {
            "driver": "sqlite",
            "path": self.path,
            "journal_mode": str(journal[0]).lower() if journal else "unknown",
            "size_bytes": size_bytes,
            "tables": self.table_counts(),
            "pending_outbox": int(pending["c"]) if pending else 0,
            "tasks_by_status": {str(row["status"]): int(row["c"]) for row in tasks},
        }
