"""Lightweight backend infrastructure for the ChatSEU demo.

Modules:
- ``cache``: TTL+LRU cache, single-flight anti-breakdown, sliding-window limiter,
  and optional Redis adapters.
- ``storage``: SQLite WAL relational store, tool audit table, request
  idempotency table, task checkpoints and transactional outbox.
- ``service``: wiring, idempotency fingerprints, task lifecycle and outbox
  dispatch used by the FastAPI layer.
"""
