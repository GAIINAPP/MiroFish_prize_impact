"""Zero-Zep persistent temporal graph & prediction cache (SQLite default, optional Postgres)."""
from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import time
from typing import Any, Dict, List, Optional

from .config import settings


class LocalStore:
    """Zero-setup SQLite store for entities, temporal edges, and cached predictions."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path = db_path or settings.sqlite_store_path
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        self._init_db()

    @contextlib.contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS entities (
                    entity_id   TEXT PRIMARY KEY,
                    entity_type TEXT NOT NULL,
                    name        TEXT NOT NULL,
                    summary     TEXT NOT NULL DEFAULT '',
                    attributes  TEXT NOT NULL DEFAULT '{}',
                    updated_at  REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS edges (
                    edge_id     TEXT PRIMARY KEY,
                    source_id   TEXT NOT NULL,
                    target_id   TEXT NOT NULL,
                    edge_type   TEXT NOT NULL,
                    fact        TEXT NOT NULL DEFAULT '',
                    weight      REAL NOT NULL DEFAULT 1.0,
                    valid_from  TEXT,
                    valid_to    TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(source_id);
                CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(target_id);
                CREATE TABLE IF NOT EXISTS prediction_cache (
                    cache_key    TEXT PRIMARY KEY,
                    symbol       TEXT NOT NULL,
                    horizon_days INTEGER NOT NULL,
                    as_of_date   TEXT NOT NULL,
                    payload      TEXT NOT NULL,
                    created_at   REAL NOT NULL
                );
                """
            )

    def save_graph(self, nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]]) -> None:
        now = time.time()
        with self._conn() as conn:
            for n in nodes:
                conn.execute(
                    """
                    INSERT INTO entities (entity_id, entity_type, name, summary, attributes, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(entity_id) DO UPDATE SET
                        name=excluded.name, summary=excluded.summary,
                        attributes=excluded.attributes, updated_at=excluded.updated_at
                    """,
                    (
                        n["uuid"],
                        (n.get("labels") or ["Entity"])[0],
                        n["name"],
                        n.get("summary", ""),
                        json.dumps(n.get("attributes", {})),
                        now,
                    ),
                )
            for e in edges:
                conn.execute(
                    """
                    INSERT INTO edges (edge_id, source_id, target_id, edge_type, fact, weight, valid_from, valid_to)
                    VALUES (?, ?, ?, ?, ?, ?, ?, NULL)
                    ON CONFLICT(edge_id) DO UPDATE SET
                        fact=excluded.fact, weight=excluded.weight, valid_from=excluded.valid_from
                    """,
                    (
                        e["uuid"],
                        e["source_node_uuid"],
                        e["target_node_uuid"],
                        e.get("name", "RELATED_TO"),
                        e.get("fact", ""),
                        float(e.get("weight", 1.0)),
                        e.get("valid_at"),
                    ),
                )

    def get_cached(self, cache_key: str) -> Optional[Dict[str, Any]]:
        cutoff = time.time() - settings.cache_ttl_seconds
        with self._conn() as conn:
            row = conn.execute(
                "SELECT payload FROM prediction_cache WHERE cache_key=? AND created_at>=? LIMIT 1",
                (cache_key, cutoff),
            ).fetchone()
        return json.loads(row["payload"]) if row else None

    def set_cached(self, cache_key: str, symbol: str, horizon_days: int, as_of_date: str, payload: Dict[str, Any]) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO prediction_cache (cache_key, symbol, horizon_days, as_of_date, payload, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    payload=excluded.payload, created_at=excluded.created_at
                """,
                (cache_key, symbol, int(horizon_days), as_of_date, json.dumps(payload), time.time()),
            )

    def stats(self) -> Dict[str, int]:
        with self._conn() as conn:
            e = conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
            g = conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
            c = conn.execute("SELECT COUNT(*) FROM prediction_cache").fetchone()[0]
        return {"entities": int(e), "edges": int(g), "cached_predictions": int(c)}

