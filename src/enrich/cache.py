"""Persistent SQLite cache keyed by (review_id, task, model_name, text_hash).

Cache statuses:
  A1 - cached result exists, skip entirely
  A2 - cached result valid, reuse without API call
  A3 - not cached or text hash changed (needs enrichment)

Thread-safe: all write operations are serialized with a threading.Lock.
Connections are opened per-operation with timeout=30.0, WAL journal mode,
synchronous=NORMAL, and busy_timeout=30000 to survive btrfs disk I/O errors.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger("enrich.cache")


def _text_hash(text: str | None) -> str:
    """Stable SHA-256 hash of review text for change detection."""
    if text is None:
        text = ""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EnrichCache:
    """SQLite-backed persistent cache for enrichment results."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        """Create a connection with timeout, WAL mode, and synchronous=NORMAL.

        All connections are short-lived (opened per operation, closed immediately)
        to avoid sharing connections across threads and to survive btrfs WAL
        issues on containerized/virtualized filesystems.
        """
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS enrich_cache (
                    review_id TEXT NOT NULL,
                    task TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    text_hash TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'valid',
                    created_at TEXT NOT NULL,
                    prompt_version TEXT NOT NULL DEFAULT 'v1',
                    PRIMARY KEY (review_id, task, model_name, text_hash, prompt_version)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cache_lookup "
                "ON enrich_cache(review_id, task, model_name, text_hash, prompt_version)"
            )
            # Migrate old cache entries: set prompt_version to 'v1' where null
            try:
                conn.execute(
                    "UPDATE enrich_cache SET prompt_version = 'v1' WHERE prompt_version IS NULL"
                )
            except sqlite3.OperationalError:
                pass  # Column may not exist yet in very old DBs
            conn.commit()

    def lookup(
        self,
        review_id: str,
        task: str,
        model_name: str,
        text: str | None,
        prompt_version: str = "v1",
    ) -> tuple[str, dict[str, Any] | None]:
        """Look up a cached result.

        Returns (status, result):
          - ("A1", None) if cached and valid (skip entirely)
          - ("A2", result_dict) if cached valid (reuse)
          - ("A3", None) if not cached or text hash changed (needs enrichment)
        """
        h = _text_hash(text)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT result_json, status FROM enrich_cache
                WHERE review_id = ? AND task = ? AND model_name = ?
                  AND text_hash = ? AND prompt_version = ?
                """,
                (review_id, task, model_name, h, prompt_version),
            ).fetchone()

        if row is None:
            return "A3", None
        result_json, status = row
        if status != "valid":
            return "A3", None
        try:
            result = json.loads(result_json)
        except json.JSONDecodeError:
            return "A3", None
        return "A2", result

    def store(
        self,
        review_id: str,
        task: str,
        model_name: str,
        text: str | None,
        result: dict[str, Any],
        status: str = "valid",
        prompt_version: str = "v1",
    ) -> None:
        """Store a single enrichment result in the cache.

        Only stores validated `ok` results. Never stores fallback/error/quarantined rows.
        Serialized with self._lock to avoid concurrent write conflicts on btrfs.
        """
        if status != "valid":
            logger.warning(
                "Refusing to cache non-valid status=%s for review=%s task=%s",
                status, review_id, task,
            )
            return
        self.store_batch([(review_id, task, model_name, text, result, status, prompt_version)])

    def store_batch(
        self,
        records: list[tuple[str, str, str, str | None, dict[str, Any], str, str]],
    ) -> None:
        """Store multiple enrichment results in a single transaction.

        Each record is a tuple of:
          (review_id, task, model_name, text, result_dict, status, prompt_version)

        Only records with status="valid" are stored. All inserts happen inside
        one transaction via executemany to minimize fsync pressure on btrfs.
        """
        valid_records = []
        now = datetime.now(timezone.utc).isoformat()
        for review_id, task, model_name, text, result, status, prompt_version in records:
            if status != "valid":
                logger.warning(
                    "Refusing to cache non-valid status=%s for review=%s task=%s",
                    status, review_id, task,
                )
                continue
            h = _text_hash(text)
            valid_records.append((
                review_id, task, model_name, h,
                json.dumps(result, ensure_ascii=False),
                status, now, prompt_version,
            ))

        if not valid_records:
            return

        with self._lock:
            with self._connect() as conn:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO enrich_cache
                    (review_id, task, model_name, text_hash, result_json, status, created_at, prompt_version)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    valid_records,
                )
                conn.commit()

    def count_cached(self) -> int:
        """Return total number of cached entries."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM enrich_cache").fetchone()
            return row[0] if row else 0
