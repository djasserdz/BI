"""Write invalid enrichment rows to quarantine (never to staging).

Fixed schema with explicit headers. Every quarantined record gets:
review_id, task, model_name, reason, raw_result, quarantined_at_utc
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger("enrich.quarantine")

# Fixed schema — every quarantined record has these exact columns
QUARANTINE_COLUMNS = [
    "review_id",
    "task",
    "model_name",
    "reason",
    "raw_result",
    "quarantined_at_utc",
]


class Quarantine:
    """Append invalid enrichment records to quarantine files with fixed schema."""

    def __init__(self, quarantine_dir: Path | str) -> None:
        self.dir = Path(quarantine_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.dir / "quarantined.jsonl"
        self.csv_path = self.dir / "quarantined.csv"
        self._csv_header_written = self.csv_path.exists() and self.csv_path.stat().st_size > 0

    def add(
        self,
        review_id: str,
        task: str,
        model_name: str,
        raw_result: Any,
        reason: str,
        source_row: dict[str, Any] | None = None,
    ) -> None:
        """Append a quarantined record with fixed schema."""
        record = {
            "review_id": review_id,
            "task": task,
            "model_name": model_name,
            "reason": reason,
            "raw_result": (
                json.dumps(raw_result, ensure_ascii=False, default=str)
                if raw_result is not None
                else None
            ),
            "quarantined_at_utc": datetime.now(timezone.utc).isoformat(),
        }

        # Append JSONL (one JSON object per line)
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # Append CSV with fixed header
        if not self._csv_header_written:
            self._write_csv_header()
            self._csv_header_written = True
        self._append_csv_row(record)

        logger.warning(
            "Quarantined review %s task %s: %s", review_id, task, reason
        )

    def _write_csv_header(self) -> None:
        with self.csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=QUARANTINE_COLUMNS)
            writer.writeheader()

    def _append_csv_row(self, record: dict[str, Any]) -> None:
        # Only write the fixed columns, ignore any extra keys
        row = {k: record.get(k) for k in QUARANTINE_COLUMNS}
        with self.csv_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=QUARANTINE_COLUMNS)
            writer.writerow(row)

    def count_jsonl(self) -> int:
        """Return number of quarantined records in JSONL file."""
        if not self.jsonl_path.exists():
            return 0
        with self.jsonl_path.open("r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())

    def count_csv(self) -> int:
        """Return number of quarantined records in CSV file (excluding header)."""
        if not self.csv_path.exists():
            return 0
        with self.csv_path.open("r", encoding="utf-8") as f:
            # Subtract 1 for the header row
            lines = sum(1 for line in f if line.strip())
            return max(0, lines - 1)

    def count(self) -> int:
        """Return number of quarantined records (uses JSONL as source of truth)."""
        return self.count_jsonl()
