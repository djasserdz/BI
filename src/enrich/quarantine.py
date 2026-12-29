"""Write invalid enrichment rows to quarantine (never to staging)."""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger("enrich.quarantine")


class Quarantine:
    """Append invalid enrichment records to a quarantine file."""

    def __init__(self, quarantine_dir: Path | str) -> None:
        self.dir = Path(quarantine_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.dir / "quarantined.jsonl"
        self.csv_path = self.dir / "quarantined.csv"
        self._csv_header_written = False

    def add(
        self,
        review_id: str,
        task: str,
        model_name: str,
        raw_result: Any,
        reason: str,
        source_row: dict[str, Any] | None = None,
    ) -> None:
        """Append a quarantined record."""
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
        if source_row:
            record.update({f"src_{k}": v for k, v in source_row.items()})

        # Append JSONL
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # Append CSV
        if not self._csv_header_written:
            self._write_csv_header(record)
            self._csv_header_written = True
        self._append_csv_row(record)

        logger.warning(
            "Quarantined review %s task %s: %s", review_id, task, reason
        )

    def _write_csv_header(self, record: dict[str, Any]) -> None:
        with self.csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(record.keys()))
            writer.writeheader()

    def _append_csv_row(self, record: dict[str, Any]) -> None:
        with self.csv_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(record.keys()))
            writer.writerow(record)

    def count(self) -> int:
        """Return number of quarantined records."""
        if not self.jsonl_path.exists():
            return 0
        with self.jsonl_path.open("r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())
