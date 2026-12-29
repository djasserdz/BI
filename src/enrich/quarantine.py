"""Write invalid enrichment rows to quarantine (never to staging).

Fixed schema with explicit headers. Every quarantined record gets:
review_id, task, model_name, reason, raw_result, quarantined_at_utc

Quarantined records are deduplicated by (review_id, task) so a failed row
is written once, not twice.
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
    """Append invalid enrichment records to quarantine files with fixed schema.

    Duplicate (review_id, task) pairs are skipped to avoid writing the same
    failed row twice.
    """

    def __init__(self, quarantine_dir: Path | str) -> None:
        self.dir = Path(quarantine_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.dir / "quarantined.jsonl"
        self.csv_path = self.dir / "quarantined.csv"
        self._csv_header_written = False
        # Track quarantined (review_id, task) pairs to avoid duplicates
        self._quarantined: set[tuple[str, str]] = set()
        # Count of records quarantined in THIS run only
        self._current_run_count = 0
        # Archive any existing quarantine files before starting fresh
        self._archive_existing()
        # Load existing quarantined (review_id, task) pairs for dedup
        self._load_existing()

    def _archive_existing(self) -> None:
        """Move existing quarantine files to a timestamped archive so each
        run starts with a clean slate. Old failures never mix with new ones."""
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        for path in (self.jsonl_path, self.csv_path):
            if path.exists() and path.stat().st_size > 0:
                archive_path = self.dir / f"quarantined_run_{timestamp}.{path.suffix.lstrip('.')}"
                path.rename(archive_path)
                logger.info("Archived %s to %s", path, archive_path)

    def _load_existing(self) -> None:
        """Load existing quarantined (review_id, task) pairs from JSONL file."""
        if not self.jsonl_path.exists():
            return
        with self.jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    rid = rec.get("review_id")
                    task = rec.get("task")
                    if rid and task:
                        self._quarantined.add((rid, task))
                except json.JSONDecodeError:
                    continue

    def _is_quarantined(self, review_id: str, task: str) -> bool:
        return (review_id, task) in self._quarantined

    def add(
        self,
        review_id: str,
        task: str,
        model_name: str,
        raw_result: Any,
        reason: str,
        source_row: dict[str, Any] | None = None,
    ) -> None:
        """Append a quarantined record with fixed schema.

        Skips if (review_id, task) was already quarantined.
        """
        if self._is_quarantined(review_id, task):
            logger.debug(
                "Skipping duplicate quarantine for review %s task %s",
                review_id,
                task,
            )
            return

        self._quarantined.add((review_id, task))
        self._current_run_count += 1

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
        """Return total number of quarantined records in JSONL file (all runs)."""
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

    def count_current_run(self) -> int:
        """Return number of records quarantined in THIS run only."""
        return self._current_run_count

    def count(self) -> int:
        """Return number of quarantined records in current run."""
        return self._current_run_count
