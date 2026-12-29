"""Collect Source 2 incremental review pulls (Dec 1, 2026+).

Uses google-play-scraper with country="dz" to pull the newest reviews for each
frozen TEL app.  Writes incremental JSONL to data/raw/reviews_inc/.

A checkpoint file (data/raw/reviews_inc/.checkpoint.json) stores, per app:
  - the last collected timestamp
  - the set of review IDs already seen

Re-runs deduplicate by review ID and keep the latest edited version/timestamp:
if a review ID is seen again with a newer ``at`` timestamp, the stored record
is replaced with the newer one.
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from google_play_scraper import Sort, reviews

DEFAULT_CONFIG = Path("config/tel_apps.yaml")
DEFAULT_OUTPUT = Path("data/raw/reviews_inc")
DEFAULT_CHECKPOINT = DEFAULT_OUTPUT / ".checkpoint.json"
DEFAULT_SLEEP_SECONDS = 2.0
START_DATE_KEY = "start_date"


def _load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_iso(value: str) -> datetime:
    """Parse an ISO-8601 timestamp into an aware UTC datetime."""
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _load_checkpoint(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def _save_checkpoint(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
    tmp.replace(path)


def _load_existing_reviews(output_file: Path) -> dict[str, dict[str, Any]]:
    """Load all existing reviews from a JSONL file, keyed by reviewId."""
    existing: dict[str, dict[str, Any]] = {}
    if not output_file.exists():
        return existing
    with output_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rid = rec.get("reviewId")
            if rid:
                existing[rid] = rec
    return existing


def _write_reviews(output_file: Path, reviews_map: dict[str, dict[str, Any]]) -> None:
    """Write the full reviews map back to the JSONL file (atomic replace)."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_file.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in reviews_map.values():
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    tmp.replace(output_file)


def _collect_app_reviews(
    app_id: str,
    start_date: datetime,
    output_file: Path,
    checkpoint_app: dict[str, Any],
    sleep_seconds: float,
) -> dict[str, Any]:
    """Fetch newest reviews for a single app, dedup by reviewId, keep latest."""
    existing = _load_existing_reviews(output_file)

    # Determine the cutoff: only fetch reviews newer than what we have.
    last_collected = checkpoint_app.get("last_collected_at")
    cutoff = start_date
    if last_collected:
        try:
            cutoff = max(cutoff, _parse_iso(last_collected))
        except ValueError:
            pass

    token = None
    fetched: list[dict[str, Any]] = []
    newest_at = cutoff

    while True:
        result, token = reviews(
            app_id,
            lang="en",
            country="dz",
            sort=Sort.NEWEST,
            count=200,
            continuation_token=token,
        )
        if not result:
            break

        for rec in result:
            rec_at = rec.get("at")
            if rec_at is None:
                continue
            if isinstance(rec_at, str):
                rec_at_dt = _parse_iso(rec_at)
            else:
                rec_at_dt = rec_at
                if rec_at_dt.tzinfo is None:
                    rec_at_dt = rec_at_dt.replace(tzinfo=timezone.utc)
            rec_at_dt = rec_at_dt.astimezone(timezone.utc)

            # Stop paging once we've gone back to/cutoff boundary.
            if rec_at_dt <= cutoff:
                continue

            rid = rec.get("reviewId")
            if not rid:
                continue

            normalized: dict[str, Any] = {
                "reviewId": rid,
                "userName": rec.get("userName"),
                "content": rec.get("content"),
                "score": rec.get("score"),
                "thumbsUpCount": rec.get("thumbsUpCount"),
                "reviewCreatedVersion": rec.get("reviewCreatedVersion"),
                "at": rec_at_dt.isoformat(),
                "replyContent": rec.get("replyContent"),
                "repliedAt": rec.get("repliedAt").isoformat()
                if rec.get("repliedAt")
                else None,
                "appVersion": rec.get("appVersion"),
                "appId": app_id,
                "collected_at_utc": _iso_now(),
                "country": "dz",
                "source": "reviews_inc",
            }

            # Dedup by reviewId: keep the latest edited version/timestamp.
            existing_rec = existing.get(rid)
            if existing_rec is None:
                existing[rid] = normalized
                fetched.append(normalized)
                if rec_at_dt > newest_at:
                    newest_at = rec_at_dt
            else:
                existing_at = existing_rec.get("at")
                if existing_at:
                    existing_at_dt = _parse_iso(existing_at)
                else:
                    existing_at_dt = datetime.min.replace(tzinfo=timezone.utc)
                if rec_at_dt > existing_at_dt:
                    existing[rid] = normalized
                    fetched.append(normalized)
                    if rec_at_dt > newest_at:
                        newest_at = rec_at_dt

        if token is None:
            break
        time.sleep(sleep_seconds)

    # Persist merged reviews.
    _write_reviews(output_file, existing)

    # Update checkpoint.
    checkpoint_app["last_collected_at"] = newest_at.isoformat()
    checkpoint_app["updated_at"] = _iso_now()
    return checkpoint_app


def main(
    config_path: Path = DEFAULT_CONFIG,
    output_dir: Path = DEFAULT_OUTPUT,
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    sleep_seconds: float = DEFAULT_SLEEP_SECONDS,
) -> None:
    config = _load_config(config_path)
    apps = config.get("apps", [])
    sources_cfg = config.get("sources", {})
    reviews_inc_cfg = sources_cfg.get("reviews_inc", {})
    start_date_val = reviews_inc_cfg.get(START_DATE_KEY, "2026-12-01")
    if hasattr(start_date_val, "strftime"):
        # PyYAML parses YYYY-MM-DD as a datetime.date object.
        start_date = datetime(
            start_date_val.year, start_date_val.month, start_date_val.day,
            tzinfo=timezone.utc,
        )
    else:
        start_date = datetime.strptime(str(start_date_val), "%Y-%m-%d").replace(
            tzinfo=timezone.utc
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = _load_checkpoint(checkpoint_path)

    print(f"Collecting incremental reviews (country=dz, start={start_date_val})")

    for app_entry in apps:
        app_id = app_entry["id"]
        app_name = app_entry.get("name", app_id)
        output_file = output_dir / f"reviews_{app_id}.jsonl"
        checkpoint_app = checkpoint.get(app_id, {})

        print(f"  -> {app_name} ({app_id})")
        checkpoint[app_id] = _collect_app_reviews(
            app_id=app_id,
            start_date=start_date,
            output_file=output_file,
            checkpoint_app=checkpoint_app,
            sleep_seconds=sleep_seconds,
        )
        time.sleep(sleep_seconds)

    _save_checkpoint(checkpoint_path, checkpoint)
    print(f"Done. Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Collect incremental Google Play reviews (country=dz)"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to tel_apps.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory to write incremental review JSONL files",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to the checkpoint JSON file",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=DEFAULT_SLEEP_SECONDS,
        help="Sleep seconds between API calls (polite delay)",
    )
    args = parser.parse_args()

    main(
        config_path=args.config,
        output_dir=args.output_dir,
        checkpoint_path=args.checkpoint,
        sleep_seconds=args.sleep,
    )
