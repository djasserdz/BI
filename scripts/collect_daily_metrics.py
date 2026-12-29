"""Collect Source 3 automated daily metric snapshots (country="dz").

For each frozen TEL app, fetches current Play Store figures via
google-play-scraper and appends one snapshot per app per day as JSONL to
data/raw/daily_metrics/.

Snapshot fields:
    realInstalls, score, ratings (total), ratings_1..ratings_5,
    reviews (count), version, collected_at_utc, country="dz"
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from google_play_scraper import app

DEFAULT_CONFIG = Path("config/tel_apps.yaml")
DEFAULT_OUTPUT = Path("data/raw/daily_metrics")
DEFAULT_SLEEP_SECONDS = 2.0


def _load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _today_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _snapshot_for_app(app_id: str) -> dict[str, Any] | None:
    """Fetch current Play Store metrics for a single app."""
    try:
        info = app(app_id, lang="en", country="dz")
    except Exception as exc:  # noqa: BLE001
        print(f"      ERROR fetching {app_id}: {exc}")
        return None

    histogram = info.get("histogram") or []
    ratings_1 = histogram[0] if len(histogram) > 0 else None
    ratings_2 = histogram[1] if len(histogram) > 1 else None
    ratings_3 = histogram[2] if len(histogram) > 2 else None
    ratings_4 = histogram[3] if len(histogram) > 3 else None
    ratings_5 = histogram[4] if len(histogram) > 4 else None

    return {
        "appId": app_id,
        "realInstalls": info.get("realInstalls"),
        "score": info.get("score"),
        "ratings": info.get("ratings"),
        "ratings_1": ratings_1,
        "ratings_2": ratings_2,
        "ratings_3": ratings_3,
        "ratings_4": ratings_4,
        "ratings_5": ratings_5,
        "reviews": info.get("reviews"),
        "version": info.get("version"),
        "collected_at_utc": _iso_now(),
        "country": "dz",
        "source": "daily_metrics",
    }


def _snapshot_path(output_dir: Path, app_id: str, date_str: str) -> Path:
    safe_pkg = app_id.replace(".", "_")
    return output_dir / f"daily_{safe_pkg}_{date_str}.jsonl"


def _already_collected_today(path: Path) -> bool:
    """Return True if a snapshot for today already exists in the file."""
    if not path.exists():
        return False
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            collected = rec.get("collected_at_utc", "")
            if collected.startswith(date_str):
                return True
    return False


def _append_snapshot(path: Path, snapshot: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(snapshot, ensure_ascii=False, default=str) + "\n")


def main(
    config_path: Path = DEFAULT_CONFIG,
    output_dir: Path = DEFAULT_OUTPUT,
    sleep_seconds: float = DEFAULT_SLEEP_SECONDS,
) -> None:
    config = _load_config(config_path)
    apps = config.get("apps", [])

    output_dir.mkdir(parents=True, exist_ok=True)
    date_str = _today_str()

    print(f"Collecting daily metrics (country=dz, date={date_str})")

    for app_entry in apps:
        app_id = app_entry["id"]
        app_name = app_entry.get("name", app_id)
        path = _snapshot_path(output_dir, app_id, date_str)

        if _already_collected_today(path):
            print(f"  -> {app_name} ({app_id}): already collected today, skipping")
            time.sleep(sleep_seconds)
            continue

        print(f"  -> {app_name} ({app_id})")
        snapshot = _snapshot_for_app(app_id)
        if snapshot is not None:
            _append_snapshot(path, snapshot)
            print(f"      score={snapshot['score']} ratings={snapshot['ratings']} "
                  f"installs={snapshot['realInstalls']}")
        else:
            print(f"      SKIPPED (fetch failed)")

        time.sleep(sleep_seconds)

    print(f"Done. Snapshots in {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Collect daily Google Play metric snapshots (country=dz)"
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
        help="Directory to write daily metric JSONL files",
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
        sleep_seconds=args.sleep,
    )
