"""Extract raw data from all four sources into intermediate dict lists."""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger("etl.extract")


def _clean_none(value: Any) -> Any:
    """Convert 'N/A', blank strings, and None to Python None."""
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "" or stripped.upper() == "N/A":
            return None
    return value


def extract_v1_archive(
    archive_dir: Path, package_ids: list[str], app_names: dict[str, str]
) -> list[dict[str, Any]]:
    """Extract v1 CSV reviews.

    v1 columns: review_id, app_id, lang_bucket, author_hash, rating, review_text,
    thumbs_up, app_version, review_date, reply_text, reply_date
    review_date/reply_date are DD/MM/YYYY HH:MM:SS in Africa/Algiers.
    """
    records: list[dict[str, Any]] = []
    v1_dir = archive_dir / "v1"

    for pkg in package_ids:
        csv_path = v1_dir / f"reviews_{pkg}.csv"
        if not csv_path.exists():
            logger.warning("v1 CSV missing for %s: %s (allowed for MobilisCare)", pkg, csv_path)
            continue

        with csv_path.open("r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rating = _clean_none(row.get("rating"))
                try:
                    rating = int(rating) if rating is not None else None
                except (ValueError, TypeError):
                    rating = None

                thumbs_up = _clean_none(row.get("thumbs_up"))
                try:
                    thumbs_up = int(thumbs_up) if thumbs_up is not None else None
                except (ValueError, TypeError):
                    thumbs_up = None

                records.append(
                    {
                        "review_id": _clean_none(row.get("review_id")),
                        "package_id": _clean_none(row.get("app_id")),
                        "app_name": app_names.get(pkg, pkg),
                        "user_name": _clean_none(row.get("author_hash")),
                        "content": _clean_none(row.get("review_text")),
                        "score": rating,
                        "thumbs_up_count": thumbs_up,
                        "review_created_version": _clean_none(row.get("app_version")),
                        "at_raw": _clean_none(row.get("review_date")),
                        "at_raw_format": "v1_ddmmyyyy_hhmmss_algiers",
                        "replied_at_raw": _clean_none(row.get("reply_date")),
                        "replied_at_raw_format": "v1_ddmmyyyy_hhmmss_algiers",
                        "app_version": _clean_none(row.get("app_version")),
                        "source_origin": "archive_v1",
                        "collected_at_utc": None,
                        "country": "dz",
                        "lang_bucket_metadata": _clean_none(row.get("lang_bucket")),
                    }
                )

    logger.info("Extracted %d v1 archive records", len(records))
    return records


def extract_v2_archive(
    archive_dir: Path, package_ids: list[str], app_names: dict[str, str]
) -> list[dict[str, Any]]:
    """Extract v2 JSONL monthly review files.

    v2 fields: id, app.package, author, stars, text, likes, version,
    created_at (unix UTC), developer_reply.text, developer_reply.replied_at (unix UTC),
    scraped_at
    """
    records: list[dict[str, Any]] = []
    v2_dir = archive_dir / "v2"

    if not v2_dir.exists():
        logger.warning("v2 directory missing: %s", v2_dir)
        return records

    for jsonl_path in sorted(v2_dir.glob("*.jsonl")):
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("Skipping invalid JSON line in %s", jsonl_path)
                    continue

                pkg = rec.get("app", {}).get("package") if isinstance(rec.get("app"), dict) else None
                if pkg not in package_ids:
                    continue

                created_at_unix = rec.get("created_at")
                replied_at_unix = rec.get("developer_reply", {}).get("replied_at") if isinstance(rec.get("developer_reply"), dict) else None

                records.append(
                    {
                        "review_id": _clean_none(rec.get("id")),
                        "package_id": _clean_none(pkg),
                        "app_name": app_names.get(pkg, pkg),
                        "user_name": _clean_none(rec.get("author")),
                        "content": _clean_none(rec.get("text")),
                        "score": _clean_none(rec.get("stars")),
                        "thumbs_up_count": _clean_none(rec.get("likes")),
                        "review_created_version": _clean_none(rec.get("version")),
                        "at_raw": created_at_unix,
                        "at_raw_format": "v2_unix_utc",
                        "replied_at_raw": replied_at_unix,
                        "replied_at_raw_format": "v2_unix_utc",
                        "app_version": _clean_none(rec.get("version")),
                        "source_origin": "archive_v2",
                        "collected_at_utc": _clean_none(rec.get("scraped_at")),
                        "country": "dz",
                        "lang_bucket_metadata": (
                            rec.get("app", {}).get("bucket") if isinstance(rec.get("app"), dict) else None
                        ),
                    }
                )

    logger.info("Extracted %d v2 archive records", len(records))
    return records


def extract_source2_reviews_inc(
    reviews_inc_dir: Path, package_ids: list[str], app_names: dict[str, str]
) -> list[dict[str, Any]]:
    """Extract Source 2 incremental review JSONL files."""
    records: list[dict[str, Any]] = []

    if not reviews_inc_dir.exists():
        logger.warning("reviews_inc directory missing: %s", reviews_inc_dir)
        return records

    for jsonl_path in sorted(reviews_inc_dir.glob("reviews_*.jsonl")):
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("Skipping invalid JSON line in %s", jsonl_path)
                    continue

                pkg = rec.get("appId")
                if pkg not in package_ids:
                    continue

                records.append(
                    {
                        "review_id": _clean_none(rec.get("reviewId")),
                        "package_id": _clean_none(pkg),
                        "app_name": app_names.get(pkg, pkg),
                        "user_name": _clean_none(rec.get("userName")),
                        "content": _clean_none(rec.get("content")),
                        "score": _clean_none(rec.get("score")),
                        "thumbs_up_count": _clean_none(rec.get("thumbsUpCount")),
                        "review_created_version": _clean_none(rec.get("reviewCreatedVersion")),
                        "at_raw": _clean_none(rec.get("at")),
                        "at_raw_format": "source2_iso_utc",
                        "replied_at_raw": _clean_none(rec.get("repliedAt")),
                        "replied_at_raw_format": "source2_iso_utc",
                        "app_version": _clean_none(rec.get("appVersion")),
                        "source_origin": "source2_reviews_inc",
                        "collected_at_utc": _clean_none(rec.get("collected_at_utc")),
                        "country": _clean_none(rec.get("country")),
                        "lang_bucket_metadata": None,
                    }
                )

    logger.info("Extracted %d Source 2 records", len(records))
    return records


def _to_float(value: Any) -> Any:
    """Convert a value to float, returning None if not convertible."""
    if value is None:
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def _to_int(value: Any) -> Any:
    """Convert a value to int, returning None if not convertible."""
    if value is None:
        return None
    try:
        return int(float(value))
    except (ValueError, TypeError):
        return None


def _map_csv_row_to_source3(row: dict[str, Any], app_names: dict[str, str]) -> dict[str, Any] | None:
    """Map a daily_app_statistics.csv row to the canonical Source 3 schema.

    CSV columns: app_id, snapshot_date, collected_at, installs, average_score,
    total_ratings, total_reviews, app_version, star_1_count..star_5_count, source
    """
    pkg = _clean_none(row.get("app_id"))
    if pkg is None:
        return None

    return {
        "package_id": pkg,
        "app_name": app_names.get(pkg, pkg),
        "snapshot_date": _clean_none(row.get("snapshot_date")),
        "real_installs": _to_int(row.get("installs")),
        "score": _to_float(row.get("average_score")),
        "ratings_total": _to_int(row.get("total_ratings")),
        "ratings_1": _to_int(row.get("star_1_count")),
        "ratings_2": _to_int(row.get("star_2_count")),
        "ratings_3": _to_int(row.get("star_3_count")),
        "ratings_4": _to_int(row.get("star_4_count")),
        "ratings_5": _to_int(row.get("star_5_count")),
        "reviews_count": _to_int(row.get("total_reviews")),
        "version": _clean_none(row.get("app_version")),
        "collected_at_utc": _clean_none(row.get("collected_at")),
        "country": "dz",
        "source_origin": _clean_none(row.get("source", "source3_daily_metrics_csv")),
    }


def extract_source3_daily_metrics(
    daily_metrics_dir: Path, package_ids: list[str], app_names: dict[str, str]
) -> list[dict[str, Any]]:
    """Extract Source 3 daily metric snapshots from JSONL and CSV files.

    Reads:
      - daily_*.jsonl (automated cron snapshots)
      - daily_app_statistics.csv (peer-provided daily statistics with 10-day history)
    """
    records: list[dict[str, Any]] = []

    if not daily_metrics_dir.exists():
        logger.warning("daily_metrics directory missing: %s", daily_metrics_dir)
        return records

    # --- JSONL files ---
    for jsonl_path in sorted(daily_metrics_dir.glob("daily_*.jsonl")):
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("Skipping invalid JSON line in %s", jsonl_path)
                    continue

                pkg = rec.get("appId")
                if pkg not in package_ids:
                    continue

                records.append(
                    {
                        "package_id": _clean_none(pkg),
                        "app_name": app_names.get(pkg, pkg),
                        "snapshot_date": _clean_none(rec.get("collected_at_utc"))[:10]
                        if rec.get("collected_at_utc")
                        else None,
                        "real_installs": _clean_none(rec.get("realInstalls")),
                        "score": _clean_none(rec.get("score")),
                        "ratings_total": _clean_none(rec.get("ratings")),
                        "ratings_1": _clean_none(rec.get("ratings_1")),
                        "ratings_2": _clean_none(rec.get("ratings_2")),
                        "ratings_3": _clean_none(rec.get("ratings_3")),
                        "ratings_4": _clean_none(rec.get("ratings_4")),
                        "ratings_5": _clean_none(rec.get("ratings_5")),
                        "reviews_count": _clean_none(rec.get("reviews")),
                        "version": _clean_none(rec.get("version")),
                        "collected_at_utc": _clean_none(rec.get("collected_at_utc")),
                        "country": _clean_none(rec.get("country")),
                        "source_origin": _clean_none(rec.get("source", "source3_daily_metrics")),
                    }
                )

    # --- CSV file (daily_app_statistics.csv) ---
    csv_path = daily_metrics_dir / "daily_app_statistics.csv"
    if csv_path.exists():
        import csv

        with csv_path.open("r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                mapped = _map_csv_row_to_source3(row, app_names)
                if mapped is None:
                    continue
                if mapped["package_id"] not in package_ids:
                    continue
                records.append(mapped)

        logger.info("Extracted Source 3 CSV records from %s", csv_path)

    logger.info("Extracted %d Source 3 daily metric records", len(records))
    return records


def extract_peer_daily_metrics(
    peer_dir: Path, package_ids: list[str], app_names: dict[str, str]
) -> list[dict[str, Any]]:
    """Extract optional peer-contributed daily metric snapshots.

    Only accepted if the file contains source_origin and contributor_tag fields.
    """
    records: list[dict[str, Any]] = []

    if not peer_dir.exists():
        logger.warning("peer_daily_metrics directory missing: %s", peer_dir)
        return records

    for filepath in sorted(peer_dir.iterdir()):
        if filepath.suffix not in {".jsonl", ".csv"}:
            continue

        with filepath.open("r", encoding="utf-8") as f:
            if filepath.suffix == ".jsonl":
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        logger.warning("Skipping invalid JSON line in %s", filepath)
                        continue

                    # Only accept peer files with provenance tags
                    if not rec.get("source_origin") or not rec.get("contributor_tag"):
                        logger.warning(
                            "Skipping peer record without source_origin/contributor_tag in %s",
                            filepath,
                        )
                        continue

                    pkg = rec.get("appId") or rec.get("package_id")
                    if pkg not in package_ids:
                        continue

                    records.append(
                        {
                            "package_id": _clean_none(pkg),
                            "app_name": app_names.get(pkg, pkg),
                            "snapshot_date": (
                                rec.get("collected_at_utc", "")[:10]
                                if rec.get("collected_at_utc")
                                else None
                            ),
                            "real_installs": _clean_none(rec.get("realInstalls")),
                            "score": _clean_none(rec.get("score")),
                            "ratings_total": _clean_none(rec.get("ratings")),
                            "ratings_1": _clean_none(rec.get("ratings_1")),
                            "ratings_2": _clean_none(rec.get("ratings_2")),
                            "ratings_3": _clean_none(rec.get("ratings_3")),
                            "ratings_4": _clean_none(rec.get("ratings_4")),
                            "ratings_5": _clean_none(rec.get("ratings_5")),
                            "reviews_count": _clean_none(rec.get("reviews")),
                            "version": _clean_none(rec.get("version")),
                            "collected_at_utc": _clean_none(rec.get("collected_at_utc")),
                            "country": _clean_none(rec.get("country")),
                            "source_origin": _clean_none(rec.get("source_origin")),
                            "contributor_tag": _clean_none(rec.get("contributor_tag")),
                        }
                    )
            else:
                reader = csv.DictReader(f)
                for row in reader:
                    if not row.get("source_origin") or not row.get("contributor_tag"):
                        continue
                    pkg = row.get("appId") or row.get("package_id")
                    if pkg not in package_ids:
                        continue
                    records.append(
                        {
                            "package_id": _clean_none(pkg),
                            "app_name": app_names.get(pkg, pkg),
                            "snapshot_date": (
                                row.get("collected_at_utc", "")[:10]
                                if row.get("collected_at_utc")
                                else None
                            ),
                            "real_installs": _clean_none(row.get("realInstalls")),
                            "score": _clean_none(row.get("score")),
                            "ratings_total": _clean_none(row.get("ratings")),
                            "ratings_1": _clean_none(row.get("ratings_1")),
                            "ratings_2": _clean_none(row.get("ratings_2")),
                            "ratings_3": _clean_none(row.get("ratings_3")),
                            "ratings_4": _clean_none(row.get("ratings_4")),
                            "ratings_5": _clean_none(row.get("ratings_5")),
                            "reviews_count": _clean_none(row.get("reviews")),
                            "version": _clean_none(row.get("version")),
                            "collected_at_utc": _clean_none(row.get("collected_at_utc")),
                            "country": _clean_none(row.get("country")),
                            "source_origin": _clean_none(row.get("source_origin")),
                            "contributor_tag": _clean_none(row.get("contributor_tag")),
                        }
                    )

    logger.info("Extracted %d peer daily metric records", len(records))
    return records
