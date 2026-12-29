"""Normalize extracted records into canonical schema with timezone conversion."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    from backports.zoneinfo import ZoneInfo

logger = logging.getLogger("etl.normalize")

ALGIERS_TZ = ZoneInfo("Africa/Algiers")
UTC_TZ = timezone.utc


def _parse_v1_date(value: str | None) -> datetime | None:
    """Parse v1 DD/MM/YYYY HH:MM:SS as Africa/Algiers."""
    if not value:
        return None
    try:
        dt = datetime.strptime(value.strip(), "%d/%m/%Y %H:%M:%S")
        return dt.replace(tzinfo=ALGIERS_TZ)
    except (ValueError, TypeError):
        logger.warning("Failed to parse v1 date: %r", value)
        return None


def _parse_v2_unix(value: int | float | str | None) -> datetime | None:
    """Parse v2 Unix epoch UTC into Africa/Algiers-aware datetime."""
    if value is None:
        return None
    try:
        dt = datetime.fromtimestamp(float(value), tz=UTC_TZ)
        return dt.astimezone(ALGIERS_TZ)
    except (ValueError, TypeError, OSError):
        logger.warning("Failed to parse v2 unix timestamp: %r", value)
        return None


def _parse_iso_utc(value: str | None) -> datetime | None:
    """Parse ISO-8601 UTC string into Africa/Algiers-aware datetime."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC_TZ)
        return dt.astimezone(ALGIERS_TZ)
    except ValueError:
        logger.warning("Failed to parse ISO timestamp: %r", value)
        return None


def _to_algiers_iso(dt: datetime | None) -> str | None:
    """Convert an aware datetime to ISO-8601 string in Africa/Algiers."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC_TZ)
    return dt.astimezone(ALGIERS_TZ).isoformat()


def normalize_reviews(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize review records into canonical schema.

    Canonical columns:
    review_id, package_id, app_name, user_name, content, score,
    thumbs_up_count, review_created_version, at_algiers,
    replied_at_algiers, app_version, source_origin, collected_at_utc,
    country, lang_bucket_metadata
    """
    normalized: list[dict[str, Any]] = []

    for rec in records:
        # Parse timestamp based on source format
        fmt = rec.get("at_raw_format", "")
        at_algiers: datetime | None = None

        if fmt == "v1_ddmmyyyy_hhmmss_algiers":
            at_algiers = _parse_v1_date(rec.get("at_raw"))
        elif fmt == "v2_unix_utc":
            at_algiers = _parse_v2_unix(rec.get("at_raw"))
        elif fmt == "source2_iso_utc":
            at_algiers = _parse_iso_utc(rec.get("at_raw"))

        # Parse reply timestamp
        reply_fmt = rec.get("replied_at_raw_format", "")
        replied_at_algiers: datetime | None = None
        if reply_fmt == "v1_ddmmyyyy_hhmmss_algiers":
            replied_at_algiers = _parse_v1_date(rec.get("replied_at_raw"))
        elif reply_fmt == "v2_unix_utc":
            replied_at_algiers = _parse_v2_unix(rec.get("replied_at_raw"))
        elif reply_fmt == "source2_iso_utc":
            replied_at_algiers = _parse_iso_utc(rec.get("replied_at_raw"))

        collected_at_utc = _parse_iso_utc(rec.get("collected_at_utc"))

        normalized.append(
            {
                "review_id": rec.get("review_id"),
                "package_id": rec.get("package_id"),
                "app_name": rec.get("app_name"),
                "user_name": rec.get("user_name"),
                "content": rec.get("content"),
                "score": rec.get("score"),
                "thumbs_up_count": rec.get("thumbs_up_count"),
                "review_created_version": rec.get("review_created_version"),
                "at_algiers": _to_algiers_iso(at_algiers),
                "replied_at_algiers": _to_algiers_iso(replied_at_algiers),
                "app_version": rec.get("app_version"),
                "source_origin": rec.get("source_origin"),
                "collected_at_utc": collected_at_utc.isoformat() if collected_at_utc else None,
                "country": rec.get("country"),
                "lang_bucket_metadata": rec.get("lang_bucket_metadata"),
            }
        )

    logger.info("Normalized %d review records", len(normalized))
    return normalized


def normalize_daily_metrics(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize daily metric records into canonical schema.

    Canonical columns:
    package_id, app_name, snapshot_date, real_installs, score, ratings_total,
    ratings_1..5, reviews_count, version, collected_at_utc, country, source_origin,
    contributor_tag (peer only)
    """
    normalized: list[dict[str, Any]] = []

    for rec in records:
        collected_at_utc = _parse_iso_utc(rec.get("collected_at_utc"))

        normalized.append(
            {
                "package_id": rec.get("package_id"),
                "app_name": rec.get("app_name"),
                "snapshot_date": rec.get("snapshot_date"),
                "real_installs": rec.get("real_installs"),
                "score": rec.get("score"),
                "ratings_total": rec.get("ratings_total"),
                "ratings_1": rec.get("ratings_1"),
                "ratings_2": rec.get("ratings_2"),
                "ratings_3": rec.get("ratings_3"),
                "ratings_4": rec.get("ratings_4"),
                "ratings_5": rec.get("ratings_5"),
                "reviews_count": rec.get("reviews_count"),
                "version": rec.get("version"),
                "collected_at_utc": collected_at_utc.isoformat() if collected_at_utc else None,
                "country": rec.get("country"),
                "source_origin": rec.get("source_origin"),
                "contributor_tag": rec.get("contributor_tag"),
            }
        )

    logger.info("Normalized %d daily metric records", len(normalized))
    return normalized


def deduplicate_reviews(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate reviews by review_id, keeping the latest at_algiers timestamp."""
    latest_by_id: dict[str, dict[str, Any]] = {}

    for rec in records:
        rid = rec.get("review_id")
        if not rid:
            continue

        existing = latest_by_id.get(rid)
        if existing is None:
            latest_by_id[rid] = rec
            continue

        existing_at = existing.get("at_algiers")
        new_at = rec.get("at_algiers")

        if new_at and (not existing_at or new_at > existing_at):
            latest_by_id[rid] = rec

    deduped = list(latest_by_id.values())
    logger.info(
        "Deduplicated reviews: %d -> %d (removed %d duplicates)",
        len(records),
        len(deduped),
        len(records) - len(deduped),
    )
    return deduped
