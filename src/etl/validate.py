"""Blocking quality gates — abort the load on any serious failure."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

logger = logging.getLogger("etl.validate")

VALID_TEL_PACKAGE_IDS = {
    "com.djezzy.internet",
    "com.algeria.selfcare.app.android",
    "dz.mobilis.mcare",
    "com.at.dz",
}

ALGIERS_TZ = ZoneInfo("Africa/Algiers")


class ValidationError(Exception):
    """Raised when any quality gate fails."""


def validate_reviews(records: list[dict[str, Any]]) -> None:
    """Run quality gates on review records. Raises ValidationError on failure."""
    violations: list[str] = []

    for i, rec in enumerate(records):
        rid = rec.get("review_id")
        pkg = rec.get("package_id")
        score = rec.get("score")
        at_algiers = rec.get("at_algiers")
        replied_at_algiers = rec.get("replied_at_algiers")
        thumbs_up = rec.get("thumbs_up_count")

        # Gate 1: Ratings strictly in [1, 5]
        if score is not None and (score < 1 or score > 5):
            violations.append(
                f"Row {i}: score {score} not in [1, 5] (review_id={rid})"
            )

        # Gate 2: No future timestamps (after Algiers conversion)
        now_algiers = datetime.now(ALGIERS_TZ)
        if at_algiers:
            try:
                at_dt = datetime.fromisoformat(at_algiers)
                if at_dt.tzinfo is None:
                    at_dt = at_dt.replace(tzinfo=ALGIERS_TZ)
                if at_dt > now_algiers:
                    violations.append(
                        f"Row {i}: at_algiers {at_algiers} is in the future (review_id={rid})"
                    )
            except ValueError:
                violations.append(f"Row {i}: unparseable at_algiers {at_algiers} (review_id={rid})")
        if replied_at_algiers:
            try:
                reply_dt = datetime.fromisoformat(replied_at_algiers)
                if reply_dt.tzinfo is None:
                    reply_dt = reply_dt.replace(tzinfo=ALGIERS_TZ)
                if reply_dt > now_algiers:
                    violations.append(
                        f"Row {i}: replied_at_algiers {replied_at_algiers} is in the future (review_id={rid})"
                    )
            except ValueError:
                violations.append(
                    f"Row {i}: unparseable replied_at_algiers {replied_at_algiers} (review_id={rid})"
                )

        # Gate 3: Non-null review_id and valid TEL package_id
        if not rid:
            violations.append(f"Row {i}: null review_id (package_id={pkg})")
        if pkg not in VALID_TEL_PACKAGE_IDS:
            violations.append(f"Row {i}: invalid package_id '{pkg}' (review_id={rid})")

        # Gate 4: Non-negative thumbs_up
        if thumbs_up is not None and thumbs_up < 0:
            violations.append(f"Row {i}: negative thumbs_up_count {thumbs_up} (review_id={rid})")

    if violations:
        logger.error("Review validation failed with %d violations:", len(violations))
        for v in violations[:50]:
            logger.error("  %s", v)
        raise ValidationError(f"{len(violations)} review validation violations (first 50 logged)")


def validate_daily_metrics(records: list[dict[str, Any]]) -> None:
    """Run quality gates on daily metric records. Raises ValidationError on failure."""
    violations: list[str] = []
    seen_keys: set[tuple[str, str, str]] = set()

    for i, rec in enumerate(records):
        pkg = rec.get("package_id")
        snapshot_date = rec.get("snapshot_date")
        country = rec.get("country")
        source_origin = rec.get("source_origin")

        real_installs = rec.get("real_installs")
        score = rec.get("score")
        ratings_total = rec.get("ratings_total")
        reviews_count = rec.get("reviews_count")
        ratings_stars = [rec.get(f"ratings_{n}") for n in range(1, 6)]

        # Gate 1: Ratings score strictly in [1, 5] (if present)
        if score is not None and (score < 1 or score > 5):
            violations.append(
                f"Row {i}: score {score} not in [1, 5] (package_id={pkg})"
            )

        # Gate 3: Non-null package_id must be valid TEL ID
        if not pkg:
            violations.append(f"Row {i}: null package_id")
        if pkg not in VALID_TEL_PACKAGE_IDS:
            violations.append(f"Row {i}: invalid package_id '{pkg}'")

        # Gate 4: Non-negative counts
        for field_name, value in [
            ("real_installs", real_installs),
            ("ratings_total", ratings_total),
            ("reviews_count", reviews_count),
        ]:
            if value is not None and value < 0:
                violations.append(
                    f"Row {i}: negative {field_name} {value} (package_id={pkg})"
                )
        for n, val in enumerate(ratings_stars, start=1):
            if val is not None and val < 0:
                violations.append(
                    f"Row {i}: negative ratings_{n} {val} (package_id={pkg})"
                )

        # Gate 5: Daily metrics uniqueness per (package_id, snapshot_date, source_origin)
        # and country == "dz"
        if country != "dz":
            violations.append(
                f"Row {i}: country '{country}' != 'dz' (package_id={pkg})"
            )
        dedup_key = (pkg or "", snapshot_date or "", source_origin or "")
        if dedup_key in seen_keys:
            violations.append(
                f"Row {i}: duplicate daily metrics for {dedup_key}"
            )
        seen_keys.add(dedup_key)

        # Gate 6: Source 3 country must be "dz"
        if source_origin == "source3_daily_metrics" and country != "dz":
            violations.append(
                f"Row {i}: source3_daily_metrics with country != dz (package_id={pkg})"
            )

    if violations:
        logger.error("Daily metrics validation failed with %d violations:", len(violations))
        for v in violations[:50]:
            logger.error("  %s", v)
        raise ValidationError(f"{len(violations)} daily metrics validation violations (first 50 logged)")


def run_all_gates(
    reviews: list[dict[str, Any]], daily_metrics: list[dict[str, Any]]
) -> None:
    """Run all quality gates. Aborts on first failure category."""
    validate_reviews(reviews)
    validate_daily_metrics(daily_metrics)
    logger.info("All quality gates passed: %d reviews, %d daily metrics", len(reviews), len(daily_metrics))
