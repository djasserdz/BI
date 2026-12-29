"""Single-command ETL entry point: python -m etl.run --config config/tel_apps.yaml"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from etl.config import ProjectConfig
from etl.extract import (
    extract_peer_daily_metrics,
    extract_source2_reviews_inc,
    extract_source3_daily_metrics,
    extract_v1_archive,
    extract_v2_archive,
)
from etl.load import load_staging
from etl.normalize import deduplicate_reviews, normalize_daily_metrics, normalize_reviews
from etl.validate import run_all_gates

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("etl.run")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DZ Pulse BI ETL pipeline")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/tel_apps.yaml"),
        help="Path to tel_apps.yaml configuration",
    )
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=Path("data/staging"),
        help="Directory for staged Parquet/CSV outputs",
    )
    parser.add_argument(
        "--format",
        type=str,
        default="parquet",
        choices=["parquet", "csv"],
        help="Output format for staging artifacts",
    )
    args = parser.parse_args()

    # 1. Load config
    config = ProjectConfig(args.config)
    logger.info("ETL config loaded: %s", config)

    package_ids = config.package_ids
    app_names = config.app_names
    archive_dir = config.get_source_path("archive")
    reviews_inc_dir = config.get_source_path("reviews_inc")
    daily_metrics_dir = config.get_source_path("daily_metrics")
    peer_dir = config.get_source_path("peer_daily_metrics")

    # 2. Extract from all sources
    logger.info("=== EXTRACT phase ===")
    v1_records = extract_v1_archive(archive_dir, package_ids, app_names)
    v2_records = extract_v2_archive(archive_dir, package_ids, app_names)
    source2_records = extract_source2_reviews_inc(reviews_inc_dir, package_ids, app_names)
    source3_records = extract_source3_daily_metrics(daily_metrics_dir, package_ids, app_names)
    peer_records = extract_peer_daily_metrics(peer_dir, package_ids, app_names)

    all_review_records = v1_records + v2_records + source2_records
    all_daily_metric_records = source3_records + peer_records

    logger.info(
        "Extracted: v1=%d, v2=%d, source2=%d, source3=%d, peer=%d",
        len(v1_records),
        len(v2_records),
        len(source2_records),
        len(source3_records),
        len(peer_records),
    )

    # 3. Normalize
    logger.info("=== NORMALIZE phase ===")
    normalized_reviews = normalize_reviews(all_review_records)
    normalized_daily_metrics = normalize_daily_metrics(all_daily_metric_records)

    # 4. Deduplicate reviews by review_id (keep latest)
    deduped_reviews = deduplicate_reviews(normalized_reviews)

    # 5. Validate — blocking quality gates
    logger.info("=== VALIDATE phase ===")
    run_all_gates(deduped_reviews, normalized_daily_metrics)

    # 6. Load — write staging artifacts
    logger.info("=== LOAD phase ===")
    outputs = load_staging(
        deduped_reviews, normalized_daily_metrics, args.staging_dir, fmt=args.format
    )

    logger.info("=== ETL COMPLETE ===")
    logger.info("Reviews staged: %d records", len(deduped_reviews))
    logger.info("Daily metrics staged: %d records", len(normalized_daily_metrics))
    for name, path in outputs.items():
        logger.info("  %s: %s", name, path)


if __name__ == "__main__":
    main()
