"""Unified pipeline entry point for DZ Digital Pulse BI project.

Runs the full pipeline:
  1. ETL (extract → normalize → validate → load staging)
  2. AI enrichment (sentiment + language/topics)
  3. Warehouse load (DuckDB star schema)
  4. Monthly market brief
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

logger = logging.getLogger("pipeline")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run DZ Digital Pulse BI pipeline"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/tel_apps.yaml"),
        help="Path to tel_apps.yaml",
    )
    parser.add_argument(
        "--skip-enrich",
        action="store_true",
        help="Skip AI enrichment step",
    )
    parser.add_argument(
        "--pilot-per-app",
        type=int,
        default=None,
        help="Stratified pilot: N rows per TEL app for enrichment",
    )
    args = parser.parse_args()

    # Step 1: ETL
    logger.info("=" * 60)
    logger.info("STEP 1: ETL pipeline")
    logger.info("=" * 60)
    from etl.run import main as etl_main
    import sys

    sys.argv = ["etl.run", "--config", str(args.config)]
    etl_main()

    # Step 2: AI enrichment
    if not args.skip_enrich:
        logger.info("=" * 60)
        logger.info("STEP 2: AI enrichment")
        logger.info("=" * 60)
        from enrich.run import main as enrich_main

        enrich_args = ["enrich", "--config", str(args.config)]
        if args.pilot_per_app is not None:
            enrich_args += ["--pilot-per-app", str(args.pilot_per_app)]
        sys.argv = enrich_args
        try:
            enrich_main()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Enrichment step failed (%s). Continuing with cached results "
                "and fallback enrichment in warehouse load.",
                exc,
            )
    else:
        logger.info("Skipping AI enrichment (--skip-enrich)")

    # Step 3: Warehouse load
    logger.info("=" * 60)
    logger.info("STEP 3: Data warehouse load")
    logger.info("=" * 60)
    from warehouse.build import load_from_staging

    db_path = load_from_staging()
    logger.info("Warehouse: %s", db_path)

    # Step 4: Monthly brief
    logger.info("=" * 60)
    logger.info("STEP 4: Monthly market brief")
    logger.info("=" * 60)
    from brief.build import generate_brief

    brief_path = generate_brief()
    logger.info("Brief: %s", brief_path)

    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    main()
