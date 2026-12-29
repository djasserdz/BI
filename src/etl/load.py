"""Write validated staging artifacts (Parquet/CSV) for downstream AI enrichment."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger("etl.load")


def stage_dataframe(
    records: list[dict[str, Any]], output_path: Path, fmt: str = "parquet"
) -> Path:
    """Write a list of dict records to a staged Parquet or CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)

    if fmt == "parquet":
        df.to_parquet(output_path, index=False, engine="pyarrow")
    elif fmt == "csv":
        df.to_csv(output_path, index=False, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported format: {fmt}")

    logger.info("Wrote %d rows to %s", len(df), output_path)
    return output_path


def load_staging(
    reviews: list[dict[str, Any]],
    daily_metrics: list[dict[str, Any]],
    staging_dir: Path,
    fmt: str = "parquet",
) -> dict[str, Path]:
    """Write validated reviews and daily metrics to staging artifacts.

    Returns a dict with paths to the written files.
    """
    staging_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, Path] = {}

    if reviews:
        outputs["reviews"] = stage_dataframe(
            reviews, staging_dir / f"reviews_canonical.{fmt}", fmt=fmt
        )
    else:
        logger.warning("No review records to stage")

    if daily_metrics:
        outputs["daily_metrics"] = stage_dataframe(
            daily_metrics, staging_dir / f"daily_metrics_canonical.{fmt}", fmt=fmt
        )
    else:
        logger.warning("No daily metric records to stage")

    return outputs
