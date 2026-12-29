"""Single-command ETL enricher entry point: python -m enrich --config config/tel_apps.yaml"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from typing import Any
from pathlib import Path

import pandas as pd

from enrich.cache import EnrichCache
from enrich.config import EnrichConfig
from enrich.estimator import estimate, print_estimate
from enrich.gemini_client import GeminiClient
from enrich.local_sentiment import LocalSentiment
from enrich.quarantine import Quarantine
from enrich.validate import (
    validate_language,
    validate_sentiment,
    validate_topics,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("enrich.run")


def _load_staging(staging_path: Path) -> pd.DataFrame:
    """Load staged reviews parquet."""
    if not staging_path.exists():
        raise FileNotFoundError(f"Staging file not found: {staging_path}")
    df = pd.read_parquet(staging_path)
    logger.info("Loaded %d staged reviews from %s", len(df), staging_path)
    return df


def _enrich_row(
    row: pd.Series,
    cache: EnrichCache,
    sentiment_model: LocalSentiment,
    gemini: GeminiClient | None,
    config: EnrichConfig,
    quarantine: Quarantine,
) -> dict[str, Any]:
    """Enrich a single review row with A1/A2/A3 cache logic.

    Returns a dict with enrichment fields or None if all tasks quarantined.
    """
    review_id = str(row["review_id"])
    text = str(row["content"]) if row["content"] else ""
    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

    enriched: dict[str, Any] = {
        "review_id": review_id,
        "text_hash": text_hash,
    }

    for task in config.tasks:
        model_name = (
            config.local_sentiment_model if task == "sentiment" else config.model
        )

        # --- Cache lookup (A1/A2/A3) ---
        cache_status, cached_result = cache.lookup(
            review_id, task, model_name, text
        )

        if cache_status == "A1":
            # Cached and valid, skip entirely
            enriched[task] = cached_result
            continue
        if cache_status == "A2":
            # Cached valid, reuse
            enriched[task] = cached_result
            continue

        # cache_status == "A3": needs enrichment
        result: dict[str, Any] | None = None

        if task == "sentiment":
            # Local model - no API call, raises RuntimeError if deps missing
            result = sentiment_model.predict(text)
            # Validate immediately
            is_valid, cleaned = validate_sentiment(
                result, set(config.sentiment_labels)
            )
            if not is_valid:
                # Retry once
                logger.warning(
                    "Sentiment validation failed for %s, retrying", review_id
                )
                result = sentiment_model.predict(text)
                is_valid, cleaned = validate_sentiment(
                    result, set(config.sentiment_labels)
                )
            if not is_valid:
                quarantine.add(
                    review_id, task, model_name, result,
                    "sentiment validation failed after retry",
                    source_row=row.to_dict(),
                )
                enriched[task] = None
                continue
            result = cleaned
            model_name_used = config.local_sentiment_model

        elif task == "language_and_topics":
            # Single merged Gemini call returns language + topics
            if gemini is None:
                raise RuntimeError(
                    "Gemini client unavailable — cannot enrich language_and_topics. "
                    "Install google-generativeai and set GOOGLE_API_KEY."
                )

            # Call Gemini once per row (batched internally for pilot efficiency)
            batch_results = gemini.enrich_batch(
                [text],
                config.language_labels,
                config.topic_labels,
                config.allow_language_other,
            )
            result = batch_results[0] if batch_results else None

            # Validate language
            lang_valid, lang_cleaned = validate_language(
                result, set(config.language_labels)
                | ({"other"} if config.allow_language_other else set())
            )
            # Validate topics
            topics_valid, topics_cleaned = validate_topics(
                result, set(config.topic_labels)
            )

            if not lang_valid or not topics_valid:
                # Retry once with a fresh Gemini call
                logger.warning(
                    "language_and_topics validation failed for %s, retrying", review_id
                )
                batch_results = gemini.enrich_batch(
                    [text],
                    config.language_labels,
                    config.topic_labels,
                    config.allow_language_other,
                )
                result = batch_results[0] if batch_results else None
                lang_valid, lang_cleaned = validate_language(
                    result,
                    set(config.language_labels)
                    | ({"other"} if config.allow_language_other else set()),
                )
                topics_valid, topics_cleaned = validate_topics(
                    result, set(config.topic_labels)
                )

            if not lang_valid or not topics_valid:
                quarantine.add(
                    review_id, task, model_name, result,
                    "language_and_topics validation failed after retry",
                    source_row=row.to_dict(),
                )
                enriched[task] = None
                continue

            # Merge validated language + topics into one result
            result = {
                "language": lang_cleaned["language"],
                "language_confidence": lang_cleaned["confidence"],
                "topics": topics_cleaned["topics"],
                "topics_confidence": topics_cleaned["confidence"],
                "model": config.model,
            }
            model_name_used = config.model

        else:
            logger.warning("Unknown task: %s", task)
            continue

        # Store valid result in cache (only "valid" status stored)
        cache.store(
            review_id, task, model_name_used, text, result, status="valid"
        )
        enriched[task] = result

    return enriched


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run hybrid TEL enrichment pipeline"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/tel_apps.yaml"),
        help="Path to tel_apps.yaml",
    )
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=Path("data/staging"),
        help="Directory containing staged parquet files",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print estimate only, do not enrich",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=25,
        help="Gemini batch size (default 25 for pilot)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit total rows to enrich (first N rows)",
    )
    parser.add_argument(
        "--pilot-per-app",
        type=int,
        default=None,
        help="Stratified pilot: N rows per TEL app (e.g., 50 per app = 200 rows)",
    )
    args = parser.parse_args()

    # 1. Load config
    config = EnrichConfig(args.config)
    logger.info("Enrich config: %s", config)

    # 2. Load staging data
    staging_path = args.staging_dir / "reviews_canonical.parquet"
    df = _load_staging(staging_path)

    # 3. Optional stratified pilot sampling (before cache lookup)
    if args.pilot_per_app is not None:
        pilot_indices: list[int] = []
        for pkg in config.package_ids:
            pkg_rows = df[df["package_id"] == pkg]
            n = min(args.pilot_per_app, len(pkg_rows))
            if n > 0:
                pilot_indices.extend(pkg_rows.head(n).index.tolist())
        df = df.loc[pilot_indices].copy()
        logger.info(
            "Stratified pilot: %d rows (%d per app max across %d TEL apps)",
            len(df), args.pilot_per_app, len(config.package_ids),
        )
    elif args.limit is not None:
        df = df.head(args.limit).copy()
        logger.info("Row limit applied: %d rows", len(df))

    # 4. Determine uncached rows (A3) — uses cache only, no model needed
    cache = EnrichCache(config.cache_path)
    quarantine = Quarantine(config.quarantine_path)

    uncached_indices = []
    for idx, row in df.iterrows():
        review_id = str(row["review_id"])
        text = str(row["content"]) if row["content"] else ""
        needs_enrich = False
        for task in config.tasks:
            model_name = (
                config.local_sentiment_model if task == "sentiment"
                else config.model
            )
            status, _ = cache.lookup(review_id, task, model_name, text)
            if status == "A3":
                needs_enrich = True
                break
        if needs_enrich:
            uncached_indices.append(idx)

    uncached_count = len(uncached_indices)
    logger.info("Cached (A1/A2): %d rows, Uncached (A3): %d rows",
                len(df) - uncached_count, uncached_count)

    # 5. Print estimate before starting
    est = estimate(
        uncached_count, config.tasks, config.rpm, config.rpd,
        batch_size=args.batch_size,
    )
    print_estimate(est)

    if not est["daily_feasible"]:
        logger.error("Daily request limit would be exceeded. Aborting.")
        sys.exit(1)

    if args.dry_run:
        logger.info("Dry-run complete. No enrichment performed.")
        return

    if uncached_count == 0:
        logger.info("No uncached rows. Nothing to enrich.")
        return

    # 6. Initialize models (only when actually enriching)
    # Local sentiment raises RuntimeError if transformers/torch missing
    sentiment_model = LocalSentiment(config.local_sentiment_model)

    api_key = None  # Will use GOOGLE_API_KEY env var
    gemini = GeminiClient(
        model=config.model,
        rpm=config.rpm,
        rpd=config.rpd,
        api_key=api_key,
    )

    # 7. Enrich uncached rows
    logger.info("Starting enrichment of %d rows...", uncached_count)
    enriched_rows: list[dict[str, Any]] = []

    for i, idx in enumerate(uncached_indices):
        row = df.loc[idx]
        result = _enrich_row(
            row, cache, sentiment_model, gemini, config, quarantine
        )
        enriched_rows.append(result)

        if (i + 1) % 50 == 0:
            logger.info("Processed %d/%d rows", i + 1, uncached_count)

    # 7. Merge enriched results back into dataframe
    enriched_df = pd.DataFrame(enriched_rows)
    if not enriched_df.empty:
        # Merge on review_id
        merge_cols = ["review_id"] + [
            c for c in enriched_df.columns if c != "review_id"
        ]
        df_out = df.merge(enriched_df[merge_cols], on="review_id", how="left")
    else:
        df_out = df

    # 8. Write output
    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_parquet(config.output_path, index=False, engine="pyarrow")
    logger.info(
        "Enriched output written to %s (%d rows)",
        config.output_path, len(df_out),
    )

    # 9. Summary
    print("\n" + "=" * 60)
    print("ENRICHMENT COMPLETE")
    print("=" * 60)
    print(f"Total rows: {len(df_out)}")
    print(f"Newly enriched: {uncached_count}")
    print(f"Quarantined: {quarantine.count()}")
    print(f"Cache entries: {cache.count_cached()}")
    print(f"Output: {config.output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
