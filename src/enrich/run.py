"""Single-command ETL enricher entry point: python -m enrich --config config/tel_apps.yaml"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import random
import sys
import time
from collections import Counter
from typing import Any
from pathlib import Path

import pandas as pd

from enrich.cache import EnrichCache
from enrich.config import EnrichConfig
from enrich.estimator import estimate, print_estimate
from enrich.gemini_client import GeminiClient, QuotaExhaustedError
from enrich.local_sentiment import LocalSentiment
from enrich.openai_client import OpenAICompatibleClient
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

PROMPT_VERSION = "v1"


def _load_staging(staging_path: Path) -> pd.DataFrame:
    """Load staged reviews parquet."""
    if not staging_path.exists():
        raise FileNotFoundError(f"Staging file not found: {staging_path}")
    df = pd.read_parquet(staging_path)
    logger.info("Loaded %d staged reviews from %s", len(df), staging_path)
    return df


def _enrich_sentiment_batch(
    rows: list[tuple[int, pd.Series]],
    cache: EnrichCache,
    sentiment_model: LocalSentiment,
    config: EnrichConfig,
    quarantine: Quarantine,
) -> dict[int, dict[str, Any]]:
    """Enrich sentiment for a batch of rows.

    Returns dict mapping row index -> sentiment result dict.
    Sentiment results are always produced (local model) and never depend on
    remote language/topics enrichment.
    """
    results: dict[int, dict[str, Any]] = {}
    texts: list[str | None] = []
    row_indices: list[int] = []
    row_texts: list[str] = []
    cache_records: list[tuple[str, str, str, str | None, dict[str, Any], str, str]] = []

    for idx, row in rows:
        review_id = str(row["review_id"])
        text = str(row["content"]) if row["content"] else ""
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

        # Cache lookup
        cache_status, cached_result = cache.lookup(
            review_id, "sentiment", config.local_sentiment_model, text,
            prompt_version=PROMPT_VERSION,
        )
        if cache_status == "A1":
            results[idx] = cached_result
            continue
        if cache_status == "A2":
            results[idx] = cached_result
            continue

        # A3 - needs enrichment
        row_indices.append(idx)
        row_texts.append(text)

    if not row_texts:
        return results

    # Batch sentiment prediction
    sentiments = sentiment_model.predict_batch(row_texts, batch_size=32)

    for idx, text, sentiment_result in zip(row_indices, row_texts, sentiments):
        # Look up review_id from original rows
        review_id = ""
        for r_idx, r_row in rows:
            if r_idx == idx:
                review_id = str(r_row["review_id"])
                break

        is_valid, cleaned = validate_sentiment(
            sentiment_result, set(config.sentiment_labels)
        )
        if not is_valid:
            # Retry once
            logger.warning("Sentiment validation failed for %s, retrying", review_id)
            retry_result = sentiment_model.predict_batch([text], batch_size=1)[0]
            is_valid, cleaned = validate_sentiment(
                retry_result, set(config.sentiment_labels)
            )
            if not is_valid:
                quarantine.add(
                    review_id, "sentiment", config.local_sentiment_model,
                    retry_result, "sentiment validation failed after retry",
                )
                results[idx] = {
                    "sentiment": None,
                    "confidence": None,
                    "model": config.local_sentiment_model,
                    "error": "validation_failed",
                    "status": "quarantined",
                    "prompt_version": PROMPT_VERSION,
                }
                continue
            sentiment_result = retry_result

        cleaned["prompt_version"] = PROMPT_VERSION
        results[idx] = cleaned
        cache_records.append((
            review_id, "sentiment", config.local_sentiment_model, text, cleaned,
            "valid", PROMPT_VERSION,
        ))

    # Batch write all valid cache records in one transaction
    cache.store_batch(cache_records)

    return results


def _enrich_language_topics_batch(
    rows: list[tuple[int, pd.Series]],
    cache: EnrichCache,
    gemini: GeminiClient,
    config: EnrichConfig,
    quarantine: Quarantine,
) -> dict[int, dict[str, Any]]:
    """Enrich language_and_topics for a batch of rows via Gemini.

    Returns dict mapping row index -> result dict.
    Each row's result is independent - if one fails, others still succeed.

    Processes texts in smaller batches (config.batch_size) and flushes
    the cache after each successful batch so that quota exhaustion
    doesn't lose already-collected results.
    """
    results: dict[int, dict[str, Any]] = {}
    texts: list[str] = []
    row_meta: list[tuple[int, str, str]] = []  # (idx, review_id, text)

    for idx, row in rows:
        review_id = str(row["review_id"])
        text = str(row["content"]) if row["content"] else ""
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

        # Cache lookup
        cache_status, cached_result = cache.lookup(
            review_id, "language_and_topics", config.model, text,
            prompt_version=PROMPT_VERSION,
        )
        if cache_status == "A1":
            results[idx] = cached_result
            continue
        if cache_status == "A2":
            results[idx] = cached_result
            continue

        # A3 - needs enrichment
        texts.append(text)
        row_meta.append((idx, review_id, text))

    if not texts:
        return results

    batch_size = config.batch_size  # e.g., 25 reviews per API call
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        batch_meta = row_meta[i:i + batch_size]
        batch_cache_records: list[tuple[str, str, str, str | None, dict[str, Any], str, str]] = []

        try:
            batch_results = gemini.enrich_batch(
                batch_texts,
                config.language_labels,
                config.topic_labels,
                config.allow_language_other,
            )
        except QuotaExhaustedError:
            logger.error("Quota exhausted. Stopping language/topics enrichment.")
            # Flush cache for all successfully collected batches so far
            if batch_cache_records:
                cache.store_batch(batch_cache_records)
                logger.info(
                    "Flushed %d cached rows before quota exhaustion.",
                    len(batch_cache_records),
                )
            # Exit cleanly without raising - remaining rows stay uncached
            # and will be handled by fallback enrichment
            break

        for (idx, review_id, text), result in zip(batch_meta, batch_results):
            if result is None:
                quarantine.add(
                    review_id, "language_and_topics", config.model,
                    None, "gemini returned no result",
                )
                results[idx] = {
                    "language": None,
                    "language_confidence": None,
                    "topics": None,
                    "topics_confidence": None,
                    "model": config.model,
                    "error": "no_response",
                    "status": "quarantined",
                    "prompt_version": PROMPT_VERSION,
                }
                continue

            # Validate language
            lang_valid, lang_cleaned = validate_language(
                result,
                set(config.language_labels)
                | ({"other"} if config.allow_language_other else set()),
            )
            # Validate topics
            topics_valid, topics_cleaned = validate_topics(
                result, set(config.topic_labels)
            )

            if not lang_valid or not topics_valid:
                # Retry once
                logger.warning(
                    "language_and_topics validation failed for %s, retrying", review_id
                )
                retry_results = gemini.enrich_batch(
                    [text],
                    config.language_labels,
                    config.topic_labels,
                    config.allow_language_other,
                )
                retry_result = retry_results[0] if retry_results else None
                if retry_result is not None:
                    lang_valid, lang_cleaned = validate_language(
                        retry_result,
                        set(config.language_labels)
                        | ({"other"} if config.allow_language_other else set()),
                    )
                    topics_valid, topics_cleaned = validate_topics(
                        retry_result, set(config.topic_labels)
                    )
                    result = retry_result

            if not lang_valid or not topics_valid:
                quarantine.add(
                    review_id, "language_and_topics", config.model,
                    result, "language_and_topics validation failed after retry",
                )
                results[idx] = {
                    "language": None,
                    "language_confidence": None,
                    "topics": None,
                    "topics_confidence": None,
                    "model": config.model,
                    "error": "validation_failed",
                    "status": "quarantined",
                    "prompt_version": PROMPT_VERSION,
                }
                continue

            # Merge validated language + topics into one result
            merged = {
                "language": lang_cleaned["language"],
                "language_confidence": lang_cleaned["confidence"],
                "topics": topics_cleaned["topics"],
                "topics_confidence": topics_cleaned["confidence"],
                "model": config.model,
                "status": "valid",
                "prompt_version": PROMPT_VERSION,
            }
            results[idx] = merged
            batch_cache_records.append((
                review_id, "language_and_topics", config.model, text, merged,
                "valid", PROMPT_VERSION,
            ))

        # Flush cache after each successful batch
        cache.store_batch(batch_cache_records)

    return results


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
    parser.add_argument(
        "--tasks",
        type=str,
        default=None,
        help="Comma-separated list of tasks to enrich (default: all from config). "
             "Example: --tasks language_and_topics",
    )
    parser.add_argument(
        "--sample-verify",
        type=int,
        default=None,
        help="Run sample verification: collect N rows with the active provider "
        "and compare against already-cached Gemini results for those same "
        "review IDs. Prints agreement/distribution report.",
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

    # 4. Determine which tasks to enrich
    active_tasks: list[str] = (
        [t.strip() for t in args.tasks.split(",")]
        if args.tasks
        else list(config.tasks)
    )
    logger.info("Active tasks: %s", active_tasks)

    # 4.5. Optional sample-verify: compare active provider vs cached Gemini results
    if args.sample_verify is not None:
        _run_sample_verify(
            df=df,
            cache=EnrichCache(config.cache_path),
            config=config,
            sample_size=args.sample_verify,
        )
        return

    # 5. Determine uncached rows (A3) — uses cache only, no model needed
    cache = EnrichCache(config.cache_path)
    quarantine = Quarantine(config.quarantine_path)

    uncached_indices = []
    uncached_by_task: dict[str, list[int]] = {t: [] for t in active_tasks}
    for idx, row in df.iterrows():
        review_id = str(row["review_id"])
        text = str(row["content"]) if row["content"] else ""
        needs_enrich = False
        for task in active_tasks:
            model_name = (
                config.local_sentiment_model if task == "sentiment"
                else config.model
            )
            status, _ = cache.lookup(review_id, task, model_name, text)
            if status == "A3":
                needs_enrich = True
                uncached_by_task[task].append(idx)
        if needs_enrich:
            uncached_indices.append(idx)

    uncached_count = len(uncached_indices)
    logger.info("Cached (A1/A2): %d rows, Uncached (A3): %d rows",
                len(df) - uncached_count, uncached_count)
    for task in active_tasks:
        logger.info("  %s: %d uncached", task, len(uncached_by_task[task]))

    # 5. Print estimate before starting
    est = estimate(
        uncached_count, active_tasks, config.rpm, config.rpd,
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
        logger.info("No uncached rows. Merging cached results into output.")

    # 6. Initialize models (only when actually enriching)
    sentiment_model: LocalSentiment | None = None
    t_sentiment_init = 0.0
    if "sentiment" in active_tasks:
        t0 = time.time()
        sentiment_model = LocalSentiment(config.local_sentiment_model)
        t_sentiment_init = time.time() - t0

    api_key = None  # Will use GOOGLE_API_KEY or NVIDIA_API_KEY env var
    t0 = time.time()
    if config.provider == "openai_compat":
        gemini = OpenAICompatibleClient(
            model=config.model,
            api_key=os.environ.get(
                "NVIDIA_API_KEY", os.environ.get("OPENAI_API_KEY", "")
            ),
            base_url=os.environ.get(
                "OPENAI_BASE_URL", "https://integrate.api.nvidia.com/v1"
            ),
            rpm=config.rpm,
            rpd=config.rpd,
            enable_thinking=False,
        )
    else:
        gemini = GeminiClient(
            model=config.model,
            rpm=config.rpm,
            rpd=config.rpd,
            api_key=api_key,
        )
    t_gemini_init = time.time() - t0

    # 7. Enrich uncached rows
    logger.info("Starting enrichment of %d rows...", uncached_count)

    # Prepare row list for batch processing
    uncached_rows = [(idx, df.loc[idx]) for idx in uncached_indices]

    # Stage 1: Batch sentiment (local, always succeeds)
    sentiment_results: dict[int, dict[str, Any]] = {}
    if "sentiment" in active_tasks and sentiment_model is not None:
        t0 = time.time()
        sentiment_results = _enrich_sentiment_batch(
            uncached_rows, cache, sentiment_model, config, quarantine
        )
        t_sentiment = time.time() - t0
    else:
        t_sentiment = 0.0

    # Stage 2: Batch Gemini (language_and_topics)
    lang_topic_results: dict[int, dict[str, Any]] = {}
    if "language_and_topics" in active_tasks:
        t0 = time.time()
        try:
            lang_topic_results = _enrich_language_topics_batch(
                uncached_rows, cache, gemini, config, quarantine
            )
        except QuotaExhaustedError:
            logger.error(
                "Quota exhausted. Stopping language/topics enrichment. "
                "Cached results have been flushed."
            )
            lang_topic_results = {}
        t_gemini = time.time() - t0
    else:
        t_gemini = 0.0

    # 8. Merge results back into enriched rows — process ALL rows, not just uncached ones
    # Cached rows (A1/A2 for both tasks) are looked up from the cache so they
    # are not left as NaN in the output parquet.
    enriched_rows: list[dict[str, Any]] = []
    for idx in df.index:
        row = df.loc[idx]
        review_id = str(row["review_id"])
        text = str(row["content"]) if row["content"] else ""
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

        merged: dict[str, Any] = {
            "review_id": review_id,
            "text_hash": text_hash,
        }

        # Sentiment result: from batch results if uncached, from cache if A1/A2
        if idx in sentiment_results:
            s_res = sentiment_results[idx]
        else:
            # Fully cached row — look up sentiment from cache
            _s_status, s_cached = cache.lookup(
                review_id, "sentiment", config.local_sentiment_model, text,
                prompt_version=PROMPT_VERSION,
            )
            s_res = s_cached if s_cached else {}

        merged["sentiment"] = s_res.get("sentiment")
        merged["sentiment_confidence"] = s_res.get("confidence")
        merged["sentiment_model"] = s_res.get("model")
        merged["sentiment_error"] = s_res.get("error")
        merged["sentiment_status"] = s_res.get("status", "valid")
        merged["prompt_version"] = PROMPT_VERSION

        # Language + topics result: from batch results if uncached, from cache if A1/A2
        if idx in lang_topic_results:
            lt_res = lang_topic_results[idx]
        else:
            # Fully cached row — look up language_and_topics from cache
            _lt_status, lt_cached = cache.lookup(
                review_id, "language_and_topics", config.model, text,
                prompt_version=PROMPT_VERSION,
            )
            lt_res = lt_cached if lt_cached else {}

        merged["language"] = lt_res.get("language")
        merged["language_confidence"] = lt_res.get("language_confidence")
        merged["topics"] = lt_res.get("topics")
        merged["topics_confidence"] = lt_res.get("topics_confidence")
        merged["model"] = lt_res.get("model")
        merged["error"] = lt_res.get("error")
        merged["status"] = lt_res.get("status", "valid")

        enriched_rows.append(merged)

    # 9. Merge enriched results back into dataframe
    enriched_df = pd.DataFrame(enriched_rows)
    if not enriched_df.empty:
        merge_cols = ["review_id"] + [
            c for c in enriched_df.columns if c != "review_id"
        ]
        df_out = df.merge(enriched_df[merge_cols], on="review_id", how="left")
    else:
        df_out = df

    # 10. Write output
    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_parquet(config.output_path, index=False, engine="pyarrow")
    logger.info(
        "Enriched output written to %s (%d rows)",
        config.output_path, len(df_out),
    )

    # 11. Summary with per-stage timing
    print("\n" + "=" * 60)
    print("ENRICHMENT COMPLETE")
    print("=" * 60)
    print(f"Total rows: {len(df_out)}")
    print(f"Newly enriched: {uncached_count}")
    print(f"Quarantined: {quarantine.count_current_run()}")
    print(f"Cache entries: {cache.count_cached()}")
    print(f"Output: {config.output_path}")
    print()
    print("Per-stage timing:")
    print(f"  Sentiment model init: {t_sentiment_init:.2f}s")
    print(f"  Gemini client init:   {t_gemini_init:.2f}s")
    print(f"  Sentiment inference:  {t_sentiment:.2f}s")
    print(f"  Gemini API calls:     {t_gemini:.2f}s")
    print("=" * 60)


def _run_sample_verify(
    df: pd.DataFrame,
    cache: EnrichCache,
    config: EnrichConfig,
    sample_size: int,
) -> None:
    """Sample-verify: compare active provider vs cached Gemini results.

    Finds rows that already have language_and_topics cached, samples N of them,
    runs the active provider on those texts, and compares the results against
    the cached Gemini output.
    """
    import random

    # Find rows that have language_and_topics cached
    cached_rows = []
    for idx, row in df.iterrows():
        review_id = str(row["review_id"])
        text = str(row["content"]) if row["content"] else ""
        status, cached_result = cache.lookup(
            review_id, "language_and_topics", config.model, text,
            prompt_version=PROMPT_VERSION,
        )
        if status in ("A1", "A2") and cached_result:
            cached_rows.append((idx, row, cached_result))

    if not cached_rows:
        logger.error(
            "No cached language_and_topics results found for sample-verify."
        )
        return

    # Sample N rows
    sample_size = min(sample_size, len(cached_rows))
    sampled = random.sample(cached_rows, sample_size)

    logger.info(
        "Sample verification: %d rows (sampled from %d cached rows)",
        sample_size,
        len(cached_rows),
    )

    # Build provider client
    provider = config.provider
    if provider == "openai_compat":
        client = OpenAICompatibleClient(
            model=config.model,
            api_key=os.environ.get(
                "NVIDIA_API_KEY", os.environ.get("OPENAI_API_KEY", "")
            ),
            base_url=os.environ.get(
                "OPENAI_BASE_URL", "https://integrate.api.nvidia.com/v1"
            ),
            rpm=config.rpm,
            rpd=config.rpd,
        )
    else:
        client = GeminiClient(
            model=config.model,
            rpm=config.rpm,
            rpd=config.rpd,
            api_key=os.environ.get("GOOGLE_API_KEY"),
        )

    # Collect texts for batch processing
    sample_texts = [str(row["content"]) if row["content"] else "" for _, row, _ in sampled]
    sample_ids = [str(row["review_id"]) for _, row, _ in sampled]

    # Run active provider on sampled texts
    batch_results = client.enrich_batch(
        sample_texts,
        config.language_labels,
        config.topic_labels,
        config.allow_language_other,
    )

    # Compare results
    agreement_count = 0
    language_agreement_count = 0
    topics_agreement_count = 0
    total_compared = 0

    lang_dist_gemini: Counter = Counter()
    lang_dist_active: Counter = Counter()
    topics_dist_gemini: Counter = Counter()
    topics_dist_active: Counter = Counter()

    for (idx, row, cached_result), result in zip(sampled, batch_results):
        if result is None:
            logger.warning("No result for %s in sample-verify", review_id)
            continue

        total_compared += 1

        cached_lang = cached_result.get("language")
        cached_topics = cached_result.get("topics", [])

        active_lang = result.get("language")
        active_topics = result.get("topics", [])

        # Language agreement
        if cached_lang == active_lang:
            language_agreement_count += 1
        lang_dist_gemini[cached_lang] += 1
        lang_dist_active[active_lang] += 1

        # Topics agreement (as sets)
        cached_topics_set = set(cached_topics) if cached_topics else set()
        active_topics_set = set(active_topics) if active_topics else set()
        if cached_topics_set == active_topics_set:
            topics_agreement_count += 1
        topics_dist_gemini.update(cached_topics_set)
        topics_dist_active.update(active_topics_set)

        if cached_lang == active_lang and cached_topics_set == active_topics_set:
            agreement_count += 1

    # Print report
    print("\n" + "=" * 60)
    print("SAMPLE VERIFICATION REPORT")
    print("=" * 60)
    print(f"Provider: {config.provider}")
    print(f"Model: {config.model}")
    print(f"Sample size: {total_compared}")
    print()
    print(f"Language agreement: {language_agreement_count}/{total_compared} "
          f"({100.0 * language_agreement_count / max(total_compared, 1):.1f}%%)")
    print(f"Topics agreement: {topics_agreement_count}/{total_compared} "
          f"({100.0 * topics_agreement_count / max(total_compared, 1):.1f}%%)")
    print(f"Overall agreement: {agreement_count}/{total_compared} "
          f"({100.0 * agreement_count / max(total_compared, 1):.1f}%%)")
    print()
    print("Language distribution (Gemini vs Active):")
    all_langs = set(lang_dist_gemini.keys()) | set(lang_dist_active.keys())
    for lang in sorted(all_langs):
        g = lang_dist_gemini.get(lang, 0)
        a = lang_dist_active.get(lang, 0)
        print(f"  {lang:15s}: Gemini={g:3d}, Active={a:3d}")
    print()
    print("Topics distribution (Gemini vs Active):")
    all_topics = set(topics_dist_gemini.keys()) | set(topics_dist_active.keys())
    for topic in sorted(all_topics):
        g = topics_dist_gemini.get(topic, 0)
        a = topics_dist_active.get(topic, 0)
        print(f"  {topic:20s}: Gemini={g:3d}, Active={a:3d}")
    print("=" * 60)
