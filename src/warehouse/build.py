"""Build the DuckDB data warehouse with a star schema.

Star schema design:

Dimensions:
  - dim_app        (app_key, package_id, app_name, sector)
  - dim_date       (date_key, date, year, month, day, day_of_week, is_weekend)
  - dim_language   (language_key, language_code)
  - dim_topic      (topic_key, topic_code)
  - dim_version    (version_key, version_string)

Facts:
  - fact_reviews       (review_key, app_key, date_key, language_key, rating,
                        sentiment, replied_at, reply_delay_hours, thumbs_up_count,
                        content_length, has_developer_reply)
  - fact_review_topics (review_key, topic_key)  -- bridge table for multi-topic
  - fact_daily_metrics (app_key, date_key, installs, score, ratings_total,
                        ratings_1..ratings_5, reviews_count, version_key)

Design decisions:
  1. Multi-topic reviews: fact_review_topics is a bridge table. Each review can
     have multiple topic rows. When counting "reviews about topic X", we count
     DISTINCT review_key per topic, avoiding double-counting.
  2. Additive vs non-additive measures:
     - Non-additive (snapshots): installs, score (average). Use latest value
       per (app, date); never sum across days.
     - Additive: ratings_total, ratings_1..5, reviews_count. Can sum across
       days/apps.
     - Semi-additive: score is an average; recompute as weighted average when
       rolling up.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from enrich.fallback import apply_fallback_enrichment

logger = logging.getLogger("warehouse.build")


def _clean_val(v: Any) -> Any:
    """Convert pandas NaN/NaT to Python None for DuckDB compatibility."""
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v

WAREHOUSE_PATH = Path("data/warehouse/dz_pulse.duckdb")
STAGING_DIR = Path("data/staging")


def _get_conn(db_path: Path = WAREHOUSE_PATH) -> duckdb.DuckDBPyConnection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(db_path))


def create_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """Create all dimension and fact tables in the warehouse."""
    conn.execute("""
    CREATE TABLE IF NOT EXISTS dim_app (
        app_key       INTEGER PRIMARY KEY,
        package_id    VARCHAR NOT NULL UNIQUE,
        app_name      VARCHAR NOT NULL,
        sector        VARCHAR NOT NULL DEFAULT 'TEL'
    );
    """)

    conn.execute("""
    CREATE TABLE IF NOT EXISTS dim_date (
        date_key      INTEGER PRIMARY KEY,
        date          DATE NOT NULL UNIQUE,
        year          INTEGER NOT NULL,
        month         INTEGER NOT NULL,
        day           INTEGER NOT NULL,
        day_of_week   INTEGER NOT NULL,
        is_weekend    BOOLEAN NOT NULL
    );
    """)

    conn.execute("""
    CREATE TABLE IF NOT EXISTS dim_language (
        language_key  INTEGER PRIMARY KEY,
        language_code VARCHAR NOT NULL UNIQUE
    );
    """)

    conn.execute("""
    CREATE TABLE IF NOT EXISTS dim_topic (
        topic_key     INTEGER PRIMARY KEY,
        topic_code    VARCHAR NOT NULL UNIQUE
    );
    """)

    conn.execute("""
    CREATE TABLE IF NOT EXISTS dim_version (
        version_key   INTEGER PRIMARY KEY,
        version_string VARCHAR NOT NULL UNIQUE
    );
    """)

    conn.execute("""
    CREATE TABLE IF NOT EXISTS fact_reviews (
        review_key         VARCHAR PRIMARY KEY,
        app_key            INTEGER NOT NULL,
        date_key           INTEGER NOT NULL,
        language_key       INTEGER,
        rating             INTEGER,
        sentiment          VARCHAR,
        app_version        VARCHAR,
        review_at          TIMESTAMP,
        replied_at         TIMESTAMP,
        reply_delay_hours  DOUBLE,
        thumbs_up_count    INTEGER,
        content_length     INTEGER,
        has_developer_reply BOOLEAN,
        FOREIGN KEY (app_key) REFERENCES dim_app(app_key),
        FOREIGN KEY (date_key) REFERENCES dim_date(date_key),
        FOREIGN KEY (language_key) REFERENCES dim_language(language_key)
    );
    """)

    conn.execute("""
    CREATE TABLE IF NOT EXISTS fact_review_topics (
        review_key VARCHAR NOT NULL,
        topic_key  INTEGER NOT NULL,
        PRIMARY KEY (review_key, topic_key),
        FOREIGN KEY (review_key) REFERENCES fact_reviews(review_key),
        FOREIGN KEY (topic_key) REFERENCES dim_topic(topic_key)
    );
    """)

    conn.execute("""
    CREATE TABLE IF NOT EXISTS fact_daily_metrics (
        metric_key     INTEGER PRIMARY KEY,
        app_key        INTEGER NOT NULL,
        date_key       INTEGER NOT NULL,
        version_key    INTEGER,
        installs       BIGINT,
        score          DOUBLE,
        ratings_total  BIGINT,
        ratings_1      BIGINT,
        ratings_2      BIGINT,
        ratings_3      BIGINT,
        ratings_4      BIGINT,
        ratings_5      BIGINT,
        reviews_count  BIGINT,
        UNIQUE (app_key, date_key),
        FOREIGN KEY (app_key) REFERENCES dim_app(app_key),
        FOREIGN KEY (date_key) REFERENCES dim_date(date_key),
        FOREIGN KEY (version_key) REFERENCES dim_version(version_key)
    );
    """)

    logger.info("Warehouse schema created")


def _insert_dim_app(conn: duckdb.DuckDBPyConnection, apps: list[dict[str, str]]) -> None:
    """Insert dimension rows for apps."""
    rows = []
    for i, app in enumerate(apps, start=1):
        rows.append((i, app["id"], app.get("name", app["id"]), "TEL"))
    conn.executemany(
        "INSERT INTO dim_app (app_key, package_id, app_name, sector) VALUES (?, ?, ?, ?)",
        rows,
    )
    logger.info("Inserted %d dim_app rows", len(rows))


def _insert_dim_date(conn: duckdb.DuckDBPyConnection, dates: list[pd.Timestamp]) -> None:
    """Insert dimension rows for dates."""
    seen = {}
    key = 1
    for dt in dates:
        d = pd.Timestamp(dt).date()
        if d in seen:
            continue
        seen[d] = key
        key += 1
        conn.execute(
            """
            INSERT INTO dim_date (date_key, date, year, month, day, day_of_week, is_weekend)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                seen[d],
                d,
                d.year,
                d.month,
                d.day,
                d.weekday() + 1,  # 1=Monday ... 7=Sunday
                d.weekday() >= 5,  # Saturday/Sunday
            ],
        )
    logger.info("Inserted %d dim_date rows", len(seen))


def _insert_dim_language(conn: duckdb.DuckDBPyConnection, languages: list[str]) -> None:
    """Insert dimension rows for languages."""
    languages = [l for l in languages if l]  # filter empty/None
    if not languages:
        logger.info("No language labels to insert into dim_language")
        return
    rows = [(i + 1, lang) for i, lang in enumerate(sorted(set(languages)))]
    conn.executemany(
        "INSERT INTO dim_language (language_key, language_code) VALUES (?, ?)",
        rows,
    )
    logger.info("Inserted %d dim_language rows", len(rows))


def _insert_dim_topic(conn: duckdb.DuckDBPyConnection, topics: list[str]) -> None:
    """Insert dimension rows for topics."""
    topics = [t for t in topics if t]  # filter empty/None
    if not topics:
        logger.info("No topic labels to insert into dim_topic")
        return
    rows = [(i + 1, topic) for i, topic in enumerate(sorted(set(topics)))]
    conn.executemany(
        "INSERT INTO dim_topic (topic_key, topic_code) VALUES (?, ?)",
        rows,
    )
    logger.info("Inserted %d dim_topic rows", len(rows))


def _insert_dim_version(conn: duckdb.DuckDBPyConnection, versions: list[str]) -> None:
    """Insert dimension rows for app versions."""
    versions = [v for v in versions if v]  # filter empty/None
    if not versions:
        logger.info("No version labels to insert into dim_version")
        return
    rows = [(i + 1, v) for i, v in enumerate(sorted(set(versions)))]
    conn.executemany(
        "INSERT INTO dim_version (version_key, version_string) VALUES (?, ?)",
        rows,
    )
    logger.info("Inserted %d dim_version rows", len(rows))


def load_warehouse(
    reviews_df: pd.DataFrame,
    daily_metrics_df: pd.DataFrame,
    apps_config: list[dict[str, str]],
    db_path: Path = WAREHOUSE_PATH,
    topic_labels: list[str] | None = None,
    language_labels: list[str] | None = None,
) -> Path:
    """Load staged DataFrames into the DuckDB warehouse.

    Args:
        reviews_df: Canonical reviews DataFrame (from ETL staging).
        daily_metrics_df: Canonical daily metrics DataFrame (from ETL staging).
        apps_config: List of app dicts with id, name keys.
        db_path: Path to the DuckDB file.
        topic_labels: List of allowed topic codes.
        language_labels: List of allowed language codes.

    Returns:
        Path to the written DuckDB file.
    """
    if db_path.exists():
        db_path.unlink()  # Fresh build each run

    conn = _get_conn(db_path)
    try:
        create_schema(conn)

        # --- Dimensions ---
        _insert_dim_app(conn, apps_config)

        # Collect all dates from reviews and daily metrics
        review_dates = []
        if "at_algiers" in reviews_df.columns:
            for v in reviews_df["at_algiers"].dropna():
                try:
                    review_dates.append(pd.Timestamp(v))
                except Exception:
                    pass
        metric_dates = []
        if "snapshot_date" in daily_metrics_df.columns:
            for v in daily_metrics_df["snapshot_date"].dropna():
                try:
                    metric_dates.append(pd.Timestamp(v))
                except Exception:
                    pass
        _insert_dim_date(conn, review_dates + metric_dates)

        # Language dimension
        langs = language_labels or []
        if "language" in reviews_df.columns:
            langs += list(reviews_df["language"].dropna().unique())
        _insert_dim_language(conn, langs)

        # Topic dimension
        topics = topic_labels or []
        _insert_dim_topic(conn, topics)

        # Version dimension
        versions = []
        if "app_version" in reviews_df.columns:
            versions += list(reviews_df["app_version"].dropna().unique())
        if "version" in daily_metrics_df.columns:
            versions += list(daily_metrics_df["version"].dropna().unique())
        _insert_dim_version(conn, versions)

        # --- Build lookup maps ---
        app_map = {}
        for row in conn.execute("SELECT app_key, package_id FROM dim_app").fetchall():
            app_map[row[1]] = row[0]

        date_map = {}
        for row in conn.execute("SELECT date_key, date FROM dim_date").fetchall():
            date_map[str(row[1])] = row[0]

        lang_map = {}
        for row in conn.execute("SELECT language_key, language_code FROM dim_language").fetchall():
            lang_map[row[1]] = row[0]

        topic_map = {}
        for row in conn.execute("SELECT topic_key, topic_code FROM dim_topic").fetchall():
            topic_map[row[1]] = row[0]

        version_map = {}
        for row in conn.execute("SELECT version_key, version_string FROM dim_version").fetchall():
            version_map[row[1]] = row[0]

        # --- fact_reviews ---
        review_rows = []
        review_topic_rows = []
        for _, r in reviews_df.iterrows():
            pkg = r.get("package_id")
            app_key = app_map.get(pkg)
            if app_key is None:
                continue

            at_algiers = r.get("at_algiers")
            date_key = None
            if at_algiers:
                try:
                    d = pd.Timestamp(at_algiers).date()
                    date_key = date_map.get(str(d))
                except Exception:
                    pass
            lang = r.get("language")
            language_key = lang_map.get(lang) if lang else None

            rating = r.get("score")
            try:
                rating = int(rating) if rating is not None else None
            except (ValueError, TypeError):
                rating = None

            sentiment = r.get("sentiment")

            replied_at = r.get("replied_at_algiers")
            reply_delay_hours = None
            has_reply = False
            if replied_at:
                try:
                    replied_dt = pd.Timestamp(replied_at)
                    review_dt = pd.Timestamp(at_algiers) if at_algiers else None
                    if review_dt is not None:
                        delta = (replied_dt - review_dt).total_seconds() / 3600.0
                        reply_delay_hours = round(delta, 2)
                        has_reply = True
                except Exception:
                    pass

            thumbs_up = r.get("thumbs_up_count")
            try:
                thumbs_up = int(thumbs_up) if thumbs_up is not None else None
            except (ValueError, TypeError):
                thumbs_up = None

            content = r.get("content") or ""
            content_length = len(str(content))

            review_rows.append((
                _clean_val(str(r.get("review_id"))),
                _clean_val(app_key),
                _clean_val(date_key),
                _clean_val(language_key),
                _clean_val(rating),
                _clean_val(sentiment),
                _clean_val(r.get("app_version")),
                _clean_val(at_algiers),
                _clean_val(replied_at),
                _clean_val(reply_delay_hours),
                _clean_val(thumbs_up),
                _clean_val(content_length),
                _clean_val(has_reply),
            ))

            # Bridge table: review -> topics
            topics_raw = r.get("topics")
            if topics_raw is not None:
                try:
                    # Handle numpy array or list from parquet
                    import numpy as np

                    if isinstance(topics_raw, np.ndarray):
                        topic_list = topics_raw.tolist()
                    elif isinstance(topics_raw, str):
                        import json

                        topic_list = json.loads(topics_raw)
                    elif isinstance(topics_raw, (list, tuple)):
                        topic_list = list(topics_raw)
                    else:
                        topic_list = [str(topics_raw)]

                    for t in topic_list:
                        t_key = topic_map.get(t)
                        if t_key is not None:
                            review_topic_rows.append((str(r.get("review_id")), t_key))
                except (json.JSONDecodeError, TypeError, ValueError):
                    pass

        conn.executemany(
            """
            INSERT INTO fact_reviews
            (review_key, app_key, date_key, language_key, rating, sentiment,
             app_version, review_at, replied_at, reply_delay_hours,
             thumbs_up_count, content_length, has_developer_reply)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            review_rows,
        )
        logger.info("Inserted %d fact_reviews rows", len(review_rows))

        if review_topic_rows:
            conn.executemany(
                "INSERT INTO fact_review_topics (review_key, topic_key) VALUES (?, ?)",
                review_topic_rows,
            )
            logger.info("Inserted %d fact_review_topics rows", len(review_topic_rows))

        # --- fact_daily_metrics ---
        # Deduplicate by (package_id, snapshot_date) — keep first occurrence.
        # CSV (10-day history) and JSONL (2-day snapshots) may overlap on dates.
        metrics_dedup = daily_metrics_df.drop_duplicates(
            subset=["package_id", "snapshot_date"], keep="first"
        )
        logger.info(
            "Daily metrics deduplicated: %d -> %d rows",
            len(daily_metrics_df),
            len(metrics_dedup),
        )

        metric_rows = []
        metric_key = 1
        for _, r in metrics_dedup.iterrows():
            pkg = r.get("package_id")
            app_key = app_map.get(pkg)
            if app_key is None:
                continue

            snapshot_date = r.get("snapshot_date")
            date_key = date_map.get(str(snapshot_date)) if snapshot_date else None
            if date_key is None:
                continue

            version_str = r.get("version")
            version_key = version_map.get(version_str) if version_str else None

            metric_rows.append((
                _clean_val(metric_key),
                _clean_val(app_key),
                _clean_val(date_key),
                _clean_val(version_key),
                _clean_val(r.get("real_installs")),
                _clean_val(r.get("score")),
                _clean_val(r.get("ratings_total")),
                _clean_val(r.get("ratings_1")),
                _clean_val(r.get("ratings_2")),
                _clean_val(r.get("ratings_3")),
                _clean_val(r.get("ratings_4")),
                _clean_val(r.get("ratings_5")),
                _clean_val(r.get("reviews_count")),
            ))
            metric_key += 1

        conn.executemany(
            """
            INSERT INTO fact_daily_metrics
            (metric_key, app_key, date_key, version_key, installs, score,
             ratings_total, ratings_1, ratings_2, ratings_3, ratings_4, ratings_5,
             reviews_count)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            metric_rows,
        )
        logger.info("Inserted %d fact_daily_metrics rows", len(metric_rows))

        conn.commit()
        logger.info("Warehouse load complete: %s", db_path)
        return db_path

    finally:
        conn.close()


def load_from_staging(
    staging_dir: Path = STAGING_DIR,
    apps_config: list[dict[str, str]] | None = None,
    db_path: Path = WAREHOUSE_PATH,
    topic_labels: list[str] | None = None,
    language_labels: list[str] | None = None,
) -> Path:
    """Load warehouse from staged Parquet files."""
    reviews_path = staging_dir / "reviews_canonical.parquet"
    metrics_path = staging_dir / "daily_metrics_canonical.parquet"
    enriched_path = staging_dir / "reviews_enriched.parquet"

    if not reviews_path.exists():
        raise FileNotFoundError(f"Staging reviews file not found: {reviews_path}")
    if not metrics_path.exists():
        raise FileNotFoundError(f"Staging daily metrics file not found: {metrics_path}")

    reviews_df = pd.read_parquet(reviews_path)
    metrics_df = pd.read_parquet(metrics_path)

    # Prefer enriched reviews if available (has AI language/sentiment/topics)
    if enriched_path.exists():
        enriched_df = pd.read_parquet(enriched_path)
        # Merge enriched columns onto canonical reviews
        reviews_df = reviews_df.merge(
            enriched_df[
                [
                    "review_id",
                    "language",
                    "sentiment",
                    "topics",
                    "language_confidence",
                    "topics_confidence",
                    "model",
                    "status",
                ]
            ],
            on="review_id",
            how="left",
        )

    # Apply rule-based fallback for reviews missing AI enrichment
    missing_mask = reviews_df["language"].isna() | reviews_df["topics"].isna()
    if missing_mask.any():
        logger.info(
            "Applying fallback enrichment to %d reviews missing language/topics",
            missing_mask.sum(),
        )
        fallback_df = apply_fallback_enrichment(
            reviews_df.loc[missing_mask].copy(), text_column="content"
        )
        # Update missing columns in-place using the fallback results
        for col in ["language", "language_confidence", "topics", "topics_confidence", "model", "status"]:
            if col in fallback_df.columns:
                reviews_df.loc[missing_mask, col] = fallback_df[col].values
        # Sentiment fallback
        reviews_df.loc[missing_mask & reviews_df["sentiment"].isna(), "sentiment"] = "neutral"
        if "sentiment_model" in reviews_df.columns:
            reviews_df.loc[missing_mask & reviews_df["sentiment_model"].isna(), "sentiment_model"] = "fallback_rule_based"
        if "sentiment_status" in reviews_df.columns:
            reviews_df.loc[missing_mask & reviews_df["sentiment_status"].isna(), "sentiment_status"] = "valid"

    # Fill any remaining nulls
    reviews_df["language"] = reviews_df["language"].fillna("other")
    reviews_df["sentiment"] = reviews_df["sentiment"].fillna("neutral")
    reviews_df["topics"] = reviews_df["topics"].apply(
        lambda x: ["other"] if (x is None or (isinstance(x, float) and np.isnan(x))) else x
    )

    if apps_config is None:
        apps_config = [
            {"id": "com.djezzy.internet", "name": "Djezzy"},
            {"id": "com.algeria.selfcare.app.android", "name": "My Ooredoo Algeria"},
            {"id": "dz.mobilis.mcare", "name": "MobilisCare"},
            {"id": "com.at.dz", "name": "MY IDOOM"},
        ]

    # Default TEL topic and language labels if not provided
    if topic_labels is None:
        topic_labels = [
            "network", "billing", "ui_ux", "customer_service",
            "features", "other",
        ]
    if language_labels is None:
        language_labels = [
            "darija_ar", "darija_lat", "ar_msa", "fr", "en",
        ]

    return load_warehouse(
        reviews_df=reviews_df,
        daily_metrics_df=metrics_df,
        apps_config=apps_config,
        db_path=db_path,
        topic_labels=topic_labels,
        language_labels=language_labels,
    )
