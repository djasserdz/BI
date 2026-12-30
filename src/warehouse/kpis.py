"""KPI SQL queries for the DZ Digital Pulse BI project.

All queries run against the DuckDB warehouse (star schema).
Results include small-sample warnings when < 30 reviews.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb

# ---------------------------------------------------------------------------
# Topic labels for TEL sector (matching config/tel_apps.yaml)
# ---------------------------------------------------------------------------
TEL_TOPICS = [
    "network",
    "billing",
    "ui_ux",
    "customer_service",
    "features",
    "other",
]

# ---------------------------------------------------------------------------
# KPI 1: Satisfaction — monthly avg rating, net sentiment, rank 1–4
# ---------------------------------------------------------------------------
KPI_SATISFACTION = """
WITH monthly AS (
    SELECT
        f.app_key,
        d.year,
        d.month,
        COUNT(*) AS n_reviews,
        AVG(f.rating) AS avg_rating,
        SUM(CASE WHEN f.sentiment = 'positive' THEN 1 ELSE 0 END) AS n_positive,
        SUM(CASE WHEN f.sentiment = 'negative' THEN 1 ELSE 0 END) AS n_negative
    FROM fact_reviews f
    JOIN dim_date d ON f.date_key = d.date_key
    WHERE f.rating IS NOT NULL
    GROUP BY f.app_key, d.year, d.month
),
net_sentiment AS (
    SELECT
        m.*,
        CASE
            WHEN n_reviews = 0 THEN NULL
            ELSE ROUND(
                100.0 * (n_positive - n_negative) / n_reviews, 2
            )
        END AS net_sentiment,
        CASE WHEN n_reviews < 30 THEN true ELSE false END AS small_sample
    FROM monthly m
),
ranked AS (
    SELECT
        ns.*,
        RANK() OVER (PARTITION BY year, month ORDER BY avg_rating DESC) AS app_rank
    FROM net_sentiment ns
)
SELECT
    a.app_name,
    r.year,
    r.month,
    r.n_reviews,
    ROUND(r.avg_rating, 3) AS avg_rating,
    r.net_sentiment,
    r.app_rank,
    r.small_sample
FROM ranked r
JOIN dim_app a ON r.app_key = a.app_key
ORDER BY r.year DESC, r.month DESC, r.app_rank;
"""

# ---------------------------------------------------------------------------
# KPI 2: Unhappy users — daily % negative + 7-day moving average
# ---------------------------------------------------------------------------
KPI_UNHAPPY_USERS = """
WITH daily AS (
    SELECT
        f.app_key,
        d.date,
        COUNT(*) AS n_reviews,
        SUM(CASE WHEN f.sentiment = 'negative' THEN 1 ELSE 0 END) AS n_negative
    FROM fact_reviews f
    JOIN dim_date d ON f.date_key = d.date_key
    WHERE f.sentiment IS NOT NULL
    GROUP BY f.app_key, d.date
),
with_ma AS (
    SELECT
        d.*,
        CASE
            WHEN n_reviews = 0 THEN NULL
            ELSE ROUND(100.0 * n_negative / n_reviews, 2)
        END AS pct_negative,
        CASE WHEN n_reviews < 30 THEN true ELSE false END AS small_sample,
        AVG(CASE
                WHEN n_reviews = 0 THEN NULL
                ELSE 100.0 * n_negative / n_reviews
            END) OVER (
                PARTITION BY app_key
                ORDER BY d.date
                ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
            ) AS pct_negative_7d_ma
    FROM daily d
)
SELECT
    a.app_name,
    w.date,
    w.n_reviews,
    w.n_negative,
    w.pct_negative,
    ROUND(w.pct_negative_7d_ma, 2) AS pct_negative_7d_ma,
    w.small_sample
FROM with_ma w
JOIN dim_app a ON w.app_key = a.app_key
ORDER BY a.app_name, w.date;
"""

# ---------------------------------------------------------------------------
# KPI 3: Developer answers — % answered, median response time
# ---------------------------------------------------------------------------
KPI_DEVELOPER_ANSWERS = """
SELECT
    a.app_name,
    COUNT(*) AS n_reviews,
    SUM(CASE WHEN f.has_developer_reply THEN 1 ELSE 0 END) AS n_answered,
    CASE
        WHEN COUNT(*) = 0 THEN NULL
        ELSE ROUND(100.0 * SUM(CASE WHEN f.has_developer_reply THEN 1 ELSE 0 END) / COUNT(*), 2)
    END AS pct_answered,
    CASE WHEN COUNT(*) < 30 THEN true ELSE false END AS small_sample,
    ROUND(
        APPROX_QUANTILE(f.reply_delay_hours, 0.5), 2
    ) AS median_reply_delay_hours
FROM fact_reviews f
JOIN dim_app a ON f.app_key = a.app_key
GROUP BY a.app_key, a.app_name
ORDER BY a.app_name;
"""

# ---------------------------------------------------------------------------
# KPI 4: Topics — top 3 topics per month
# ---------------------------------------------------------------------------
KPI_TOPICS = """
WITH monthly_topics AS (
    SELECT
        d.year,
        d.month,
        t.topic_code,
        COUNT(DISTINCT frt.review_key) AS n_reviews
    FROM fact_review_topics frt
    JOIN fact_reviews fr ON frt.review_key = fr.review_key
    JOIN dim_date d ON fr.date_key = d.date_key
    JOIN dim_topic t ON frt.topic_key = t.topic_key
    GROUP BY d.year, d.month, t.topic_code
),
ranked AS (
    SELECT
        mt.*,
        RANK() OVER (PARTITION BY year, month ORDER BY n_reviews DESC) AS topic_rank
    FROM monthly_topics mt
)
SELECT
    r.year,
    r.month,
    r.topic_code,
    r.n_reviews,
    r.topic_rank,
    CASE WHEN r.n_reviews < 30 THEN true ELSE false END AS small_sample
FROM ranked r
WHERE r.topic_rank <= 3
ORDER BY r.year DESC, r.month DESC, r.topic_rank;
"""

# ---------------------------------------------------------------------------
# KPI 5: Fair comparison — negative reviews per 100,000 installs
# ---------------------------------------------------------------------------
KPI_FAIR_COMPARISON = """
WITH latest_metrics AS (
    -- Use the latest daily metric per app (installs is non-additive snapshot)
    SELECT dm.app_key, dm.installs, dm.date_key
    FROM fact_daily_metrics dm
    QUALIFY ROW_NUMBER() OVER (PARTITION BY dm.app_key ORDER BY dm.date_key DESC) = 1
),
negative_reviews AS (
    SELECT
        f.app_key,
        COUNT(*) AS n_negative
    FROM fact_reviews f
    WHERE f.sentiment = 'negative'
    GROUP BY f.app_key
)
SELECT
    a.app_name,
    lm.installs,
    nr.n_negative,
    CASE
        WHEN lm.installs = 0 OR lm.installs IS NULL THEN NULL
        ELSE ROUND(100000.0 * nr.n_negative / lm.installs, 2)
    END AS negative_per_100k_installs,
    CASE WHEN nr.n_negative < 30 THEN true ELSE false END AS small_sample
FROM latest_metrics lm
JOIN dim_app a ON lm.app_key = a.app_key
LEFT JOIN negative_reviews nr ON lm.app_key = nr.app_key
ORDER BY negative_per_100k_installs DESC NULLS LAST;
"""

# ---------------------------------------------------------------------------
# KPI 6: Custom KPIs for TEL sector
# ---------------------------------------------------------------------------

# Custom KPI 6a: Network issues ratio — network topic mentions per 1,000 reviews
KPI_NETWORK_ISSUE_RATIO = """
WITH network_reviews AS (
    SELECT
        f.app_key,
        COUNT(DISTINCT frt.review_key) AS n_network_reviews
    FROM fact_review_topics frt
    JOIN fact_reviews f ON frt.review_key = f.review_key
    JOIN dim_topic t ON frt.topic_key = t.topic_key
    WHERE t.topic_code = 'network'
    GROUP BY f.app_key
),
total_reviews AS (
    SELECT app_key, COUNT(*) AS n_total
    FROM fact_reviews
    GROUP BY app_key
)
SELECT
    a.app_name,
    tr.n_total,
    nr.n_network_reviews,
    CASE
        WHEN tr.n_total = 0 THEN NULL
        ELSE ROUND(1000.0 * nr.n_network_reviews / tr.n_total, 2)
    END AS network_issues_per_1000_reviews,
    CASE WHEN tr.n_total < 30 THEN true ELSE false END AS small_sample
FROM total_reviews tr
JOIN dim_app a ON tr.app_key = a.app_key
LEFT JOIN network_reviews nr ON tr.app_key = nr.app_key
ORDER BY network_issues_per_1000_reviews DESC NULLS LAST;
"""

# Custom KPI 6b: Update impact — avg rating change between consecutive versions
KPI_VERSION_IMPACT = """
WITH version_ratings AS (
    SELECT
        f.app_key,
        f.app_version,
        COUNT(*) AS n_reviews,
        AVG(f.rating) AS avg_rating,
        MIN(f.review_at) AS first_review_at
    FROM fact_reviews f
    WHERE f.rating IS NOT NULL AND f.app_version IS NOT NULL
    GROUP BY f.app_key, f.app_version
),
version_ranked AS (
    SELECT
        vr.*,
        ROW_NUMBER() OVER (PARTITION BY app_key ORDER BY first_review_at) AS version_order,
        LAG(avg_rating) OVER (PARTITION BY app_key ORDER BY first_review_at) AS prev_avg_rating
    FROM version_ratings vr
)
SELECT
    a.app_name,
    vr.app_version,
    vr.n_reviews,
    ROUND(vr.avg_rating, 3) AS avg_rating,
    ROUND(vr.prev_avg_rating, 3) AS prev_version_avg_rating,
    CASE
        WHEN vr.prev_avg_rating IS NULL THEN NULL
        ELSE ROUND(vr.avg_rating - vr.prev_avg_rating, 3)
    END AS rating_change,
    CASE WHEN vr.n_reviews < 30 THEN true ELSE false END AS small_sample
FROM version_ranked vr
JOIN dim_app a ON vr.app_key = a.app_key
WHERE vr.prev_avg_rating IS NOT NULL
ORDER BY a.app_name, vr.version_order;
"""

# Custom KPI 6c: Reply coverage trend — % of negative reviews answered per month
KPI_NEGATIVE_REPLY_COVERAGE = """
SELECT
    a.app_name,
    d.year,
    d.month,
    COUNT(*) AS n_negative_reviews,
    SUM(CASE WHEN f.has_developer_reply THEN 1 ELSE 0 END) AS n_negative_answered,
    CASE
        WHEN COUNT(*) = 0 THEN NULL
        ELSE ROUND(100.0 * SUM(CASE WHEN f.has_developer_reply THEN 1 ELSE 0 END) / COUNT(*), 2)
    END AS pct_negative_answered,
    CASE WHEN COUNT(*) < 30 THEN true ELSE false END AS small_sample
FROM fact_reviews f
JOIN dim_app a ON f.app_key = a.app_key
JOIN dim_date d ON f.date_key = d.date_key
WHERE f.sentiment = 'negative'
GROUP BY a.app_key, a.app_name, d.year, d.month
ORDER BY a.app_name, d.year DESC, d.month DESC;
"""

# ---------------------------------------------------------------------------
# OLAP operations
# ---------------------------------------------------------------------------

# OLAP Roll-up: aggregate reviews by year -> quarter -> month (hierarchical)
OLAP_ROLLUP = """
SELECT
    d.year,
    d.month,
    COUNT(*) AS n_reviews,
    AVG(f.rating) AS avg_rating,
    SUM(CASE WHEN f.sentiment = 'negative' THEN 1 ELSE 0 END) AS n_negative
FROM fact_reviews f
JOIN dim_date d ON f.date_key = d.date_key
GROUP BY ROLLUP (d.year, d.month)
ORDER BY d.year, d.month;
"""

# OLAP Drill-down: from app -> version -> specific ratings distribution
OLAP_DRILLDOWN = """
SELECT
    a.app_name,
    f.app_version,
    f.rating,
    COUNT(*) AS n_reviews
FROM fact_reviews f
JOIN dim_app a ON f.app_key = a.app_key
WHERE f.rating IS NOT NULL AND f.app_version IS NOT NULL
GROUP BY a.app_name, f.app_version, f.rating
ORDER BY a.app_name, f.app_version, f.rating;
"""

# OLAP Slice: select one dimension value (e.g., only negative reviews in 2026)
OLAP_SLICE = """
SELECT
    a.app_name,
    d.month,
    COUNT(*) AS n_negative_reviews
FROM fact_reviews f
JOIN dim_app a ON f.app_key = a.app_key
JOIN dim_date d ON f.date_key = d.date_key
WHERE f.sentiment = 'negative' AND d.year = 2026
GROUP BY a.app_name, d.month
ORDER BY a.app_name, d.month;
"""

# OLAP Dice: select a sub-cube (e.g., specific apps, specific months, specific sentiment)
OLAP_DICE = """
SELECT
    a.app_name,
    d.year,
    d.month,
    f.sentiment,
    COUNT(*) AS n_reviews
FROM fact_reviews f
JOIN dim_app a ON f.app_key = a.app_key
JOIN dim_date d ON f.date_key = d.date_key
WHERE a.app_name IN ('Djezzy', 'My Ooredoo Algeria')
  AND d.year = 2026
  AND d.month IN (11, 12)
  AND f.sentiment IN ('negative', 'positive')
GROUP BY a.app_name, d.year, d.month, f.sentiment
ORDER BY a.app_name, d.year, d.month, f.sentiment;
"""

# OLAP Pivot: crosstab of sentiment by app
OLAP_PIVOT = """
SELECT
    a.app_name,
    SUM(CASE WHEN f.sentiment = 'positive' THEN 1 ELSE 0 END) AS n_positive,
    SUM(CASE WHEN f.sentiment = 'neutral' THEN 1 ELSE 0 END) AS n_neutral,
    SUM(CASE WHEN f.sentiment = 'negative' THEN 1 ELSE 0 END) AS n_negative,
    COUNT(*) AS n_total
FROM fact_reviews f
JOIN dim_app a ON f.app_key = a.app_key
GROUP BY a.app_name
ORDER BY a.app_name;
"""

# ---------------------------------------------------------------------------
# Execute helper
# ---------------------------------------------------------------------------


def run_kpi(conn: duckdb.DuckDBPyConnection, sql: str) -> Any:
    """Execute a KPI SQL query and return results as a list of dicts."""
    result = conn.execute(sql).fetchdf()
    return result.to_dict("records")


def run_all_kpis(db_path: str = "data/warehouse/dz_pulse.duckdb") -> dict[str, Any]:
    """Run all KPIs and return results keyed by KPI name."""
    conn = duckdb.connect(db_path, read_only=True)
    try:
        results = {
            "kpi_satisfaction": run_kpi(conn, KPI_SATISFACTION),
            "kpi_unhappy_users": run_kpi(conn, KPI_UNHAPPY_USERS),
            "kpi_developer_answers": run_kpi(conn, KPI_DEVELOPER_ANSWERS),
            "kpi_topics": run_kpi(conn, KPI_TOPICS),
            "kpi_fair_comparison": run_kpi(conn, KPI_FAIR_COMPARISON),
            "kpi_network_issue_ratio": run_kpi(conn, KPI_NETWORK_ISSUE_RATIO),
            "kpi_version_impact": run_kpi(conn, KPI_VERSION_IMPACT),
            "kpi_negative_reply_coverage": run_kpi(conn, KPI_NEGATIVE_REPLY_COVERAGE),
            "olap_rollup": run_kpi(conn, OLAP_ROLLUP),
            "olap_drilldown": run_kpi(conn, OLAP_DRILLDOWN),
            "olap_slice": run_kpi(conn, OLAP_SLICE),
            "olap_dice": run_kpi(conn, OLAP_DICE),
            "olap_pivot": run_kpi(conn, OLAP_PIVOT),
        }
        return results
    finally:
        conn.close()
