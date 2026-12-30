"""Streamlit dashboard for DZ Digital Pulse BI project.

Connected to the DuckDB warehouse. Features:
- KPI row
- Trends over time
- Heatmap of topics by app
- Version timeline
- Filters: date, app, language, topic
"""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

logger = logging.getLogger("dashboard")

WAREHOUSE_PATH = Path("data/warehouse/dz_pulse.duckdb")

st.set_page_config(
    page_title="DZ Digital Pulse — TEL Sector Dashboard",
    page_icon="📊",
    layout="wide",
)

st.title("📊 DZ Digital Pulse — TEL Sector")
st.markdown("Decision support system for Algerian telecom mobile apps")


@st.cache_resource
def _get_conn(db_path: str) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(db_path, read_only=True)


@st.cache_data
def load_apps(db_path: str) -> pd.DataFrame:
    conn = _get_conn(db_path)
    return conn.execute("SELECT app_key, app_name, package_id FROM dim_app ORDER BY app_key").fetchdf()


@st.cache_data
def load_reviews(
    db_path: str,
    app_ids: list[int] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    sentiment: str | None = None,
    language: str | None = None,
    topic: str | None = None,
) -> pd.DataFrame:
    conn = _get_conn(db_path)

    query = """
        SELECT
            f.review_key,
            a.app_name,
            d.date,
            d.year,
            d.month,
            f.rating,
            f.sentiment,
            l.language_code AS language,
            f.app_version,
            f.content_length,
            f.has_developer_reply,
            f.reply_delay_hours,
            f.thumbs_up_count
        FROM fact_reviews f
        JOIN dim_app a ON f.app_key = a.app_key
        JOIN dim_date d ON f.date_key = d.date_key
        LEFT JOIN dim_language l ON f.language_key = l.language_key
        WHERE 1=1
    """
    params: list = []

    if app_ids:
        query += " AND f.app_key IN (" + ",".join("?" * len(app_ids)) + ")"
        params.extend(app_ids)

    if start_date:
        query += " AND d.date >= ?"
        params.append(start_date)

    if end_date:
        query += " AND d.date <= ?"
        params.append(end_date)

    if sentiment:
        query += " AND f.sentiment = ?"
        params.append(sentiment)

    if language:
        query += " AND l.language_code = ?"
        params.append(language)

    if topic:
        query += """
            AND f.review_key IN (
                SELECT review_key FROM fact_review_topics frt
                JOIN dim_topic t ON frt.topic_key = t.topic_key
                WHERE t.topic_code = ?
            )
        """
        params.append(topic)

    return conn.execute(query, params).fetchdf()


@st.cache_data
def load_daily_metrics(db_path: str, app_ids: list[int] | None = None) -> pd.DataFrame:
    conn = _get_conn(db_path)
    query = """
        SELECT
            a.app_name,
            d.date,
            dm.installs,
            dm.score,
            dm.ratings_total,
            dm.reviews_count,
            v.version_string AS version
        FROM fact_daily_metrics dm
        JOIN dim_app a ON dm.app_key = a.app_key
        JOIN dim_date d ON dm.date_key = d.date_key
        LEFT JOIN dim_version v ON dm.version_key = v.version_key
        WHERE 1=1
    """
    params: list = []
    if app_ids:
        query += " AND dm.app_key IN (" + ",".join("?" * len(app_ids)) + ")"
        params.extend(app_ids)
    query += " ORDER BY a.app_name, d.date"
    return conn.execute(query, params).fetchdf()


@st.cache_data
def load_topic_heatmap(db_path: str, app_ids: list[int] | None = None) -> pd.DataFrame:
    conn = _get_conn(db_path)
    query = """
        SELECT
            a.app_name,
            t.topic_code,
            COUNT(DISTINCT frt.review_key) AS n_reviews
        FROM fact_review_topics frt
        JOIN fact_reviews f ON frt.review_key = f.review_key
        JOIN dim_app a ON f.app_key = a.app_key
        JOIN dim_topic t ON frt.topic_key = t.topic_key
        WHERE 1=1
    """
    params: list = []
    if app_ids:
        query += " AND f.app_key IN (" + ",".join("?" * len(app_ids)) + ")"
        params.extend(app_ids)
    query += " GROUP BY a.app_name, t.topic_code ORDER BY a.app_name, t.topic_code"
    return conn.execute(query, params).fetchdf()


# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------
st.sidebar.header("Filters")

apps_df = load_apps(str(WAREHOUSE_PATH))
app_options = {row["app_name"]: int(row["app_key"]) for _, row in apps_df.iterrows()}

selected_apps = st.sidebar.multiselect(
    "Apps",
    options=list(app_options.keys()),
    default=list(app_options.keys()),
)
selected_app_ids = [app_options[a] for a in selected_apps]

# Date range
col1, col2 = st.sidebar.columns(2)
with col1:
    start_date = st.date_input("From", value=None)
with col2:
    end_date = st.date_input("To", value=None)

start_str = start_date.isoformat() if start_date else None
end_str = end_date.isoformat() if end_date else None

sentiment_filter = st.sidebar.selectbox(
    "Sentiment", options=["All", "negative", "neutral", "positive"], index=0
)
sentiment_str = None if sentiment_filter == "All" else sentiment_filter

language_filter = st.sidebar.selectbox(
    "Language",
    options=["All", "darija_ar", "darija_lat", "ar_msa", "fr", "en"],
    index=0,
)
language_str = None if language_filter == "All" else language_filter

topic_filter = st.sidebar.selectbox(
    "Topic",
    options=["All", "network", "billing", "ui_ux", "customer_service", "features", "other"],
    index=0,
)
topic_str = None if topic_filter == "All" else topic_filter

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
reviews_df = load_reviews(
    str(WAREHOUSE_PATH),
    app_ids=selected_app_ids,
    start_date=start_str,
    end_date=end_str,
    sentiment=sentiment_str,
    language=language_str,
    topic=topic_str,
)

metrics_df = load_daily_metrics(str(WAREHOUSE_PATH), app_ids=selected_app_ids)
heatmap_df = load_topic_heatmap(str(WAREHOUSE_PATH), app_ids=selected_app_ids)

# ---------------------------------------------------------------------------
# KPI Row
# ---------------------------------------------------------------------------
st.subheader("Key Performance Indicators")

col1, col2, col3, col4 = st.columns(4)

total_reviews = len(reviews_df)
avg_rating = reviews_df["rating"].mean() if "rating" in reviews_df.columns and reviews_df["rating"].notna().any() else 0
pct_negative = (
    (reviews_df["sentiment"] == "negative").mean() * 100
    if "sentiment" in reviews_df.columns and reviews_df["sentiment"].notna().any()
    else 0
)
pct_answered = (
    reviews_df["has_developer_reply"].mean() * 100
    if "has_developer_reply" in reviews_df.columns
    else 0
)

with col1:
    st.metric("Total Reviews", f"{total_reviews:,}")
with col2:
    st.metric("Avg Rating", f"{avg_rating:.2f}" if pd.notna(avg_rating) else "N/A")
with col3:
    st.metric("% Negative", f"{pct_negative:.1f}%")
with col4:
    st.metric("% Answered", f"{pct_answered:.1f}%")

st.divider()

# ---------------------------------------------------------------------------
# Trends over time
# ---------------------------------------------------------------------------
st.subheader("Trends Over Time")

if not reviews_df.empty and "date" in reviews_df.columns:
    reviews_df["date"] = pd.to_datetime(reviews_df["date"])
    daily_sentiment = (
        reviews_df.groupby([reviews_df["date"].dt.date, "app_name"])
        .agg(
            n_reviews=("review_key", "count"),
            avg_rating=("rating", "mean"),
            pct_negative=("sentiment", lambda s: (s == "negative").mean() * 100),
        )
        .reset_index()
    )

    import plotly.express as px

    fig = px.line(
        daily_sentiment,
        x="date",
        y="pct_negative",
        color="app_name",
        title="Daily % Negative Reviews by App",
        labels={"pct_negative": "% Negative", "date": "Date"},
    )
    st.plotly_chart(fig, use_container_width=True)

    fig2 = px.line(
        daily_sentiment,
        x="date",
        y="avg_rating",
        color="app_name",
        title="Daily Average Rating by App",
        labels={"avg_rating": "Avg Rating", "date": "Date"},
    )
    st.plotly_chart(fig2, use_container_width=True)
else:
    st.info("No review data available for the selected filters.")

# ---------------------------------------------------------------------------
# Topic heatmap
# ---------------------------------------------------------------------------
st.subheader("Topic Heatmap by App")

if not heatmap_df.empty:
    import plotly.express as px

    heatmap_pivot = heatmap_df.pivot(index="topic_code", columns="app_name", values="n_reviews").fillna(0)
    fig3 = px.imshow(
        heatmap_pivot,
        labels=dict(x="App", y="Topic", color="Number of Reviews"),
        title="Topic Mentions by App",
        color_continuous_scale="Blues",
        aspect="auto",
    )
    st.plotly_chart(fig3, use_container_width=True)
else:
    st.info("No topic data available. Run AI enrichment to populate topics.")

# ---------------------------------------------------------------------------
# Version timeline
# ---------------------------------------------------------------------------
st.subheader("Version Timeline")

if not reviews_df.empty and "app_version" in reviews_df.columns:
    version_data = (
        reviews_df.dropna(subset=["app_version"])
        .groupby(["app_name", "app_version"])
        .agg(n_reviews=("review_key", "count"), avg_rating=("rating", "mean"))
        .reset_index()
    )
    fig4 = px.scatter(
        version_data,
        x="app_version",
        y="avg_rating",
        size="n_reviews",
        color="app_name",
        title="App Versions — Rating vs Volume",
        labels={"app_version": "Version", "avg_rating": "Avg Rating", "n_reviews": "Reviews"},
    )
    st.plotly_chart(fig4, use_container_width=True)
else:
    st.info("No version data available.")

# ---------------------------------------------------------------------------
# Daily metrics
# ---------------------------------------------------------------------------
st.subheader("Daily App Metrics (Installs & Scores)")

if not metrics_df.empty:
    metrics_df["date"] = pd.to_datetime(metrics_df["date"])
    fig5 = px.line(
        metrics_df,
        x="date",
        y="installs",
        color="app_name",
        title="Installs Over Time by App",
        labels={"installs": "Installs", "date": "Date"},
    )
    st.plotly_chart(fig5, use_container_width=True)

    fig6 = px.line(
        metrics_df,
        x="date",
        y="score",
        color="app_name",
        title="Store Rating Over Time by App",
        labels={"score": "Store Rating", "date": "Date"},
    )
    st.plotly_chart(fig6, use_container_width=True)
else:
    st.info("No daily metrics data available.")

# ---------------------------------------------------------------------------
# Review table sample
# ---------------------------------------------------------------------------
st.subheader("Recent Reviews Sample")
if not reviews_df.empty:
    display_cols = ["app_name", "date", "rating", "sentiment", "language", "content"]
    available_cols = [c for c in display_cols if c in reviews_df.columns]
    st.dataframe(
        reviews_df[available_cols].head(20),
        use_container_width=True,
    )
else:
    st.info("No reviews to display.")

st.caption("Data source: DuckDB warehouse — DZ Digital Pulse BI Project")
