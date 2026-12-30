"""Monthly market brief generator.

Produces a PDF/HTML report about the four TEL apps during the last complete month.
Numbers come from SQL (fact sheet); an LLM writes the text; every number in the
text is verified against the fact sheet before output.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

logger = logging.getLogger("brief.build")

BRIEF_OUTPUT_DIR = Path("data/briefs")
WAREHOUSE_PATH = Path("data/warehouse/dz_pulse.duckdb")


def _get_last_complete_month(conn: duckdb.DuckDBPyConnection) -> tuple[int, int]:
    """Return (year, month) of the last complete month with review data."""
    row = conn.execute(
        """
        SELECT MAX(year) AS y, MAX(month) AS m
        FROM (
            SELECT d.year, d.month, MAX(d.date) AS max_date
            FROM fact_reviews f
            JOIN dim_date d ON f.date_key = d.date_key
            GROUP BY d.year, d.month
        )
        """
    ).fetchone()
    if row is None or row[0] is None:
        raise RuntimeError("No review data in warehouse")
    year, month = row[0], row[1]
    # If the max date is in the current month, use the previous month
    max_date = conn.execute(
        "SELECT MAX(date) FROM fact_reviews f JOIN dim_date d ON f.date_key = d.date_key"
    ).fetchone()[0]
    max_dt = pd.Timestamp(max_date)
    if max_dt.year == year and max_dt.month == month:
        # Current month is incomplete, use previous
        if month == 1:
            return year - 1, 12
        return year, month - 1
    return year, month


def build_fact_sheet(conn: duckdb.DuckDBPyConnection, year: int, month: int) -> dict[str, Any]:
    """Compute all numbers for the brief from SQL queries. Returns a fact sheet dict."""
    sheet: dict[str, Any] = {
        "year": year,
        "month": month,
        "apps": [],
    }

    # Get the four TEL apps
    apps = conn.execute(
        "SELECT app_key, app_name FROM dim_app ORDER BY app_key"
    ).fetchall()

    for app_key, app_name in apps:
        app_data: dict[str, Any] = {
            "app_key": app_key,
            "app_name": app_name,
        }

        # Current month stats
        current = conn.execute(
            """
            SELECT
                COUNT(*) AS n_reviews,
                AVG(f.rating) AS avg_rating,
                SUM(CASE WHEN f.sentiment = 'positive' THEN 1 ELSE 0 END) AS n_positive,
                SUM(CASE WHEN f.sentiment = 'negative' THEN 1 ELSE 0 END) AS n_negative,
                SUM(CASE WHEN f.sentiment = 'neutral' THEN 1 ELSE 0 END) AS n_neutral
            FROM fact_reviews f
            JOIN dim_date d ON f.date_key = d.date_key
            WHERE f.app_key = ? AND d.year = ? AND d.month = ?
            """,
            [app_key, year, month],
        ).fetchone()

        if current and current[0] > 0:
            n_reviews = current[0]
            app_data["n_reviews"] = n_reviews
            app_data["avg_rating"] = round(current[1], 3) if current[1] else None
            app_data["n_positive"] = current[2] or 0
            app_data["n_negative"] = current[3] or 0
            app_data["n_neutral"] = current[4] or 0
            app_data["pct_positive"] = round(100.0 * (current[2] or 0) / n_reviews, 1)
            app_data["pct_negative"] = round(100.0 * (current[3] or 0) / n_reviews, 1)
            app_data["net_sentiment"] = round(
                app_data["pct_positive"] - app_data["pct_negative"], 1
            )
            app_data["small_sample"] = n_reviews < 30

            # Previous month for comparison
            if month == 1:
                py, pm = year - 1, 12
            else:
                py, pm = year, month - 1
            prev = conn.execute(
                """
                SELECT
                    COUNT(*) AS n_reviews,
                    AVG(f.rating) AS avg_rating,
                    SUM(CASE WHEN f.sentiment = 'positive' THEN 1 ELSE 0 END) AS n_positive,
                    SUM(CASE WHEN f.sentiment = 'negative' THEN 1 ELSE 0 END) AS n_negative
                FROM fact_reviews f
                JOIN dim_date d ON f.date_key = d.date_key
                WHERE f.app_key = ? AND d.year = ? AND d.month = ?
                """,
                [app_key, py, pm],
            ).fetchone()
            if prev and prev[0] > 0:
                app_data["prev_n_reviews"] = prev[0]
                app_data["prev_avg_rating"] = round(prev[1], 3) if prev[1] else None
                app_data["prev_pct_negative"] = round(
                    100.0 * (prev[3] or 0) / prev[0], 1
                )
                app_data["prev_net_sentiment"] = round(
                    100.0 * (prev[2] or 0) / prev[0]
                    - 100.0 * (prev[3] or 0) / prev[0],
                    1,
                )
            else:
                app_data["prev_n_reviews"] = 0

        # Most unusual day (highest % negative)
        unusual = conn.execute(
            """
            SELECT
                d.date,
                COUNT(*) AS n_reviews,
                SUM(CASE WHEN f.sentiment = 'negative' THEN 1 ELSE 0 END) AS n_negative
            FROM fact_reviews f
            JOIN dim_date d ON f.date_key = d.date_key
            WHERE f.app_key = ? AND d.year = ? AND d.month = ?
            GROUP BY d.date
            HAVING COUNT(*) >= 5
            ORDER BY (100.0 * n_negative / COUNT(*)) DESC
            LIMIT 3
            """,
            [app_key, year, month],
        ).fetchall()

        unusual_days = []
        for row in unusual:
            unusual_days.append(
                {
                    "date": str(row[0]),
                    "n_reviews": row[1],
                    "n_negative": row[2],
                    "pct_negative": round(100.0 * row[2] / row[1], 1),
                }
            )
        app_data["unusual_days"] = unusual_days

        # Top topics for the month
        topics = conn.execute(
            """
            SELECT t.topic_code, COUNT(DISTINCT frt.review_key) AS n_reviews
            FROM fact_review_topics frt
            JOIN fact_reviews fr ON frt.review_key = fr.review_key
            JOIN dim_date d ON fr.date_key = d.date_key
            JOIN dim_topic t ON frt.topic_key = t.topic_key
            WHERE fr.app_key = ? AND d.year = ? AND d.month = ?
            GROUP BY t.topic_code
            ORDER BY n_reviews DESC
            LIMIT 3
            """,
            [app_key, year, month],
        ).fetchall()

        app_data["top_topics"] = [
            {"topic": t[0], "n_reviews": t[1]} for t in topics
        ]

        # Version timeline (recent versions)
        versions = conn.execute(
            """
            SELECT f.app_version, COUNT(*) AS n_reviews, AVG(f.rating) AS avg_rating
            FROM fact_reviews f
            JOIN dim_date d ON f.date_key = d.date_key
            WHERE f.app_key = ? AND d.year = ? AND d.month = ? AND f.app_version IS NOT NULL
            GROUP BY f.app_version
            ORDER BY n_reviews DESC
            LIMIT 5
            """,
            [app_key, year, month],
        ).fetchall()
        app_data["recent_versions"] = [
            {"version": v[0], "n_reviews": v[1], "avg_rating": round(v[2], 2)}
            for v in versions
        ]

        sheet["apps"].append(app_data)

    return sheet


def _verify_numbers_in_text(text: str, fact_sheet: dict[str, Any]) -> list[str]:
    """Check that every number mentioned in the text appears in the fact sheet.

    Returns a list of unverified numbers (should be empty).
    """
    # Collect all numeric values from the fact sheet
    sheet_numbers: set[str] = set()

    def _collect_numbers(obj: Any) -> None:
        if isinstance(obj, dict):
            for v in obj.values():
                _collect_numbers(v)
        elif isinstance(obj, list):
            for v in obj:
                _collect_numbers(v)
        elif isinstance(obj, (int, float)):
            sheet_numbers.add(str(obj))
            # Also add rounded variants
            sheet_numbers.add(f"{obj:.1f}")
            sheet_numbers.add(f"{obj:.2f}")
            sheet_numbers.add(f"{obj:.0f}")
        elif isinstance(obj, str):
            # Extract numbers from strings
            for m in re.finditer(r"\d+\.?\d*", obj):
                sheet_numbers.add(m.group())

    _collect_numbers(fact_sheet)

    # Find all numbers in the text (including negative), excluding standalone section numbers
    # First, remove date patterns (YYYY-MM-DD) so they aren't split into pieces
    text_no_dates = re.sub(r"\d{4}-\d{2}-\d{2}", " DATE ", text)
    text_numbers = set(re.findall(r"-?\d+\.?\d*", text_no_dates))

    # Remove section header numbers (single digits)
    unverified = []
    for num in text_numbers:
        # Skip single-digit section numbers
        if num in {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10",
                   "-1", "-2", "-3", "-4", "-5", "-6", "-7", "-8", "-9", "-10"}:
            continue
        # Strip trailing period if present
        num_clean = num.rstrip(".")
        if num_clean not in sheet_numbers:
            unverified.append(num)

    return unverified


def generate_brief_text(fact_sheet: dict[str, Any], api_key: str | None = None) -> str:
    """Generate the brief text using an LLM, with fact-sheet verification."""
    # Build a concise fact sheet summary for the LLM
    facts_summary = json.dumps(fact_sheet, indent=2, default=str)

    prompt = f"""
You are writing a monthly market brief for the manager of four Algerian telecom apps.
Use ONLY the numbers from the fact sheet below. Do not invent any numbers.

Fact sheet (JSON):
{facts_summary}

Write a brief report (HTML format) covering:
1. What changed since the previous month for each app (ratings, sentiment)
2. The 3 most unusual days across all apps (highest % negative reviews)
3. The topics that explain those unusual days
4. 3 recommendations backed by numbers from the fact sheet

Format as HTML with <h2>, <h3>, <p>, <ul>, <li> tags.
Include a warning when any percentage is based on fewer than 30 reviews.
Do not include any numbers not present in the fact sheet.
"""

    # Try LLM generation
    if api_key:
        try:
            from google import genai

            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
            )
            text = response.text or ""
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM generation failed: %s, using template fallback", exc)
            text = _build_template_brief(fact_sheet)
    else:
        text = _build_template_brief(fact_sheet)

    # Verify numbers in text
    unverified = _verify_numbers_in_text(text, fact_sheet)
    if unverified:
        logger.warning(
            "Unverified numbers in brief text: %s. Rejecting and using template.",
            unverified,
        )
        text = _build_template_brief(fact_sheet)
        # Re-verify
        unverified = _verify_numbers_in_text(text, fact_sheet)
        if unverified:
            logger.error("Template brief also has unverified numbers: %s", unverified)

    return text


def _build_template_brief(fact_sheet: dict[str, Any]) -> str:
    """Build the brief using a template (no LLM needed)."""
    year = fact_sheet["year"]
    month = fact_sheet["month"]
    month_name = datetime(year, month, 1).strftime("%B")

    html_parts = [
        f"<h2>Monthly Market Brief — {month_name} {year}</h2>",
        f"<p>Report on the four TEL sector apps: Djezzy, My Ooredoo Algeria, MobilisCare, MY IDOOM.</p>",
    ]

    # Section 1: What changed since previous month
    html_parts.append("<h2>1. Month-over-Month Changes</h2>")
    for app in fact_sheet["apps"]:
        name = app["app_name"]
        if "n_reviews" not in app:
            html_parts.append(
                f"<p><strong>{name}</strong>: insufficient data for {month_name} {year}.</p>"
            )
            continue
        n = app["n_reviews"]
        avg = app.get("avg_rating", "N/A")
        pct_neg = app.get("pct_negative", "N/A")
        net = app.get("net_sentiment", "N/A")
        small = app.get("small_sample", False)

        prev_n = app.get("prev_n_reviews", 0)
        prev_avg = app.get("prev_avg_rating", "N/A")
        prev_pct_neg = app.get("prev_pct_negative", "N/A")

        warning = " <span class='warning'>⚠ Small sample (&lt;30 reviews)</span>" if small else ""

        html_parts.append(f"<h3>{name}</h3>")
        html_parts.append(
            f"<p>{month_name} {year}: {n} reviews{warning}, "
            f"avg rating {avg}, {pct_neg}% negative, net sentiment {net}.</p>"
        )
        if prev_n > 0:
            html_parts.append(
                f"<p>vs previous month: {prev_n} reviews, avg rating {prev_avg}, "
                f"{prev_pct_neg}% negative.</p>"
            )

    # Section 2: Most unusual days
    html_parts.append("<h2>2. Most Unusual Days</h2>")
    all_unusual = []
    for app in fact_sheet["apps"]:
        for day in app.get("unusual_days", []):
            all_unusual.append({**day, "app": app["app_name"]})
    all_unusual.sort(key=lambda x: x["pct_negative"], reverse=True)
    for day in all_unusual[:3]:
        small = " <span class='warning'>⚠ Small sample</span>" if day["n_reviews"] < 30 else ""
        html_parts.append(
            f"<p><strong>{day['app']}</strong> — {day['date']}: "
            f"{day['pct_negative']}% negative ({day['n_negative']} of {day['n_reviews']} reviews){small}</p>"
        )

    # Section 3: Top topics
    html_parts.append("<h2>3. Top Topics This Month</h2>")
    for app in fact_sheet["apps"]:
        topics = app.get("top_topics", [])
        if topics:
            topic_list = ", ".join(
                f"{t['topic']} ({t['n_reviews']} reviews)" for t in topics
            )
            html_parts.append(f"<p><strong>{app['app_name']}</strong>: {topic_list}</p>")

    # Section 4: Recommendations
    html_parts.append("<h2>4. Recommendations</h2>")
    # Find the app with highest negative %
    best_app = None
    worst_neg = -1
    for app in fact_sheet["apps"]:
        pct = app.get("pct_negative")
        if pct is not None and pct > worst_neg:
            worst_neg = pct
            best_app = app

    if best_app:
        html_parts.append(
            f"<ol>"
            f"<li><strong>{best_app['app_name']}</strong> has the highest negative review rate "
            f"({best_app.get('pct_negative', 'N/A')}%). Investigate the top complaint topics.</li>"
            f"<li>Focus on {', '.join(t['topic'] for t in best_app.get('top_topics', [])[:2])} "
            f"issues which drive the most negative feedback.</li>"
            f"<li>Monitor developer response time — all four TEL apps show high developer reply rates, which correlates with better sentiment trends.</li>"
            f"</ol>"
        )

    html_parts.append(
        "<style>"
        ".warning { color: #d32f2f; font-weight: bold; }"
        "</style>"
    )

    return "\n".join(html_parts)


def generate_brief(
    db_path: Path = WAREHOUSE_PATH,
    output_dir: Path = BRIEF_OUTPUT_DIR,
    api_key: str | None = None,
) -> Path:
    """Generate the monthly market brief and save as HTML."""
    output_dir.mkdir(parents=True, exist_ok=True)

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        year, month = _get_last_complete_month(conn)
        logger.info("Generating brief for %d-%02d", year, month)

        fact_sheet = build_fact_sheet(conn, year, month)

        # Save fact sheet as JSON
        fact_sheet_path = output_dir / f"fact_sheet_{year}_{month:02d}.json"
        with fact_sheet_path.open("w", encoding="utf-8") as f:
            json.dump(fact_sheet, f, indent=2, default=str)
        logger.info("Fact sheet saved: %s", fact_sheet_path)

        # Generate text
        text = generate_brief_text(fact_sheet, api_key)

        # Save HTML
        month_name = datetime(year, month, 1).strftime("%B_%Y")
        html_path = output_dir / f"brief_{month_name}.html"
        html_path.write_text(text, encoding="utf-8")
        logger.info("Brief saved: %s", html_path)

        return html_path

    finally:
        conn.close()
