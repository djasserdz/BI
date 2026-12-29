# AI Tools Usage Note (1-Page)

**Project:** Team_Number_BI_Project — DZ Pulse Telecom BI
**Agent:** AI coding assistant (multi-step implementation)
**Date:** 2026-12-29

---

## How AI Tools Were Used

The agent was used to:

1. **Scaffold the project structure** — directories, `README.md`, `requirements.txt`, `config/tel_apps.yaml`, stub collection scripts.
2. **Implement Source 2 collection** (`scripts/collect_reviews_inc.py`) — `google-play-scraper` with `country="dz"`, polite sleep delays, checkpoint/dedup logic.
3. **Implement Source 3 collection** (`scripts/collect_daily_metrics.py`) — daily Play Store snapshots, JSONL append, idempotent per-day skip.
4. **Schedule Source 3** — systemd user timer (cron unavailable on this host) plus `crontab.daily_metrics` fallback.
5. **Build the ETL pipeline** (`src/etl/`) — extract/normalize/deduplicate/validate/load, single-command entry point `python -m etl.run --config config/tel_apps.yaml`.
6. **Git workflow** — renamed `master` → `main`, feature branches per change, pushed to GitHub (`djasserdz/BI`).

---

## Bugs Introduced & Fixes (Running Log)

### Step 1 — Project Structure & Collection Scripts

| # | Bug | Root Cause | Fix |
|---|-----|-----------|-----|
| 1 | `TypeError: strptime() argument 1 must be str, not datetime.date` | PyYAML parses `2026-12-01` as a `datetime.date` object, not a string | Added type check: if value has `.strftime`, build `datetime` from `.year/.month/.day`; otherwise use `strptime` |
| 2 | `NameError` on `start_date_str` | Renamed variable to `start_date_val` but left the old name in an f-string | Updated the print statement to reference the new variable name |
| 3 | No `pip` available on system Python 3.14 | Minimal Python installation without `pip` module | Used `uv` to create `.venv` and install all dependencies (`google-play-scraper`, `duckdb`, `pandas`, `pyyaml`, `requests`, `python-dateutil`, `pyarrow`) |
| 4 | `crontab` command not found | No cron daemon installed on this Linux host | Set up a **systemd user timer** (`collect_daily_metrics.timer` + `.service`) via `systemctl --user`; also created `crontab.daily_metrics` as fallback |
| 5 | `systemctl` blocked (non-root user) | Running as user `djasser`, not root | Used `systemctl --user` for user-scoped timer (active, triggers daily at midnight CET) |
| 6 | MobilisCare v1 CSV absence | Spec says "allow MobilisCare to be absent" | Extraction code logs a warning and continues gracefully if `v1/reviews_dz.mobilis.mcare.csv` is missing (file actually exists, but the path is handled defensively) |
| 7 | Duplicate review IDs on re-runs | Checkpoint stores last timestamp; re-paging could re-fetch the same reviews | Dedup by `review_id`, keeping the record with the latest `at` timestamp. Verified: 0 duplicates on 2nd run; line counts unchanged (96 / 91 / 39 / 29) |

### Step 2 — ETL Pipeline (`src/etl/`)

| # | Bug | Root Cause | Fix |
|---|-----|-----------|-----|
| 8 | BOM byte in v1 CSV | `reviews_*.csv` files start with UTF-8 BOM (`﻿review_id`) | Opened files with `encoding="utf-8-sig"` to strip the BOM automatically |
| 9 | v2 JSONL nested `app.package` field | v2 stores package under `rec["app"]["package"]`, not flat | Used safe nested `.get()` chain: `rec.get("app", {}).get("package")`; skipped records whose package isn't one of the 4 frozen TEL IDs |
| 10 | `__import__()` calls in `validate.py` | Used `__import__("datetime").datetime` and `__import__("zoneinfo").ZoneInfo` inline | Refactored to proper top-level imports: `from datetime import datetime`, `from zoneinfo import ZoneInfo` |
| 11 | v1 vs v2 timestamp offset mismatch | v1 `DD/MM/YYYY HH:MM:SS` is Africa/Algiers local time; v2 `created_at` is Unix epoch UTC | Both converted to canonical Africa/Algiers ISO-8601 via `ZoneInfo("Africa/Algiers")`. v1: `strptime("%d/%m/%Y %H:%M:%S")` then `.replace(tzinfo=ALGIERS_TZ)`. v2: `datetime.fromtimestamp(..., tz=UTC).astimezone(ALGIERS_TZ)` |
| 12 | 1,292 duplicate review IDs across sources | Same reviews exist in v1, v2, and Source 2 incremental | Dedup by `review_id`, keeping the record with the latest `at_algiers`. Result: 22,439 → 21,147 records |
| 13 | `pyarrow` missing for Parquet output | `load.py` uses `df.to_parquet(engine="pyarrow")` but `pyarrow` wasn't installed | Installed `pyarrow` via `uv pip install --python .venv/bin/python pyarrow`; added to `requirements.txt` |
| 14 | `collected_at_utc` timezone handling | Source 3 writes UTC ISO-8601; ETL normalizes review timestamps to Algiers | By design: `collected_at_utc` stays UTC, `at_algiers`/`replied_at_algiers` are in Africa/Algiers. Documented in README. |

---

## Key Lessons for Defense

1. **Always check YAML type coercion** — PyYAML turns `YYYY-MM-DD` into `date` objects; validate types before parsing.
2. **BOM bytes break CSV parsing** — use `utf-8-sig` encoding for CSVs exported from Windows tools.
3. **Timezone normalization must be explicit** — v1 (Algiers local) and v2 (Unix UTC) required different parse paths to converge on Africa/Algiers.
4. **Dedup before validate** — running quality gates on 22,439 raw records vs 21,147 deduped records changes violation counts; always dedup first.
5. **systemd user timers work when cron doesn't** — `systemctl --user` is a reliable fallback on restricted Linux hosts.

---

## Files Modified

- `config/tel_apps.yaml` — 4 frozen TEL targets
- `scripts/collect_reviews_inc.py` — checkpoint + dedup logic
- `scripts/collect_daily_metrics.py` — daily snapshot collection
- `src/etl/` (8 files) — full ETL pipeline
- `.gitignore` — added `data/staging/`
- `requirements.txt` — added `pyarrow`
- `README.md` — ETL docs, git workflow, peer data policy
- `AI_TOOLS_NOTE.md` — this file
