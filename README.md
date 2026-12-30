# Team_Number_BI_Project

Business intelligence project for DZ Pulse telecom apps data — TEL sector.

## Structure

```
Team_Number_BI_Project/
├── README.md
├── requirements.txt
├── config/
│   └── tel_apps.yaml          # TEL apps config (4 apps, enrichment settings)
├── data/
│   ├── raw/
│   │   ├── archive/           # Source 1: dzpulse_archive (v1/, v2/, apps_reference.csv)
│   │   ├── reviews_inc/       # Source 2: incremental reviews (Dec 1, 2026+)
│   │   ├── daily_metrics/     # Source 3: daily snapshots (JSONL + daily_app_statistics.csv)
│   │   └── peer_daily_metrics/# optional friend-contributed snapshots (quarantined)
│   ├── staging/               # ETL output (Parquet)
│   ├── warehouse/             # DuckDB warehouse (.duckdb)
│   ├── briefs/                # Monthly market briefs (HTML + fact sheet JSON)
│   ├── enrich_cache.sqlite    # AI enrichment cache
│   └── quarantined/           # Invalid enrichment rows
├── scripts/
│   ├── collect_daily_metrics.py   # Source 3 automated collection (cron)
│   └── collect_reviews_inc.py     # Source 2 incremental collection
├── src/
│   ├── etl/                   # ETL pipeline (extract, normalize, validate, load)
│   ├── enrich/                # AI enrichment (sentiment, language, topics)
│   ├── warehouse/             # DuckDB warehouse + KPI SQL queries
│   ├── brief/                 # Monthly market brief generator
│   ├── dashboard/             # Streamlit dashboard
│   └── pipeline.py            # Unified pipeline entry point
└── .env                       # GOOGLE_API_KEY
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GOOGLE_API_KEY="your-key"   # or add to .env
```

## Running the Pipeline

### Full pipeline (ETL → Enrich → Warehouse → Brief)

```bash
cd /home/djasser/Projects/BL
source .venv/bin/activate
export GOOGLE_API_KEY="$(grep GOOGLE_API_KEY .env | cut -d= -f2)"
PYTHONPATH=src python3 -m pipeline
```

### Step-by-step

**1. ETL pipeline** (extract, normalize, validate, load staging):
```bash
PYTHONPATH=src python3 -m etl.run --config config/tel_apps.yaml
```

**2. AI enrichment** (sentiment local + language/topics via Gemini):
```bash
PYTHONPATH=src python3 -m enrich --config config/tel_apps.yaml
```
Options: `--pilot-per-app 25` (test), `--tasks sentiment`, `--tasks language_and_topics`

**3. Data warehouse** (DuckDB star schema):
```bash
PYTHONPATH=src python3 -c "
from warehouse.build import load_from_staging
from pathlib import Path
load_from_staging()
"
```

**4. Monthly brief** (HTML report):
```bash
PYTHONPATH=src python3 -c "
from brief.build import generate_brief
from pathlib import Path
generate_brief()
"
```

**5. Dashboard** (Streamlit):
```bash
PYTHONPATH=src streamlit run src/dashboard/app.py
```

## Data Sources

| Source | Description | Status |
|--------|-------------|--------|
| Source 1: Archive | v1 CSV + v2 JSONL (Jan 2025 – Nov 2026) | ✅ Integrated |
| Source 2: New reviews | `google-play-scraper`, country="dz", incremental | ✅ Script ready |
| Source 3: Daily figures | `daily_app_statistics.csv` (10 days, Dec 20–29) + JSONL snapshots | ✅ Integrated |

## TEL Apps (4)

| App | Package ID |
|-----|-----------|
| Djezzy | com.djezzy.internet |
| My Ooredoo Algeria | com.algeria.selfcare.app.android |
| MobilisCare | dz.mobilis.mcare |
| MY IDOOM | com.at.dz |

## Warehouse Schema (Star Schema)

**Dimensions:**
- `dim_app` — app_key, package_id, app_name, sector
- `dim_date` — date_key, date, year, month, day, day_of_week, is_weekend
- `dim_language` — language_key, language_code
- `dim_topic` — topic_key, topic_code
- `dim_version` — version_key, version_string

**Facts:**
- `fact_reviews` — one row per review (rating, sentiment, app_version, reply_delay, ...)
- `fact_review_topics` — bridge table: review_key → topic_key (multi-topic without double-counting)
- `fact_daily_metrics` — one row per app per day (installs, score, ratings_1..5, ...)

**Design decisions:**
1. Multi-topic reviews: bridge table `fact_review_topics` — count DISTINCT reviews per topic
2. Non-additive measures (installs, score): use latest per day, never sum across days
3. Additive measures (ratings_total, reviews_count): can sum across days

## KPIs (all in SQL)

1. **Satisfaction** — monthly avg rating, net sentiment, app rank 1–4
2. **Unhappy users** — daily % negative + 7-day moving average
3. **Developer answers** — % answered, median response time
4. **Topics** — top 3 topics per month
5. **Fair comparison** — negative reviews per 100,000 installs
6. **Custom KPIs:** network issue ratio, version impact, negative reply coverage

**OLAP operations:** roll-up, drill-down, slice, dice, pivot

## Deliverables

- Private GitHub repo: `Team_Number_BI_Project`
- Invite instructor: `adelfr2009`
- Email link to: `boughida.adil@gmail.com`
- Deadline: Monday, January 4, 2027, at 13:00
- Defense: Tuesday, January 5, 2027, from 8:00

## Repo Contents

- Code + README (install & run instructions)
- Warehouse file (`.duckdb`), already filled
- Monthly brief (PDF or HTML)
- Report (≤5 pages): schema, choices, KPIs with SQL, 3 business insights, member contributions
- 1 page on AI tool usage
