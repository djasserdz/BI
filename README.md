# Team_Number_BI_Project

Business intelligence project for DZ Pulse telecom apps data.

## Structure

```
Team_Number_BI_Project/
├── README.md
├── requirements.txt
├── config/
│   └── tel_apps.yaml
├── data/
│   ├── raw/
│   │   ├── archive/              # extracted dzpulse_archive (v1/, v2/, apps_reference.csv)
│   │   ├── reviews_inc/          # Source 2 incremental pulls (Dec 1, 2026+)
│   │   ├── daily_metrics/        # Source 3 automated snapshots (country="dz")
│   │   └── peer_daily_metrics/   # optional friend-contributed snapshots (quarantined)
│   └── warehouse/
│       └── dz_pulse.duckdb
├── scripts/
│   ├── collect_reviews_inc.py
│   └── collect_daily_metrics.py
└── src/
    └── etl/
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data sources

- **Source 1 (archive):** `data/raw/archive/` — extracted `dzpulse_archive` with `v1/`, `v2/`, and `apps_reference.csv`.
- **Source 2 (reviews incremental):** `data/raw/reviews_inc/` — populated by `scripts/collect_reviews_inc.py`.
- **Source 3 (daily metrics):** `data/raw/daily_metrics/` — automated snapshots for `country="dz"`, populated by `scripts/collect_daily_metrics.py`.
- **Peer daily metrics:** `data/raw/peer_daily_metrics/` — optional friend-contributed snapshots (quarantined).
- **Warehouse:** `data/warehouse/dz_pulse.duckdb` — DuckDB warehouse built by the ETL in `src/etl/`.
