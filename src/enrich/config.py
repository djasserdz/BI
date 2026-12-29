"""Load and validate enrichment configuration from tel_apps.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class EnrichConfig:
    """Parsed enrichment configuration."""

    def __init__(self, config_path: Path | str) -> None:
        self.config_path = Path(config_path)
        with self.config_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        enrich = raw.get("enrich", {})
        if not enrich:
            raise ValueError("No 'enrich' section in config/tel_apps.yaml")

        self.model: str = enrich.get("model", "gemini-2.5-flash")
        self.local_sentiment_model: str = enrich.get(
            "local_sentiment_model", "alger-ia/dziribert_sentiment"
        )
        self.rpm: int = int(enrich.get("rpm", 15))
        self.rpd: int = int(enrich.get("rpd", 1500))
        self.cache_path: Path = Path(enrich.get("cache_path", "data/enrich_cache.sqlite"))
        self.quarantine_path: Path = Path(
            enrich.get("quarantine_path", "data/quarantined")
        )
        self.staging_path: Path = Path(
            enrich.get("staging_path", "data/staging/reviews_canonical.parquet")
        )
        self.output_path: Path = Path(
            enrich.get("output_path", "data/staging/reviews_enriched.parquet")
        )
        self.topic_labels: list[str] = enrich.get(
            "topic_labels",
            ["network", "billing", "ui_ux", "customer_service", "features", "other"],
        )
        self.sentiment_labels: list[str] = enrich.get(
            "sentiment_labels", ["pos", "neu", "neg"]
        )
        self.language_labels: list[str] = enrich.get(
            "language_labels", ["ar", "fr", "en"]
        )

        self.tasks: list[str] = ["sentiment", "language", "topics"]

    def __repr__(self) -> str:
        return (
            f"EnrichConfig(model={self.model}, rpm={self.rpm}, rpd={self.rpd}, "
            f"tasks={self.tasks})"
        )
