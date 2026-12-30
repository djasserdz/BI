"""Load and validate enrichment configuration from tel_apps.yaml."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


class EnrichConfig:
    """Parsed enrichment configuration."""

    def __init__(self, config_path: Path | str) -> None:
        self.config_path = Path(config_path)
        with self.config_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        self.package_ids: list[str] = [
            a["id"] for a in raw.get("apps", []) if "id" in a
        ]
        self.app_names: dict[str, str] = {
            a["id"]: a.get("name", a["id"]) for a in raw.get("apps", []) if "id" in a
        }

        enrich = raw.get("enrich", {})
        if not enrich:
            raise ValueError("No 'enrich' section in config/tel_apps.yaml")

        self.model: str = enrich.get("model", "gemini-2.5-flash")
        self.provider: str = enrich.get("provider", "gemini")
        self.local_sentiment_model: str = enrich.get(
            "local_sentiment_model", "alger-ia/dziribert_sentiment"
        )
        self.rpm: int = int(enrich.get("rpm", 15))
        self.rpd: int = int(enrich.get("rpd", 1500))
        self.batch_size: int = int(enrich.get("batch_size", 25))
        # Allow ENRICH_CACHE_PATH env override (e.g., /tmp/enrich_cache.sqlite if btrfs/WAL misbehaves)
        env_cache_path = os.environ.get("ENRICH_CACHE_PATH")
        self.cache_path: Path = Path(
            env_cache_path or enrich.get("cache_path", "data/enrich_cache.sqlite")
        )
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
            "sentiment_labels", ["negative", "neutral", "positive"]
        )
        self.language_labels: list[str] = enrich.get(
            "language_labels",
            ["darija_ar", "darija_lat", "ar_msa", "fr", "en"],
        )
        self.allow_language_other: bool = bool(enrich.get("allow_language_other", False))

        # Remote Gemini task: single merged call returns language + topics
        self.remote_task: str = "language_and_topics"
        self.tasks: list[str] = ["sentiment", "language_and_topics"]

    def __repr__(self) -> str:
        return (
            f"EnrichConfig(model={self.model}, rpm={self.rpm}, rpd={self.rpd}, "
            f"tasks={self.tasks})"
        )
