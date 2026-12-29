"""Load and validate tel_apps.yaml configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class ProjectConfig:
    """Parsed project configuration from config/tel_apps.yaml."""

    def __init__(self, config_path: Path | str) -> None:
        self.config_path = Path(config_path)
        with self.config_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        self.country: str = raw.get("country", "dz")
        self.apps: list[dict[str, Any]] = raw.get("apps", [])
        self.sources: dict[str, Any] = raw.get("sources", {})
        self.warehouse: dict[str, Any] = raw.get("warehouse", {})

        # Validate frozen TEL apps
        if not self.apps:
            raise ValueError("No apps defined in config/tel_apps.yaml")

        self.package_ids: list[str] = [a["id"] for a in self.apps if "id" in a]
        self.app_names: dict[str, str] = {
            a["id"]: a.get("name", a["id"]) for a in self.apps if "id" in a
        }

    def get_source_path(self, source_name: str) -> Path:
        """Return the filesystem path for a named source."""
        src = self.sources.get(source_name, {})
        path = src.get("path")
        if not path:
            raise ValueError(f"Source '{source_name}' has no 'path' in config")
        return Path(path)

    def __repr__(self) -> str:
        return f"ProjectConfig(apps={self.package_ids}, country={self.country})"
