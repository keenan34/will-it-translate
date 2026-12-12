from __future__ import annotations

from pathlib import Path
from typing import Any

from wit.config import Config, load_config

REPO = Path(__file__).resolve().parents[1]


def config_for(tmp: Path, **ingest: Any) -> Config:
    """The repo config with every path under `tmp` and optional ingest overrides."""
    cfg = load_config(REPO / "config.yaml")
    paths = cfg.paths.model_copy(
        update={
            "raw": tmp / "raw",
            "warehouse": tmp / "warehouse.duckdb",
            "reports": tmp / "reports",
            "dbt_project": REPO / "dbt",
        }
    )
    return cfg.model_copy(update={"paths": paths, "ingest": cfg.ingest.model_copy(update=ingest)})
