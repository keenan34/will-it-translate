"""Runs the dbt project with values from config.yaml, so thresholds live in one place."""

from __future__ import annotations

import json
import os
from pathlib import Path

from dbt.cli.main import dbtRunner

from wit.config import Config


def dbt_vars(cfg: Config, raw_root: Path) -> dict[str, object]:
    return {
        "raw_root": str(raw_root.resolve()),
        "hard_hit_ev": cfg.thresholds.hard_hit_ev,
        "age_reference_mmdd": cfg.thresholds.age_reference_mmdd,
        "reconcile_tolerance_pts": cfg.quality.reconcile_tolerance_pts,
        "min_game_coverage": cfg.quality.min_game_coverage,
        "null_ev_share_warn": cfg.quality.null_ev_share_warn,
        "null_ev_share_error": cfg.quality.null_ev_share_error,
        "max_season_drop": cfg.quality.max_season_drop,
        "min_bbe_for_ev_check": cfg.quality.min_bbe_for_ev_check,
    }


def dbt_build(
    cfg: Config,
    raw_root: Path | None = None,
    warehouse: Path | None = None,
    artifacts: Path | None = None,
) -> bool:
    """`dbt build` (models + tests). Overrides let tests point it at fixtures and a temp DB."""
    project = cfg.paths.dbt_project.resolve()
    warehouse = (warehouse or cfg.paths.warehouse).resolve()
    artifacts = (artifacts or project).resolve()
    warehouse.parent.mkdir(parents=True, exist_ok=True)
    os.environ["WIT_WAREHOUSE"] = str(warehouse)
    args = [
        "build",
        "--project-dir", str(project),
        "--profiles-dir", str(project),
        "--target-path", str(artifacts / "target"),
        "--log-path", str(artifacts / "logs"),
        "--vars", json.dumps(dbt_vars(cfg, raw_root or cfg.paths.raw)),
    ]  # fmt: skip
    return bool(dbtRunner().invoke(args).success)
