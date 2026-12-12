"""Reads the dbt marts into model-ready frames. The six target metrics are defined here, once."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import polars as pl


@dataclass(frozen=True)
class Metric:
    name: str
    num: str  # successes column in player_season_level
    den: str  # trials column
    label: str


METRICS: tuple[Metric, ...] = (
    Metric("k_pct", "k", "pa", "K%"),
    Metric("bb_pct", "bb", "pa", "uBB%"),
    Metric("chase", "o_swings", "o_pitches", "Chase%"),
    Metric("z_contact", "z_contacts", "z_swings", "Zone contact%"),
    Metric("hard_hit", "hard_hit", "bbe", "Hard-hit%"),
    Metric("barrel", "barrels", "bbe", "Barrel%"),
)
METRIC_BY_NAME = {m.name: m for m in METRICS}

COUNT_COLUMNS = sorted({c for m in METRICS for c in (m.num, m.den)})


def load_player_seasons(warehouse: Path) -> pl.DataFrame:
    """One row per (batter, season, env) with raw counts, level and age at season midpoint."""
    cols = ", ".join(["batter_id", "season", "level", "env", "age_mid", *COUNT_COLUMNS])
    with duckdb.connect(str(warehouse), read_only=True) as con:
        df: pl.DataFrame = con.sql(f"select {cols} from player_season_level").pl()
    return df


def by_level(rows: pl.DataFrame, level: str) -> pl.DataFrame:
    """Pool a level's rows per (batter, season), e.g. a hitter's IL and PCL time in one season."""
    return (
        rows.filter(pl.col("level") == level)
        .group_by("batter_id", "season")
        .agg(*[pl.col(c).sum() for c in COUNT_COLUMNS], pl.col("age_mid").first())
        .sort("batter_id", "season")
    )


def league_rate(rows: pl.DataFrame, metric: Metric, level: str, season: int) -> float:
    """Pooled rate for a level-season: total successes over total trials."""
    sub = rows.filter((pl.col("level") == level) & (pl.col("season") == season))
    den = float(sub[metric.den].sum())
    if den == 0:
        raise ValueError(f"no {metric.den} for {level} {season}")
    return float(sub[metric.num].sum()) / den
