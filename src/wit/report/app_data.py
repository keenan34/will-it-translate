"""The data behind the "pick your team" page: every AAA team and hitter, as one JSON file.

Built from the registered all-teams forecast, so the page shows exactly the registered numbers.
Rates keep the CSV's 4 decimals: rounding again could move a displayed 1-decimal percentage.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from wit.features.build import METRICS
from wit.report.projections import HIGHER_IS_BETTER, PLAIN_NAMES

LEAGUES = {"International League": "IL", "Pacific Coast League": "PCL"}
VALUES = ("aaa_trials", "aaa_rate", "proj_median", "proj_p10", "proj_p90")


def team_info(raw: Path, season: int) -> pl.DataFrame:
    """AAA clubs with league and MLB parent organization, from the cached Stats API teams."""
    root = raw / "statsapi" / "teams"
    aaa = pl.read_parquet(root / "level=aaa" / f"season={season}.parquet")
    mlb = pl.read_parquet(root / "level=mlb" / f"season={season}.parquet").select(
        pl.col("team_id").alias("parent_org_id"),
        pl.col("name").alias("org_name"),
        pl.col("abbreviation").alias("org"),
    )
    return (
        aaa.join(mlb, on="parent_org_id", how="left")
        .select(
            pl.col("abbreviation").alias("abbr"),
            "name",
            pl.col("league_name").replace_strict(LEAGUES).alias("league"),
            "org",
            "org_name",
        )
        .sort("org_name")
    )


def _num(x: float | int | None) -> float | int | None:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return x


def build_app_data(
    proj: pl.DataFrame, rosters: pl.DataFrame, teams: pl.DataFrame, meta: dict[str, Any]
) -> dict[str, Any]:
    """`proj` is the registered all-teams CSV; `rosters` says which team pages list whom."""
    first = proj.unique("metric", keep="first")
    league = {r["metric"]: r for r in first.iter_rows(named=True)}
    metrics = [
        {
            "key": m.name,
            "label": PLAIN_NAMES[m.name],
            "higherIsBetter": HIGHER_IS_BETTER[m.name],
            "leagueAAA": league[m.name]["league_aaa"],
            "leagueMLB": league[m.name]["league_mlb"],
        }
        for m in METRICS
    ]
    by_team = {
        bid: [[t, int(pa)] for t, pa in zip(g["team"], g["pa"], strict=True)]
        for (bid,), g in rosters.sort("pa", descending=True).group_by("batter_id")
    }
    hitters = []
    for (bid,), rows in proj.group_by("batter_id", maintain_order=True):
        r0 = rows.row(0, named=True)
        by_metric = {r["metric"]: r for r in rows.iter_rows(named=True)}
        hitters.append(
            {
                "id": int(bid),
                "name": r0["full_name"],
                "age": _num(r0["age"]),
                "pa": int(r0["aaa_pa"]),
                "primary": r0["primary_team"],
                "teams": by_team[bid],
                "m": {m.name: [_num(by_metric[m.name][v]) for v in VALUES] for m in METRICS},
            }
        )
    return {
        "meta": meta | {"built_utc": datetime.now(UTC).isoformat(timespec="seconds")},
        "values": list(VALUES),
        "metrics": metrics,
        "teams": teams.to_dicts(),
        "hitters": hitters,
    }
