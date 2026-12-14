"""The data behind the "pick your team" page: every AAA team and hitter, as one JSON file.

Built from the registered all-teams forecast, so the page shows exactly the registered numbers.
Rates keep the CSV's 4 decimals: rounding again could move a displayed 1-decimal percentage.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from wit.config import Config
from wit.features.build import METRICS, by_level
from wit.models.baselines import Context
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


def primary_team(team_pa: pl.DataFrame) -> pl.DataFrame:
    """Each hitter's team with the most PA (ties go to the alphabetically first team)."""
    return (
        team_pa.sort(["batter_id", "pa", "team"], descending=[False, True, False])
        .group_by("batter_id", maintain_order=True)
        .first()
        .select("batter_id", "team")
    )


def mlb_lines(rows: pl.DataFrame, team_pa: pl.DataFrame, season: int) -> dict[int, dict[str, Any]]:
    """What each hitter actually did in MLB in `season`: PA, main team, and each skill's rate.

    Shown on the team page next to the forecast for hitters who were already called up. These
    seasons are inside the production training window, so they inform the forecast; they are
    not a test of it (the report card is).
    """
    mlb = by_level(rows.filter(pl.col("season") == season), "mlb").filter(pl.col("pa") > 0)
    team = dict(primary_team(team_pa).iter_rows())
    out: dict[int, dict[str, Any]] = {}
    for r in mlb.iter_rows(named=True):
        out[int(r["batter_id"])] = {
            "pa": int(r["pa"]),
            "team": team.get(r["batter_id"]),
            "m": {
                m.name: [int(r[m.den]), r[m.num] / r[m.den] if r[m.den] else None] for m in METRICS
            },
        }
    return out


# Position of V2d in the dict `wit validate` scores (B0-B4, V1, V2, V2d): it seeds the draws.
V2D_INDEX = 7
CARD_VALUES = ("trials", "actual", "forecast", "low", "high", "inside")


class ValidationMismatchError(Exception):
    """The replayed forecasts do not reproduce the published validation scores."""


def report_card(cfg: Config, rows: pl.DataFrame) -> list[dict[str, Any]]:
    """The validation forecasts, hitter by hitter: made before each test season, then checked.

    For each fold (train on two seasons, forecast the next), every hitter with Triple-A time in
    the last training season and MLB time in the test season. The forecast draws are replayed
    with the exact seeds `wit validate` used, and their log score must equal the published one,
    so these are the same forecasts that were scored. The range is the 80% predictive range for
    his observed rate (skill uncertainty plus one season's luck), the same range the coverage
    numbers use.
    """
    from wit.models.hierarchical import projection
    from wit.report.projections import aaa_team_pa
    from wit.validate.metrics import log_score_per_trial
    from wit.validate.splits import bridge_pairs, folds, holdout_set, training_frame

    published = pl.read_csv(cfg.paths.results / "baselines.csv").filter(pl.col("model") == "V2d")
    model = projection(cfg.production.version)
    out = []
    for fi, fold in enumerate(folds(cfg)):
        train = training_frame(rows, fold)
        hold = holdout_set(rows, fold)
        ctx = Context(cfg, fold, train, bridge_pairs(train), hold)
        ids = hold.outcomes["batter_id"].to_list()
        mlb_pa = aaa_team_pa(cfg.paths.warehouse, fold.target, "mlb")
        team = dict(primary_team(mlb_pa).iter_rows())
        name = dict(mlb_pa.select("batter_id", "full_name").unique("batter_id").iter_rows())
        hitters: dict[int, dict[str, Any]] = {
            int(b): {"id": int(b), "name": name.get(b), "team": team.get(b), "m": {}} for b in ids
        }
        for mi, m in enumerate(METRICS):
            draws = model(
                ctx, m, np.random.default_rng([cfg.sampling.seed, fi, mi, V2D_INDEX])
            ).draws
            k = hold.outcomes[m.num].to_numpy()
            n = hold.outcomes[m.den].to_numpy()
            has = n > 0
            score = log_score_per_trial(k[has], n[has], draws[has])
            want = published.filter((pl.col("fold") == fold.name) & (pl.col("metric") == m.name))
            if want.height != 1 or abs(score - want["log_score"].item()) > 1e-9:
                raise ValidationMismatchError(f"{fold.name} {m.name}: {score} vs published")
            sims = np.random.default_rng([cfg.sampling.seed, fi, mi, V2D_INDEX, 1]).binomial(
                n[:, None], draws
            )
            lo = np.quantile(sims, 0.1, axis=1, method="lower")
            hi = np.quantile(sims, 0.9, axis=1, method="higher")
            med = np.median(draws, axis=1)
            for i, b in enumerate(ids):
                if not has[i]:
                    hitters[int(b)]["m"][m.name] = None
                    continue
                hitters[int(b)]["m"][m.name] = [
                    int(n[i]), round(k[i] / n[i], 4), round(float(med[i]), 4),
                    round(lo[i] / n[i], 4), round(hi[i] / n[i], 4), bool(lo[i] <= k[i] <= hi[i]),
                ]  # fmt: skip
        out.append({"season": fold.target, "trained_on": list(fold.train_seasons),
                    "hitters": list(hitters.values())})  # fmt: skip
    return out


def _num(x: float | int | None) -> float | int | None:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return x


def build_app_data(
    proj: pl.DataFrame,
    rosters: pl.DataFrame,
    teams: pl.DataFrame,
    meta: dict[str, Any],
    mlb: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """`proj` is the registered all-teams CSV; `rosters` says which team pages list whom.

    `mlb` (from mlb_lines) adds what already-called-up hitters did in MLB in the last season.
    """
    mlb = mlb or {}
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
                "mlb": mlb.get(int(bid)),
            }
        )
    return {
        "meta": meta | {"built_utc": datetime.now(UTC).isoformat(timespec="seconds")},
        "values": list(VALUES),
        "metrics": metrics,
        "teams": teams.to_dicts(),
        "hitters": hitters,
    }
