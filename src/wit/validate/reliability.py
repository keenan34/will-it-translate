"""How fast does each skill stabilize? Split-half reliability per metric and level.

Each hitter-season is split into two halves of whole games (game_pk parity). The correlation r
of the two half-season rates across hitters measures how much of a half-season is signal. The
Spearman-Brown formula steps it up to a full season, R = 2r / (1 + r), and gives the
stabilization point M: the number of trials at which reliability reaches 0.5, from
r = n / (n + M) with n the average trials per half.

Cross-check against the model: a hitter's observed rate over n trials has talent variance
sigma_theta^2 (logit scale) and binomial noise 1 / (n p (1 - p)), so the model implies
M ~ 1 / (sigma_theta^2 p (1 - p)). If the model's talent spread is right, the two agree.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from wit.config import Config
from wit.features.build import METRICS, Metric


def load_halves(warehouse: Path) -> pl.DataFrame:
    with duckdb.connect(str(warehouse), read_only=True) as con:
        df: pl.DataFrame = con.sql("select * from player_season_half").pl()
    return df


def split_half(
    halves: pl.DataFrame, metric: Metric, level: str, min_half_trials: int
) -> dict[str, float | int | str | None]:
    """Split-half reliability for one metric at one level, pooled over seasons."""
    sub = halves.filter(pl.col("level") == level)
    a = sub.filter(pl.col("half") == 0).select(
        "batter_id", "season", pl.col(metric.num).alias("k0"), pl.col(metric.den).alias("n0"),
        pl.col("pa").alias("pa0"),
    )  # fmt: skip
    b = sub.filter(pl.col("half") == 1).select(
        "batter_id", "season", pl.col(metric.num).alias("k1"), pl.col(metric.den).alias("n1"),
        pl.col("pa").alias("pa1"),
    )  # fmt: skip
    both = a.join(b, on=["batter_id", "season"]).filter(
        (pl.col("n0") >= min_half_trials) & (pl.col("n1") >= min_half_trials)
    )
    base: dict[str, float | int | str | None] = {
        "metric": metric.name, "level": level, "hitter_seasons": both.height,
    }  # fmt: skip
    if both.height < 3:  # too few qualifying hitter-seasons to correlate anything
        return base | dict.fromkeys(
            ("half_trials", "r_half", "r_full_season", "stabilize_trials", "stabilize_pa")
        )
    r0 = (both["k0"] / both["n0"]).to_numpy()
    r1 = (both["k1"] / both["n1"]).to_numpy()
    r = float(np.corrcoef(r0, r1)[0, 1])
    n_half = float(((both["n0"] + both["n1"]) / 2).to_numpy().mean())
    trials = float((both["n0"] + both["n1"]).to_numpy().sum())
    trials_per_pa = trials / float((both["pa0"] + both["pa1"]).to_numpy().sum())
    # A skill with no measurable signal (r <= 0) never stabilizes: report it as missing.
    m = n_half * (1 - r) / r if r > 0 else None
    return base | {
        "half_trials": round(n_half, 1),
        "r_half": round(r, 3),
        "r_full_season": round(2 * r / (1 + r), 3),
        "stabilize_trials": None if m is None else round(m),
        "stabilize_pa": None if m is None else round(m / trials_per_pa),
    }


def model_implied_m(sigma_theta: float, rate: float) -> float:
    """Trials at which the model's talent variance equals binomial noise variance."""
    return 1.0 / (sigma_theta**2 * rate * (1 - rate))


def reliability_table(
    cfg: Config, halves: pl.DataFrame, sigma_theta: dict[str, float] | None = None
) -> pl.DataFrame:
    """All metrics x levels, with the model-implied M where a sigma_theta is supplied."""
    rows = []
    for m in METRICS:
        for level in ("aaa", "mlb"):
            row = split_half(halves, m, level, cfg.reliability.min_half_trials)
            if sigma_theta and m.name in sigma_theta:
                lv = halves.filter(pl.col("level") == level)
                rate = float(lv[m.num].sum()) / float(lv[m.den].sum())
                row["model_stabilize_trials"] = round(model_implied_m(sigma_theta[m.name], rate))
            rows.append(row)
    return pl.DataFrame(rows)
