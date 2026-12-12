"""Split-half reliability recovers the stabilization point of a world with known talent spread."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit, logit

from tests.conftest import config_for
from wit.features.build import COUNT_COLUMNS, METRIC_BY_NAME
from wit.validate.reliability import model_implied_m, reliability_table, split_half

K = METRIC_BY_NAME["k_pct"]


def halves_world(sigma: float, hitters: int = 3000, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    talent = expit(logit(0.22) + rng.normal(0, sigma, hitters))
    rows = []
    for i in range(hitters):
        for half in (0, 1):
            pa = int(rng.integers(100, 300))
            rec = dict.fromkeys(COUNT_COLUMNS, 0) | {
                "pa": pa,
                "k": int(rng.binomial(pa, talent[i])),
                "o_pitches": pa,
                "o_swings": int(rng.binomial(pa, 0.3)),
            }
            rows.append({"batter_id": i, "season": 2025, "level": "aaa", "half": half} | rec)
    return pl.DataFrame(rows)


def test_recovers_known_stabilization_point() -> None:
    sigma = 0.35
    row = split_half(halves_world(sigma), K, "aaa", min_half_trials=50)
    truth = model_implied_m(sigma, 0.22)  # ~48 PA
    assert 0.75 * truth < row["stabilize_trials"] < 1.33 * truth
    assert 0 < row["r_half"] < row["r_full_season"] < 1  # Spearman-Brown steps it up


def test_more_talent_spread_stabilizes_faster() -> None:
    wide = split_half(halves_world(0.5, seed=1), K, "aaa", 50)["stabilize_trials"]
    narrow = split_half(halves_world(0.2, seed=1), K, "aaa", 50)["stabilize_trials"]
    assert wide < narrow


def test_pure_noise_skill_never_stabilizes(tmp_path: Path) -> None:
    # o_swings has no talent component in this world, so its split-half r is ~0.
    world = halves_world(0.35).with_columns(pl.lit("mlb").alias("level"))
    world = pl.concat([world, world.with_columns(pl.lit("aaa").alias("level"))])
    table = reliability_table(config_for(tmp_path), world)
    chase = table.filter(pl.col("metric") == "chase")
    assert (chase["r_full_season"].abs() < 0.1).all()
