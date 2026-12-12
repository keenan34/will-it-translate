"""Small synthetic player_season_level frames for the validation tests (no warehouse needed)."""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.special import expit, logit

from wit.features.build import COUNT_COLUMNS

SEASONS = (2023, 2024, 2025, 2026)


def synthetic_rows(seed: int = 0, players: int = 600, mlb_shift: float = 0.3) -> pl.DataFrame:
    """AAA every season for everyone, MLB for a random ~40% each season.

    K% is driven by talent plus `mlb_shift` at MLB; the other counts are filled consistently.
    """
    rng = np.random.default_rng(seed)
    theta = rng.normal(0, 0.35, players)
    rows = []
    for s in SEASONS:
        for i in range(players):
            levels = [("aaa", "IL" if i % 3 else "PCL")]
            if rng.random() < 0.4:
                levels.append(("mlb", "MLB"))
            for level, env in levels:
                pa = int(rng.integers(40, 500))
                shift = mlb_shift if level == "mlb" else 0.0
                k = int(rng.binomial(pa, expit(logit(0.22) + theta[i] + shift)))
                rec = dict.fromkeys(COUNT_COLUMNS, 0)
                rec |= {"pa": pa, "k": k, "bb": int(rng.binomial(pa, 0.09))}
                rec |= {"o_pitches": pa * 2, "o_swings": int(rng.binomial(pa * 2, 0.28))}
                rec |= {"z_swings": pa * 2, "z_contacts": int(rng.binomial(pa * 2, 0.82))}
                bbe = int(rng.binomial(pa, 0.65))
                rec |= {"bip": bbe, "bbe": bbe, "hard_hit": int(rng.binomial(bbe, 0.36)),
                        "barrels": int(rng.binomial(bbe, 0.07))}  # fmt: skip
                rows.append(
                    {"batter_id": i, "season": s, "level": level, "env": env,
                     "age_mid": 24.0 + (i % 8) + (s - SEASONS[0])} | rec
                )  # fmt: skip
    return pl.DataFrame(rows)
