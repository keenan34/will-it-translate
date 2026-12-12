"""Calibration table: do hitters projected at x% actually come in at x%?"""

from __future__ import annotations

import numpy as np
import polars as pl

from wit.validate.metrics import FloatArray, IntArray


def calibration_table(
    k: IntArray, n: IntArray, p_draws: FloatArray, bins: int = 10
) -> pl.DataFrame:
    """Bin hitters by projected rate (deciles by default); compare to the observed pooled rate."""
    pred = p_draws.mean(axis=1)
    edges = np.quantile(pred, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, pred, side="right") - 1, 0, bins - 1)
    df = pl.DataFrame({"bin": idx, "pred": pred, "k": k, "n": n})
    return (
        df.group_by("bin")
        .agg(
            pl.len().alias("hitters"),
            ((pl.col("pred") * pl.col("n")).sum() / pl.col("n").sum()).alias("projected"),
            (pl.col("k").sum() / pl.col("n").sum()).alias("observed"),
        )
        .sort("bin")
    )
