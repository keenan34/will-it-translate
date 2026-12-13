"""Time-ordered folds. Train only on seasons before the target; score MLB outcomes in it.

This mirrors how a front office would use the model: in the winter after season T-1, project
next season's MLB rates for hitters who were in Triple-A.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from wit.config import Config
from wit.features.build import COUNT_COLUMNS, by_level


class LeakageError(Exception):
    """Training data contains the target season or later."""


@dataclass(frozen=True)
class Fold:
    name: str
    target: int  # MLB season being predicted
    train_seasons: tuple[int, ...]

    @property
    def last_train(self) -> int:
        return self.train_seasons[-1]


def folds(cfg: Config) -> list[Fold]:
    w = cfg.validation.train_window
    return [
        Fold(f"F{i}", t, tuple(range(t - w, t)))
        for i, t in enumerate(cfg.validation.target_seasons, start=1)
    ]


def production_fold(cfg: Config) -> Fold:
    """The final fit: the same window length as validation, ending at the last season."""
    t = cfg.production.target_season
    return Fold(cfg.production.name, t, tuple(range(t - cfg.validation.train_window, t)))


def training_frame(rows: pl.DataFrame, fold: Fold) -> pl.DataFrame:
    """Rows inside the fold's training window. Refuses to return anything from season >= T."""
    train = rows.filter(pl.col("season").is_in(fold.train_seasons))
    check_no_leakage(train, fold)
    return train


def check_no_leakage(train: pl.DataFrame, fold: Fold) -> None:
    if train.height and train["season"].max() >= fold.target:  # type: ignore[operator]
        raise LeakageError(f"{fold.name}: training rows from season >= {fold.target}")


@dataclass(frozen=True)
class Holdout:
    """Features come from the training window; outcomes are the only thing read from season T."""

    features: pl.DataFrame  # AAA counts in T-1 (pooled over IL/PCL), age at prediction
    outcomes: pl.DataFrame  # MLB counts in T


def holdout_set(rows: pl.DataFrame, fold: Fold) -> Holdout:
    train = training_frame(rows, fold)
    aaa = by_level(train, "aaa").filter(pl.col("season") == fold.last_train)
    aaa = aaa.filter(pl.col("pa") > 0).with_columns(
        (pl.col("age_mid") + (fold.target - fold.last_train)).alias("age_pred")
    )
    mlb_t = by_level(rows.filter(pl.col("season") == fold.target), "mlb").filter(pl.col("pa") > 0)
    ids = aaa.join(mlb_t.select("batter_id"), on="batter_id", how="semi")["batter_id"]
    features = aaa.filter(pl.col("batter_id").is_in(ids.implode())).sort("batter_id")
    outcomes = (
        mlb_t.filter(pl.col("batter_id").is_in(ids.implode()))
        .select("batter_id", *COUNT_COLUMNS)
        .sort("batter_id")
    )
    return Holdout(features, outcomes)


def bridge_pairs(train: pl.DataFrame) -> pl.DataFrame:
    """In-window pairs of AAA season t -> MLB season t+1, used to fit baseline shifts.

    Columns are the AAA counts with an `aaa_` prefix, MLB counts with `mlb_`, and `season`
    (the AAA season).
    """
    aaa = by_level(train, "aaa").filter(pl.col("pa") > 0)
    mlb = by_level(train, "mlb").filter(pl.col("pa") > 0)
    aaa = aaa.select("batter_id", "season", *[pl.col(c).alias(f"aaa_{c}") for c in COUNT_COLUMNS])
    mlb = mlb.select(
        "batter_id",
        (pl.col("season") - 1).alias("season"),
        *[pl.col(c).alias(f"mlb_{c}") for c in COUNT_COLUMNS],
    )
    return aaa.join(mlb, on=["batter_id", "season"], how="inner").sort("batter_id", "season")
