from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from tests.conftest import config_for
from tests.validation_fixtures import synthetic_rows
from wit.validate.splits import (
    Fold,
    LeakageError,
    bridge_pairs,
    check_no_leakage,
    folds,
    holdout_set,
    training_frame,
)


def test_folds_use_narrow_window(tmp_path: Path) -> None:
    fs = folds(config_for(tmp_path))
    assert [(f.name, f.target, f.train_seasons) for f in fs] == [
        ("F1", 2025, (2023, 2024)),
        ("F2", 2026, (2024, 2025)),
    ]


def test_training_frame_never_contains_target_season_or_later() -> None:
    rows = synthetic_rows()
    fold = Fold("F1", 2025, (2023, 2024))
    train = training_frame(rows, fold)
    assert train["season"].max() < fold.target
    assert set(train["season"].unique()) == {2023, 2024}


def test_leakage_guard_raises() -> None:
    rows = synthetic_rows()
    with pytest.raises(LeakageError):
        check_no_leakage(rows.filter(pl.col("season") <= 2025), Fold("F1", 2025, (2023, 2024)))


def test_holdout_is_aaa_last_season_and_mlb_target_season() -> None:
    rows = synthetic_rows()
    fold = Fold("F1", 2025, (2023, 2024))
    hold = holdout_set(rows, fold)
    ids = set(hold.features["batter_id"])
    aaa_2024 = set(
        rows.filter((pl.col("level") == "aaa") & (pl.col("season") == 2024))["batter_id"]
    )
    mlb_2025 = set(
        rows.filter((pl.col("level") == "mlb") & (pl.col("season") == 2025))["batter_id"]
    )
    assert ids == aaa_2024 & mlb_2025
    assert hold.features["batter_id"].equals(hold.outcomes["batter_id"])
    # Features are from 2024; age is projected one year ahead.
    assert (hold.features["season"] == 2024).all()
    assert (hold.features["age_pred"] - hold.features["age_mid"] == 1).all()


def test_holdout_outcomes_are_target_season_mlb_counts() -> None:
    rows = synthetic_rows()
    hold = holdout_set(rows, Fold("F1", 2025, (2023, 2024)))
    expected = (
        rows.filter((pl.col("level") == "mlb") & (pl.col("season") == 2025))
        .filter(pl.col("batter_id").is_in(hold.outcomes["batter_id"].implode()))
        .sort("batter_id")["k"]
    )
    assert hold.outcomes["k"].equals(expected)


def test_bridge_pairs_stay_inside_window() -> None:
    rows = synthetic_rows()
    train = training_frame(rows, Fold("F1", 2025, (2023, 2024)))
    pairs = bridge_pairs(train)
    assert set(pairs["season"].unique()) == {2023}  # AAA 2023 -> MLB 2024 only
    assert pairs.height > 0
