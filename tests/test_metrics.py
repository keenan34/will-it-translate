from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import binom

from wit.validate.calibration import calibration_table
from wit.validate.metrics import interval_coverage, log_score_per_trial, weighted_rmse


def test_log_score_matches_scipy_for_point_draws() -> None:
    k, n = np.array([3, 10]), np.array([20, 40])
    p = np.array([[0.2] * 50, [0.3] * 50])
    expected = (binom.logpmf(3, 20, 0.2) + binom.logpmf(10, 40, 0.3)) / 60
    assert np.isclose(log_score_per_trial(k, n, p), expected)


def test_log_score_is_a_mixture_over_draws() -> None:
    k, n = np.array([5]), np.array([10])
    p = np.array([[0.2, 0.8]])
    expected = np.log(0.5 * binom.pmf(5, 10, 0.2) + 0.5 * binom.pmf(5, 10, 0.8)) / 10
    assert np.isclose(log_score_per_trial(k, n, p), expected)


def test_log_score_prefers_the_truth() -> None:
    rng = np.random.default_rng(0)
    n = np.full(500, 300)
    k = rng.binomial(n, 0.25)
    right = log_score_per_trial(k, n, np.full((500, 100), 0.25))
    wrong = log_score_per_trial(k, n, np.full((500, 100), 0.30))
    assert right > wrong


def test_rmse_weights_by_trials() -> None:
    k, n = np.array([10, 0]), np.array([100, 1])  # observed 0.10 and 0.0
    p = np.array([[0.10], [1.0]])  # perfect on the big one, maximally wrong on the tiny one
    assert np.isclose(weighted_rmse(k, n, p), np.sqrt(1 / 101))


def test_coverage_is_near_nominal_when_model_is_true() -> None:
    rng = np.random.default_rng(1)
    p_true = rng.uniform(0.15, 0.35, 2000)
    n = rng.integers(50, 400, 2000)
    k = rng.binomial(n, p_true)
    draws = np.repeat(p_true[:, None], 400, axis=1)
    cov = interval_coverage(k, n, draws, 0.8, rng)
    assert 0.78 < cov < 0.88  # inclusive bounds on discrete counts sit a bit above nominal


def test_calibration_table_bins() -> None:
    rng = np.random.default_rng(2)
    p = rng.uniform(0.1, 0.4, 1000)
    n = np.full(1000, 200)
    k = rng.binomial(n, p)
    table = calibration_table(k, n, p[:, None])
    assert table.height == 10
    assert (table["hitters"] == 100).all()
    assert (abs(table["projected"] - table["observed"]) < 0.02).all()
    assert table["projected"].is_sorted()
    assert isinstance(table, pl.DataFrame)
