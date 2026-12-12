"""The GLMM must recover parameters planted in simulated data."""

from __future__ import annotations

import time

import numpy as np
from scipy.special import expit

from wit.models.glmm import fit_glmm, predictive_draws

TRUE_BETA = np.array([-1.27, 0.25, 0.03])  # intercept (~22%), MLB shift, per-year age slope
TRUE_SIGMA = 0.35


def simulate(seed: int, players: int = 1500) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    theta = rng.normal(0, TRUE_SIGMA, players)
    age = rng.uniform(-4, 6, players)
    rows_g, rows_x, rows_n = [], [], []
    for i in range(players):
        rows_g.append(i)
        rows_x.append([1.0, 0.0, age[i]])
        rows_n.append(rng.integers(50, 551))
        if rng.random() < 0.4:
            rows_g.append(i)
            rows_x.append([1.0, 1.0, age[i]])
            rows_n.append(rng.integers(20, 501))
    g = np.array(rows_g)
    X = np.array(rows_x)
    n = np.array(rows_n, dtype=float)
    y = rng.binomial(n.astype(int), expit(X @ TRUE_BETA + theta[g])).astype(float)
    return X, y, n, g, theta


def test_recovers_planted_parameters() -> None:
    X, y, n, g, theta = simulate(seed=7)
    t0 = time.perf_counter()
    fit = fit_glmm(X, y, n, g)
    elapsed = time.perf_counter() - t0
    assert fit.converged
    assert np.allclose(fit.beta, TRUE_BETA, atol=np.array([0.05, 0.04, 0.008]))
    assert abs(fit.sigma - TRUE_SIGMA) / TRUE_SIGMA < 0.10
    assert np.corrcoef(fit.theta, theta)[0, 1] > 0.75
    assert elapsed < 10


def test_shrinks_low_sample_players_harder() -> None:
    X, y, n, g, _ = simulate(seed=11)
    fit = fit_glmm(X, y, n, g)
    trials = np.bincount(g, n)
    small, big = trials < np.quantile(trials, 0.2), trials > np.quantile(trials, 0.8)
    assert fit.theta_sd[small].mean() > fit.theta_sd[big].mean()
    assert np.abs(fit.theta[small]).mean() < np.abs(fit.theta[big]).mean()


def test_predictive_draws_shape_and_range() -> None:
    X, y, n, g, _ = simulate(seed=3, players=300)
    fit = fit_glmm(X, y, n, g)
    draws = predictive_draws(
        fit, np.array([[1.0, 1.0, 0.0]] * 5), np.arange(5), 400, np.random.default_rng(0)
    )
    assert draws.shape == (5, 400)
    assert ((draws > 0) & (draws < 1)).all()
