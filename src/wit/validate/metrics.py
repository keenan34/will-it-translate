"""Proper scoring of predictive distributions for binomial outcomes.

Every model hands over draws of each hitter's rate p (shape: hitters x draws). Scoring runs
off those draws only, so baselines, the GLMM and the Bayesian models are judged identically.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.special import logsumexp
from scipy.stats import binom

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def log_score_per_trial(k: IntArray, n: IntArray, p_draws: FloatArray) -> float:
    """Sum over hitters of log p(k_i | n_i) under the predictive, divided by total trials.

    The predictive is a mixture over draws: p(k | n) = mean_s Binom(k | n, p_s). Dividing by the
    trial count makes it a per-PA (per-pitch, per-BBE) number, so busier hitters count more.
    Higher is better. Rewards being right and being honestly uncertain.
    """
    ll = binom.logpmf(k[:, None], n[:, None], p_draws)  # hitters x draws
    per_hitter = logsumexp(ll, axis=1) - np.log(p_draws.shape[1])
    return float(per_hitter.sum() / n.sum())


def weighted_rmse(k: IntArray, n: IntArray, p_draws: FloatArray) -> float:
    """RMSE of the predicted mean rate vs the observed rate, weighted by trials."""
    err = p_draws.mean(axis=1) - k / n
    return float(np.sqrt(np.sum(n * err**2) / n.sum()))


def interval_coverage(
    k: IntArray, n: IntArray, p_draws: FloatArray, coverage: float, rng: np.random.Generator
) -> float:
    """Share of hitters whose observed count lies in the central predictive interval.

    The interval is for the count itself (talent uncertainty plus binomial noise), not for the
    talent. Counts are discrete, so inclusive bounds make coverage land a little above nominal.
    """
    sims = rng.binomial(n[:, None], p_draws)
    lo = np.quantile(sims, (1 - coverage) / 2, axis=1, method="lower")
    hi = np.quantile(sims, (1 + coverage) / 2, axis=1, method="higher")
    return float(np.mean((k >= lo) & (k <= hi)))
