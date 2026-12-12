"""Frequentist binomial GLMM with a player random intercept, fit by Laplace-approximate ML.

    y_r ~ Binomial(n_r, p_r),   logit(p_r) = x_r' beta + theta_g(r),   theta_g ~ N(0, sigma^2)

This is the model lme4's glmer fits by default (nAGQ = 1). Python has no frequentist
equivalent (statsmodels' binomial mixed GLM is variational Bayes), so it is written out here.

The marginal likelihood integrates each player's theta out. With one random effect per player
the integral is one-dimensional and independent across players, so the Laplace step is a
vectorized Newton solve for every player's mode at once. beta and log(sigma) are then fit by
L-BFGS on the Laplace-approximate log-likelihood.

It is B4 in the baseline set (same structure as the Bayesian model, no priors, no park effect)
and the fast estimator in the simulation study.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import expit

log = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

LOG_SIGMA_BOUNDS = (-5.0, 1.5)
MAX_NEWTON_STEP = 2.0


@dataclass(frozen=True)
class GlmmFit:
    beta: FloatArray
    sigma: float
    theta: FloatArray  # empirical-Bayes mode per group
    theta_sd: FloatArray  # Laplace posterior SD per group, 1 / sqrt(curvature)
    loglik: float  # Laplace-approximate marginal log-likelihood (binomial coefficients omitted)
    converged: bool


def _modes(
    eta: FloatArray,
    y: FloatArray,
    n: FloatArray,
    g: IntArray,
    n_groups: int,
    sigma: float,
    theta0: FloatArray,
    tol: float = 1e-9,
    max_iter: int = 100,
) -> tuple[FloatArray, FloatArray]:
    """Each group's posterior mode of theta, and the curvature (negative Hessian) there.

    The per-group objective is strictly concave, so damped Newton from any start converges.
    """
    theta = theta0.copy()
    prec = 1.0 / sigma**2
    for _ in range(max_iter):
        p = expit(eta + theta[g])
        grad = np.bincount(g, y - n * p, minlength=n_groups) - theta * prec
        curv = np.bincount(g, n * p * (1 - p), minlength=n_groups) + prec
        step = np.clip(grad / curv, -MAX_NEWTON_STEP, MAX_NEWTON_STEP)
        theta += step
        if np.max(np.abs(step)) < tol:
            break
    p = expit(eta + theta[g])
    curv = np.bincount(g, n * p * (1 - p), minlength=n_groups) + prec
    return theta, curv


def _laplace_loglik(
    beta: FloatArray,
    sigma: float,
    X: FloatArray,
    y: FloatArray,
    n: FloatArray,
    g: IntArray,
    n_groups: int,
    theta0: FloatArray,
) -> tuple[float, FloatArray, FloatArray]:
    eta = X @ beta
    theta, curv = _modes(eta, y, n, g, n_groups, sigma, theta0)
    full = eta + theta[g]
    ll_rows = y * full - n * np.logaddexp(0.0, full)
    # log N(theta; 0, sigma) + 0.5 log(2 pi) - 0.5 log(curv): the 2 pi terms cancel.
    per_group = (
        np.bincount(g, ll_rows, minlength=n_groups)
        - theta**2 / (2 * sigma**2)
        - np.log(sigma)
        - 0.5 * np.log(curv)
    )
    return float(per_group.sum()), theta, curv


def fit_glmm(X: FloatArray, y: FloatArray, n: FloatArray, g: IntArray) -> GlmmFit:
    """Fit by maximizing the Laplace-approximate marginal likelihood.

    X: fixed-effect design (rows x p), first column the intercept. y, n: successes and trials.
    g: group code per row, 0..G-1 (every code must appear).
    """
    n_groups = int(g.max()) + 1
    if np.bincount(g, minlength=n_groups).min() == 0:
        raise ValueError("group codes must be contiguous 0..G-1")
    beta0 = np.zeros(X.shape[1])
    rate = y.sum() / n.sum()
    beta0[0] = np.log(rate / (1 - rate))
    start = np.append(beta0, np.log(0.3))
    warm = {"theta": np.zeros(n_groups)}

    def objective(params: FloatArray) -> float:
        ll, theta, _ = _laplace_loglik(
            params[:-1], float(np.exp(params[-1])), X, y, n, g, n_groups, warm["theta"]
        )
        warm["theta"] = theta
        return -ll

    bounds = [(None, None)] * X.shape[1] + [LOG_SIGMA_BOUNDS]
    res = minimize(objective, start, method="L-BFGS-B", bounds=bounds)
    if not res.success:
        log.warning("GLMM optimizer did not report success: %s", res.message)
    beta, sigma = res.x[:-1], float(np.exp(res.x[-1]))
    ll, theta, curv = _laplace_loglik(beta, sigma, X, y, n, g, n_groups, np.zeros(n_groups))
    return GlmmFit(beta, sigma, theta, 1 / np.sqrt(curv), ll, bool(res.success))


def talent(fit: GlmmFit, groups: IntArray) -> tuple[FloatArray, FloatArray]:
    """Each group's talent mean and SD. Group -1 (no training rows) gets the prior N(0, sigma)."""
    known = groups >= 0
    safe = np.where(known, groups, 0)
    mean = np.where(known, fit.theta[safe], 0.0)
    sd = np.where(known, fit.theta_sd[safe], fit.sigma)
    return mean, sd


def predictive_draws(
    fit: GlmmFit,
    x_new: FloatArray,
    groups: IntArray,
    n_draws: int,
    rng: np.random.Generator,
) -> FloatArray:
    """Rate draws per design row: plug-in beta plus theta from its Laplace posterior.

    Plug-in beta (no parameter uncertainty) is what makes this the frequentist comparison.
    """
    eta = x_new @ fit.beta
    mean, sd = talent(fit, groups)
    theta = rng.normal(mean[:, None], sd[:, None], (len(groups), n_draws))
    out: FloatArray = expit(eta[:, None] + theta)
    return out
