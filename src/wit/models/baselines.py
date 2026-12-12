"""Baselines B0-B4. The Bayesian model has to beat every one of them.

B0-B3 make point predictions. Scoring a point prediction as Binomial(n, p_hat) would punish it
for claiming certainty rather than for being wrong, so each gets a beta predictive,
Beta(mu * phi, (1 - mu) * phi), with phi fit by maximum likelihood on in-window bridge pairs
(AAA season t -> MLB season t+1). The comparison then isolates the quality of the projection.

All fitting uses only the fold's training window; see wit.validate.splits.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from scipy.stats import betabinom, binom

from wit.config import Config
from wit.features.build import Metric, league_rate
from wit.models.glmm import FloatArray, fit_glmm, predictive_draws
from wit.validate.splits import Fold, Holdout

LOG_PHI_BOUNDS = (0.0, 12.0)  # phi from 1 (wild) to ~160k (effectively binomial)
SHIFT_BOUNDS = (-3.0, 3.0)


@dataclass(frozen=True)
class Context:
    """Everything a model may see for one fold: training rows, bridge pairs, holdout features."""

    cfg: Config
    fold: Fold
    train: pl.DataFrame  # player_season_level rows inside the training window
    pairs: pl.DataFrame  # in-window AAA t -> MLB t+1 pairs (see bridge_pairs)
    holdout: Holdout


@dataclass
class Prediction:
    draws: FloatArray  # holdout hitters x draws, rate scale
    params: dict[str, float] = field(default_factory=dict)


Model = Callable[[Context, Metric, np.random.Generator], Prediction]


class ModelUnavailable(Exception):
    """A model cannot score this fold/metric yet (e.g. its posterior was never fit)."""


# --- fitting helpers ---


def fit_beta_phi(k: FloatArray, n: FloatArray, mu: FloatArray) -> float:
    """MLE of the beta-binomial concentration phi around fixed means mu."""

    def nll(log_phi: float) -> float:
        phi = np.exp(log_phi)
        return -float(np.sum(betabinom.logpmf(k, n, mu * phi, (1 - mu) * phi)))

    res = minimize_scalar(nll, bounds=LOG_PHI_BOUNDS, method="bounded")
    return float(np.exp(res.x))


def fit_shift(k: FloatArray, n: FloatArray, base: FloatArray) -> float:
    """MLE of one logit-scale shift delta: k ~ Binomial(n, expit(logit(base) + delta))."""
    lb = logit(base)

    def nll(delta: float) -> float:
        return -float(np.sum(binom.logpmf(k, n, expit(lb + delta))))

    return float(minimize_scalar(nll, bounds=SHIFT_BOUNDS, method="bounded").x)


def betabinom_loglik(k: FloatArray, n: FloatArray, mu: FloatArray, phi: float) -> float:
    return float(np.sum(betabinom.logpmf(k, n, mu * phi, (1 - mu) * phi)))


def beta_draws(mu: FloatArray, phi: float, n_draws: int, rng: np.random.Generator) -> FloatArray:
    out: FloatArray = rng.beta(mu[:, None] * phi, (1 - mu[:, None]) * phi, (len(mu), n_draws))
    return out


def _clip(p: FloatArray, cfg: Config) -> FloatArray:
    f = cfg.validation.rate_floor
    return np.clip(p, f, 1 - f)


@dataclass(frozen=True)
class _Data:
    """Arrays for one metric: bridge pairs (fit) and holdout (predict)."""

    pair_aaa_k: FloatArray
    pair_aaa_n: FloatArray
    pair_season: FloatArray
    pair_mlb_k: FloatArray
    pair_mlb_n: FloatArray
    hold_aaa_k: FloatArray
    hold_aaa_n: FloatArray


def _data(ctx: Context, m: Metric) -> _Data:
    pairs = ctx.pairs.filter(pl.col(f"mlb_{m.den}") > 0)

    def arr(df: pl.DataFrame, col: str) -> FloatArray:
        return df[col].to_numpy().astype(float)

    f = ctx.holdout.features
    return _Data(
        arr(pairs, f"aaa_{m.num}"),
        arr(pairs, f"aaa_{m.den}"),
        arr(pairs, "season"),
        arr(pairs, f"mlb_{m.num}"),
        arr(pairs, f"mlb_{m.den}"),
        arr(f, m.num),
        arr(f, m.den),
    )


def _league(ctx: Context, m: Metric, level: str, seasons: FloatArray) -> FloatArray:
    rates = {int(s): league_rate(ctx.train, m, level, int(s)) for s in np.unique(seasons)}
    return np.array([rates[int(s)] for s in seasons])


def _raw_rate(k: FloatArray, n: FloatArray, fallback: FloatArray) -> FloatArray:
    out: FloatArray = np.where(n > 0, k / np.maximum(n, 1), fallback)
    return out


def _shrunk(k: FloatArray, n: FloatArray, league: FloatArray, c: float) -> FloatArray:
    """(k + C * league) / (n + C); the league rate when there is no data at all."""
    return _raw_rate(k + c * league, n + c, league)


def _finish(
    ctx: Context, d: _Data, mu_pairs: FloatArray, mu_hold: FloatArray, rng: np.random.Generator,
    **params: float,
) -> Prediction:  # fmt: skip
    mu_pairs, mu_hold = _clip(mu_pairs, ctx.cfg), _clip(mu_hold, ctx.cfg)
    phi = fit_beta_phi(d.pair_mlb_k, d.pair_mlb_n, mu_pairs)
    draws = beta_draws(mu_hold, phi, ctx.cfg.validation.n_draws, rng)
    return Prediction(draws, {**params, "phi": phi})


# --- the baselines ---


def b0_league_average(ctx: Context, m: Metric, rng: np.random.Generator) -> Prediction:
    """Everyone gets last season's MLB league rate. Is there any signal at all?"""
    d = _data(ctx, m)
    mu_pairs = _league(ctx, m, "mlb", d.pair_season)
    mu_hold = np.full(len(d.hold_aaa_n), league_rate(ctx.train, m, "mlb", ctx.fold.last_train))
    return _finish(ctx, d, mu_pairs, mu_hold, rng)


def b1_raw_aaa(ctx: Context, m: Metric, rng: np.random.Generator) -> Prediction:
    """The hitter's raw AAA rate, unchanged: the "he hit .300 in Charlotte" view."""
    d = _data(ctx, m)
    last = np.full(len(d.hold_aaa_n), float(ctx.fold.last_train))
    mu_pairs = _raw_rate(d.pair_aaa_k, d.pair_aaa_n, _league(ctx, m, "aaa", d.pair_season))
    mu_hold = _raw_rate(d.hold_aaa_k, d.hold_aaa_n, _league(ctx, m, "aaa", last))
    return _finish(ctx, d, mu_pairs, mu_hold, rng)


def b2_raw_plus_shift(ctx: Context, m: Metric, rng: np.random.Generator) -> Prediction:
    """Raw AAA rate plus one global logit shift, fit on bridge pairs: a flat translation."""
    d = _data(ctx, m)
    last = np.full(len(d.hold_aaa_n), float(ctx.fold.last_train))
    base_pairs = _clip(
        _raw_rate(d.pair_aaa_k, d.pair_aaa_n, _league(ctx, m, "aaa", d.pair_season)), ctx.cfg
    )
    base_hold = _clip(_raw_rate(d.hold_aaa_k, d.hold_aaa_n, _league(ctx, m, "aaa", last)), ctx.cfg)
    delta = fit_shift(d.pair_mlb_k, d.pair_mlb_n, base_pairs)
    return _finish(
        ctx, d, expit(logit(base_pairs) + delta), expit(logit(base_hold) + delta), rng,
        delta=delta,
    )  # fmt: skip


def b3_marcel(ctx: Context, m: Metric, rng: np.random.Generator) -> Prediction:
    """Marcel-style: regress the AAA rate toward the AAA mean with C pseudo-trials, then shift.

    C and the shift are tuned jointly on bridge pairs (grid over C, MLE shift), choosing the C
    whose beta-binomial predictive fits the pairs best. C = 0 is B2, so B3 >= B2 in-sample.
    """
    d = _data(ctx, m)
    last = np.full(len(d.hold_aaa_n), float(ctx.fold.last_train))
    lg_pairs, lg_hold = _league(ctx, m, "aaa", d.pair_season), _league(ctx, m, "aaa", last)
    best: tuple[float, float, float] | None = None  # (loglik, C, delta)
    for c in ctx.cfg.validation.b3_c_grid:
        base = _clip(_shrunk(d.pair_aaa_k, d.pair_aaa_n, lg_pairs, c), ctx.cfg)
        delta = fit_shift(d.pair_mlb_k, d.pair_mlb_n, base)
        mu = _clip(expit(logit(base) + delta), ctx.cfg)
        ll = betabinom_loglik(d.pair_mlb_k, d.pair_mlb_n, mu, fit_beta_phi(
            d.pair_mlb_k, d.pair_mlb_n, mu))  # fmt: skip
        if best is None or ll > best[0]:
            best = (ll, c, delta)
    assert best is not None
    _, c, delta = best
    base_pairs = _clip(_shrunk(d.pair_aaa_k, d.pair_aaa_n, lg_pairs, c), ctx.cfg)
    base_hold = _clip(_shrunk(d.hold_aaa_k, d.hold_aaa_n, lg_hold, c), ctx.cfg)
    return _finish(
        ctx, d, expit(logit(base_pairs) + delta), expit(logit(base_hold) + delta), rng,
        c=c, delta=delta,
    )  # fmt: skip


def b4_glmm(ctx: Context, m: Metric, rng: np.random.Generator) -> Prediction:
    """Frequentist binomial GLMM on every training row (AAA-only hitters included).

    Fixed effects: intercept, env (IL reference; PCL; MLB), age, season. Player random intercept.
    Projection: env = MLB, age next season, latest season effect, player's empirical-Bayes
    talent. Same structure as the Bayesian v1 minus park effects and priors.
    """
    rows = ctx.train.filter(pl.col(m.den) > 0)
    center = ctx.cfg.validation.age_center
    later_seasons = ctx.fold.train_seasons[1:]
    ids, g = np.unique(rows["batter_id"].to_numpy(), return_inverse=True)
    X = np.column_stack(
        [
            np.ones(rows.height),
            (rows["env"] == "PCL").to_numpy(),
            (rows["env"] == "MLB").to_numpy(),
            rows["age_mid"].to_numpy() - center,
            *[(rows["season"] == s).to_numpy() for s in later_seasons],
        ]
    ).astype(float)
    fit = fit_glmm(X, rows[m.num].to_numpy().astype(float), rows[m.den].to_numpy().astype(float), g)
    feats = ctx.holdout.features
    hold_ids = feats["batter_id"].to_numpy()
    pos = np.clip(np.searchsorted(ids, hold_ids), 0, len(ids) - 1)
    # A hitter with AAA PA but no trials for this metric (e.g. no batted balls) has no rows in
    # this fit; he gets the population prior for talent.
    groups = np.where(ids[pos] == hold_ids, pos, -1)
    x_new = np.column_stack(
        [
            np.ones(feats.height),
            np.zeros(feats.height),
            np.ones(feats.height),
            feats["age_pred"].to_numpy() - center,
            *[np.full(feats.height, float(s == ctx.fold.last_train)) for s in later_seasons],
        ]
    )
    draws = predictive_draws(fit, x_new, groups, ctx.cfg.validation.n_draws, rng)
    params = {
        "beta_mlb": float(fit.beta[2]),
        "beta_pcl": float(fit.beta[1]),
        "beta_age": float(fit.beta[3]),
        "sigma": fit.sigma,
        "converged": float(fit.converged),
    }
    return Prediction(draws, params)


MODELS: dict[str, Model] = {
    "B0": b0_league_average,
    "B1": b1_raw_aaa,
    "B2": b2_raw_plus_shift,
    "B3": b3_marcel,
    "B4": b4_glmm,
}
