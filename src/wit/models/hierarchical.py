"""Bayesian hierarchical translation model, v1 (one fit per metric).

For hitter i, season s, run environment l (IL, PCL, MLB) and park v, with k successes in n:

    k ~ Binomial(n, p)
    logit(p) = alpha + theta_i + gamma_l + eta_v + tau_s + beta_age * (mean_age_i - mean age)

- theta_i: the hitter's latent talent, shared across levels. This is what makes it a
  translation model: AAA and MLB rows inform the same theta. Talent is defined net of the
  population-level terms: the thetas are projected to sum to zero and to be uncorrelated with
  centered age. Otherwise alpha and the thetas' mean trade off freely (Day 4: correlation
  -0.77, ESS 289), and so do beta_age and the thetas' age trend (chase: correlation -0.89,
  R-hat 1.014). With ~1,400 hitters, removing two directions barely changes the prior.
- gamma_l: run environment, IL fixed at 0. gamma_MLB is the headline translation number.
- eta_v: park effect, indexed by venue x env (two parks hosted both AAA and MLB), partial-pooled
  with a separate SD per level and constrained to sum to zero within each env. So each park is
  measured against its league's average park, gamma_l compares average parks across leagues,
  and a neutral-park projection means an average park. Without the constraint the parks' mean
  trades off against alpha and gamma, a ridge the sampler crawls along (Day 4: ESS 167).
  For hard-hit% and barrel% eta also absorbs tracking quality.
- beta_age: age as a between-hitter trait, the hitter's mean age in the window centered on the
  hitters' mean (a 22-year-old vs a 29-year-old with the same line). There is deliberately no
  within-hitter aging term: in a two-season window every hitter is exactly one year older in
  season two, so aging and league drift are the same contrast (the age-period-cohort problem).
  The data cannot separate them; with both in the model only the priors held them apart and
  the sampler crawled (Day 4: R-hat 1.03). Projections therefore carry no explicit aging.
- tau_s: league-wide season drift, sum-to-zero across the window's seasons, so alpha is the
  window average. A random effect over two seasons cannot estimate its own variance, so these
  are fixed effects with a N(0, season_sd) prior.

Every hierarchical effect (talent, parks) is non-centered (theta = sigma * z), which avoids
the funnel that a centered version hits with thousands of low-sample hitters.

AAA-only hitters stay in the fit. Call-ups are selected on observed AAA performance, which is
ignorable in a likelihood that includes everyone (see the simulation study).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import arviz as az
import numpy as np
import polars as pl
import pymc as pm
import pytensor.tensor as pt
import xarray as xr
from numpy.typing import NDArray
from scipy.special import expit, logit

from wit.config import Config, Priors
from wit.features.build import Metric
from wit.models.baselines import Context, ModelUnavailable, Prediction

log = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

ENVS = ("IL", "PCL", "MLB")
LEVELS = ("aaa", "mlb")


class DiagnosticsError(Exception):
    """Sampling did not meet the R-hat / ESS / divergence thresholds."""


@dataclass(frozen=True)
class ModelData:
    y: IntArray
    n: IntArray
    player_idx: IntArray
    venue_idx: IntArray
    season_idx: IntArray
    env_idx: IntArray  # 0 IL, 1 PCL, 2 MLB
    players: IntArray  # batter ids, sorted; coord values
    player_age_c: FloatArray  # hitter's mean age in the window, centered on the hitters' mean
    age_mean: float  # the centering constant (mean over hitters of their mean age)
    venues: list[str]  # "venue_id:env", grouped by env in ENVS order
    venue_names: list[str]
    venue_env: IntArray  # 0 IL, 1 PCL, 2 MLB, per venue
    venue_level: IntArray  # 0 aaa, 1 mlb, per venue
    seasons: list[int]
    alpha_center: float  # logit of the AAA league rate in the window


def model_data(rows: pl.DataFrame, metric: Metric) -> ModelData:
    """Index the venue-grain rows for one metric. Rows with no trials carry no information."""
    rows = rows.filter(pl.col(metric.den) > 0)
    players, player_idx = np.unique(rows["batter_id"].to_numpy(), return_inverse=True)
    vkey = (rows["venue_id"].cast(pl.Utf8) + ":" + rows["env"]).to_numpy()
    # Group parks by env (IL, PCL, MLB) so each env's parks are a contiguous block.
    venues = np.array(
        sorted(set(vkey), key=lambda v: (ENVS.index(v.split(":")[1]), int(v.split(":")[0])))
    )
    lookup = {v: i for i, v in enumerate(venues)}
    venue_idx = np.array([lookup[v] for v in vkey])
    venue_env = np.array([ENVS.index(v.split(":")[1]) for v in venues])
    names = dict(zip(vkey, rows["venue_name"].to_list(), strict=True))
    seasons, season_idx = np.unique(rows["season"].to_numpy(), return_inverse=True)
    mean_age = (
        rows.select("batter_id", "season", "age_mid")
        .unique()
        .group_by("batter_id")
        .agg(pl.col("age_mid").mean())
        .sort("batter_id")
    )
    assert np.array_equal(mean_age["batter_id"].to_numpy(), players)
    player_mean_age = mean_age["age_mid"].to_numpy().astype(float)
    aaa = rows.filter(pl.col("level") == "aaa")
    rate = float(aaa[metric.num].sum()) / float(aaa[metric.den].sum())
    return ModelData(
        y=rows[metric.num].to_numpy().astype(np.int64),
        n=rows[metric.den].to_numpy().astype(np.int64),
        player_idx=player_idx.astype(np.int64),
        venue_idx=venue_idx.astype(np.int64),
        season_idx=season_idx.astype(np.int64),
        env_idx=rows["env"].replace_strict({e: i for i, e in enumerate(ENVS)}).to_numpy(),
        players=players.astype(np.int64),
        player_age_c=player_mean_age - player_mean_age.mean(),
        age_mean=float(player_mean_age.mean()),
        venues=[str(v) for v in venues],
        venue_names=[str(names[v]) for v in venues],
        venue_env=venue_env,
        venue_level=(venue_env == ENVS.index("MLB")).astype(np.int64),
        seasons=[int(s) for s in seasons],
        alpha_center=float(logit(rate)),
    )


def build_v1(d: ModelData, priors: Priors) -> pm.Model:
    coords = {
        "player": d.players,
        "venue": d.venues,
        "season": d.seasons,
        "level": list(LEVELS),
        "env_free": list(ENVS[1:]),
    }
    with pm.Model(coords=coords) as model:
        alpha = pm.Normal("alpha", d.alpha_center, priors.alpha_sd)
        gamma = pm.Normal("gamma", 0.0, priors.gamma_sd, dims="env_free")
        gamma_full = pt.concatenate([pt.zeros(1), gamma])  # type: ignore[no-untyped-call]  # IL = 0
        beta_age = pm.Normal("beta_age", 0.0, priors.beta_age_sd)

        sigma_theta = pm.HalfNormal("sigma_theta", priors.sigma_theta)
        # Project out the intercept and age directions: z = z_raw - X (X'X)^-1 X' z_raw.
        X = np.column_stack([np.ones(len(d.players)), d.player_age_c])
        if np.allclose(d.player_age_c, 0):
            X = X[:, :1]
        A = np.linalg.solve(X.T @ X, X.T)  # small (k x players)
        z_raw = pm.Normal("z_theta_raw", 0.0, 1.0, dims="player")
        z_theta = pm.Deterministic("z_theta", z_raw - pt.dot(X, pt.dot(A, z_raw)), dims="player")  # type: ignore[no-untyped-call]
        sigma_eta = pm.HalfNormal("sigma_eta", priors.sigma_eta, dims="level")
        blocks = []
        for e, env in enumerate(ENVS):
            k = int((d.venue_env == e).sum())
            if k >= 2:  # zero-sum within the env; a lone park is the env average by definition
                blocks.append(pm.ZeroSumNormal(f"z_eta_{env}", sigma=1.0, shape=k))
            elif k == 1:
                blocks.append(pt.zeros(1))
        z_eta = pt.concatenate(blocks)  # type: ignore[no-untyped-call]
        tau = pm.ZeroSumNormal("tau", sigma=priors.season_sd, dims="season")

        eta = pm.Deterministic("eta", z_eta * sigma_eta[d.venue_level], dims="venue")
        logit_p = (
            alpha
            + z_theta[d.player_idx] * sigma_theta
            + gamma_full[d.env_idx]
            + eta[d.venue_idx]
            + tau[d.season_idx]
            + beta_age * d.player_age_c[d.player_idx]
        )
        pm.Binomial("y", n=d.n, logit_p=logit_p, observed=d.y)
    return model


# --- sampling and diagnostics ---


def sample(model: pm.Model, cfg: Config, chains: int | None = None, draws: int | None = None,
           tune: int | None = None) -> tuple[xr.DataTree, float]:  # fmt: skip
    import nutpie

    s = cfg.sampling
    t0 = time.perf_counter()
    compiled = nutpie.compile_pymc_model(model)
    idata = nutpie.sample(
        compiled,
        chains=chains or s.chains,
        tune=tune or s.tune,
        draws=draws or s.draws,
        seed=s.seed,
        adaptation=s.adaptation,
        progress_bar=False,
    )
    return idata, time.perf_counter() - t0


@dataclass(frozen=True)
class Diagnostics:
    max_rhat: float
    min_ess_bulk: float
    min_ess_tail: float
    divergences: int
    worst_rhat_var: str

    def problems(self, max_rhat: float, min_ess: float) -> list[str]:
        out = []
        if not self.max_rhat < max_rhat:
            out.append(f"R-hat {self.max_rhat:.4f} >= {max_rhat} ({self.worst_rhat_var})")
        if not self.min_ess_bulk > min_ess:
            out.append(f"bulk ESS {self.min_ess_bulk:.0f} <= {min_ess}")
        if not self.min_ess_tail > min_ess:
            out.append(f"tail ESS {self.min_ess_tail:.0f} <= {min_ess}")
        if self.divergences:
            out.append(f"{self.divergences} divergences")
        return out


DERIVED = ("eta",)  # deterministic functions of sampled parameters


def diagnose(idata: xr.DataTree) -> Diagnostics:
    """Worst-case R-hat and ESS over every sampled parameter, and the divergence count.

    Reduced per variable: Dataset.to_array() would broadcast every variable onto the union of
    all dims (players x parks x ...), which runs out of memory on the real model. A NaN in a
    sampled parameter is kept and fails the gate (NaN is never < the threshold).
    """
    post = idata["posterior"].to_dataset()
    post = post.drop_vars([v for v in DERIVED if v in post.data_vars])
    rhat = az.rhat(post)
    bulk = az.ess(post, method="bulk")
    tail = az.ess(post, method="tail")
    per_var = {v: float(rhat[v].max(skipna=False)) for v in rhat.data_vars}
    worst = max(per_var, key=lambda v: -np.inf if np.isnan(per_var[v]) else per_var[v])
    nan = [v for v, r in per_var.items() if np.isnan(r)]
    return Diagnostics(
        max_rhat=float("nan") if nan else per_var[worst],
        min_ess_bulk=min(float(bulk[v].min(skipna=False)) for v in bulk.data_vars),
        min_ess_tail=min(float(tail[v].min(skipna=False)) for v in tail.data_vars),
        divergences=int(idata["sample_stats"]["diverging"].sum()),
        worst_rhat_var=nan[0] if nan else str(worst),
    )


def check_diagnostics(diag: Diagnostics, cfg: Config) -> None:
    problems = diag.problems(cfg.sampling.max_rhat, cfg.sampling.min_ess)
    if problems:
        raise DiagnosticsError("; ".join(problems))


# --- persistence ---


def posterior_path(cfg: Config, metric: Metric, fold_name: str, version: str = "v1") -> Path:
    return cfg.paths.posteriors / f"{metric.name}_{version}_{fold_name}.nc"


def save(idata: xr.DataTree, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    idata.to_netcdf(path)


def load(path: Path) -> xr.DataTree:
    return xr.open_datatree(path).load()


# --- projection ---


def _stack(idata: xr.DataTree) -> xr.Dataset:
    return idata["posterior"].to_dataset().stack(sample=("chain", "draw"))


def attach_player_ages(idata: xr.DataTree, d: ModelData) -> None:
    """Store each hitter's centered mean age (and the centering) with the posterior."""
    idata["constant_data"] = xr.Dataset(
        {"player_age_c": ("player", d.player_age_c), "age_mean": ((), d.age_mean)},
        coords={"player": d.players},
    )


def predict_v1(
    idata: xr.DataTree,
    batter_ids: IntArray,
    last_age: FloatArray,
    n_draws: int,
    rng: np.random.Generator,
) -> FloatArray:
    """MLB rate draws next season: env MLB, neutral (average) park, latest season effect.

    Age enters as the hitter's mean window age (a trait), so there is no aging step; see the
    module docstring. Hitters with no rows for this metric (no trials) get talent from the
    prior N(0, sigma_theta) and `last_age` (age in the last window season) as their age.
    Returns hitters x n_draws, thinned evenly from the posterior.
    """
    post = _stack(idata)
    total = post.sizes["sample"]
    keep = np.linspace(0, total - 1, min(n_draws, total)).round().astype(int)
    post = post.isel(sample=keep)
    alpha = post["alpha"].to_numpy()
    gamma_mlb = post["gamma"].sel(env_free="MLB").to_numpy()
    beta_age = post["beta_age"].to_numpy()
    tau_last = post["tau"].isel(season=-1).to_numpy()
    sigma_theta = post["sigma_theta"].to_numpy()
    players = post["player"].to_numpy()
    z = post["z_theta"].to_numpy()  # player x sample
    const = idata["constant_data"]
    player_age_c = const["player_age_c"].to_numpy()
    age_mean = float(const["age_mean"])

    pos = np.clip(np.searchsorted(players, batter_ids), 0, len(players) - 1)
    known = players[pos] == batter_ids
    z_hold = np.where(known[:, None], z[pos], rng.standard_normal((len(batter_ids), len(keep))))
    age_c = np.where(known, player_age_c[pos], last_age - age_mean)
    eta = alpha + gamma_mlb + tau_last + beta_age * age_c[:, None] + z_hold * sigma_theta
    draws: FloatArray = expit(eta)
    if draws.shape[1] < n_draws:  # fewer posterior draws than requested: resample
        draws = draws[:, rng.integers(0, draws.shape[1], n_draws)]
    return draws


# --- validation hook ---


class MissingPosterior(ModelUnavailable):
    """No saved posterior for this metric and fold; run wit fit first."""


def v1_projection(ctx: Context, m: Metric, rng: np.random.Generator) -> Prediction:
    """V1 in the validation harness: load the saved fold posterior and project the holdout."""
    path = posterior_path(ctx.cfg, m, ctx.fold.name)
    if not path.exists():
        raise MissingPosterior(str(path))
    feats = ctx.holdout.features
    draws = predict_v1(
        load(path),
        feats["batter_id"].to_numpy(),
        feats["age_mid"].to_numpy().astype(float),  # age in T-1, the last window season
        ctx.cfg.validation.n_draws,
        rng,
    )
    return Prediction(draws)
