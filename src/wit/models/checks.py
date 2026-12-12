"""Model checks: prior predictive, posterior predictive, and the headline effects."""

from __future__ import annotations

import numpy as np
import polars as pl
import pymc as pm
import xarray as xr
from scipy.special import expit

from wit.config import Config
from wit.features.build import Metric
from wit.models.hierarchical import ModelData

QUANTILES = (0.01, 0.05, 0.5, 0.95, 0.99)
PPC_QUANTILES = (0.1, 0.5, 0.9)


def _pad(x: np.ndarray) -> np.ndarray:
    """Append a zero column so index -1 means "no term" (matches the model's padding)."""
    return np.concatenate([x, np.zeros((x.shape[0], 1))], axis=1)


def _rows_logit(p: dict[str, np.ndarray], d: ModelData) -> np.ndarray:
    """logit(p) for every data row under each draw. Arrays have draws on axis 0."""
    gamma_full = np.concatenate([np.zeros((p["alpha"].shape[0], 1)), p["gamma"]], axis=1)
    out: np.ndarray = (
        p["alpha"][:, None]
        + p["z_theta"][:, d.player_idx] * p["sigma_theta"][:, None]
        + gamma_full[:, d.env_idx]
        + p["eta"][:, d.venue_idx]
        + p["tau"][:, d.season_idx]
        + p["beta_age"][:, None] * d.player_age_c[d.player_idx]
    )
    if "zeta" in p:
        out = out + _pad(p["zeta"])[:, d.row_zeta]
    if "delta" in p:
        out = out + _pad(p["delta"])[:, d.row_delta] * d.row_delta_sign
    return out


VARS = ("alpha", "gamma", "beta_age", "sigma_theta", "z_theta", "eta", "tau")
OPTIONAL = ("zeta", "delta")


def _draws(group: xr.Dataset, n: int | None = None) -> dict[str, np.ndarray]:
    """Flatten (chain, draw) into one leading axis, optionally thinned evenly to n draws."""
    stacked = group.stack(sample=("chain", "draw"))
    if n is not None and stacked.sizes["sample"] > n:
        keep = np.linspace(0, stacked.sizes["sample"] - 1, n).round().astype(int)
        stacked = stacked.isel(sample=keep)
    names = [*VARS, *[v for v in OPTIONAL if v in stacked]]
    return {v: np.moveaxis(stacked[v].to_numpy(), -1, 0) for v in names}


def prior_check(
    model: pm.Model, d: ModelData, metric: Metric, cfg: Config
) -> dict[str, float | bool]:
    """Rates implied by the priors alone, at every observed row. Do they look like baseball?"""
    present = [v for v in OPTIONAL if v in model.named_vars]
    prior = pm.sample_prior_predictive(
        draws=cfg.model.prior_check_draws,
        model=model,
        var_names=[*VARS, *present],
        random_seed=cfg.sampling.seed,
    )
    rates = expit(_rows_logit(_draws(prior["prior"].to_dataset()), d)).ravel()
    lo, hi = cfg.model.prior_check_k_range
    share = float(np.mean((rates >= lo) & (rates <= hi)))
    out: dict[str, float | bool] = {f"q{q:g}": float(np.quantile(rates, q)) for q in QUANTILES}
    out["share_in_k_range"] = share
    out["passes"] = share >= cfg.model.prior_check_min_share if metric.name == "k_pct" else True
    return out


def posterior_predictive_check(
    idata: xr.DataTree, d: ModelData, cfg: Config, draws: int = 200
) -> pl.DataFrame:
    """Observed vs replicated spread of hitter rates at each level.

    Rows are aggregated to (hitter, level) so the comparison is on the scale people read
    (a hitter's season rate), keeping hitters with at least `ppc_min_trials` trials.
    """
    rng = np.random.default_rng(cfg.sampling.seed)
    p = expit(_rows_logit(_draws(idata["posterior"].to_dataset(), draws), d))
    is_mlb = (d.env_idx == 2).astype(np.int64)
    key = d.player_idx * 2 + is_mlb
    size = int(key.max()) + 1
    n_g = np.bincount(key, d.n, minlength=size)
    y_g = np.bincount(key, d.y, minlength=size)
    keep = n_g >= cfg.model.ppc_min_trials
    level_of = np.arange(size) % 2
    rep = np.stack([np.bincount(key, rng.binomial(d.n, ps), minlength=size) for ps in p])
    rows = []
    for lv, name in ((0, "aaa"), (1, "mlb")):
        sel = keep & (level_of == lv)
        if not sel.any():
            continue
        obs_rate = y_g[sel] / n_g[sel]
        rep_rate = rep[:, sel] / n_g[sel]
        for q in PPC_QUANTILES:
            rq = np.quantile(rep_rate, q, axis=1)
            o = float(np.quantile(obs_rate, q))
            lo, hi = float(np.quantile(rq, 0.05)), float(np.quantile(rq, 0.95))
            rows.append(
                {"level": name, "quantile": q, "hitters": int(sel.sum()),
                 "observed": round(o, 4), "replicated": round(float(rq.mean()), 4),
                 "rep_90_lo": round(lo, 4), "rep_90_hi": round(hi, 4), "inside": lo <= o <= hi}
            )  # fmt: skip
    return pl.DataFrame(rows)


def variance_components(idata: xr.DataTree) -> pl.DataFrame:
    """SDs on the logit scale: talent, and (v2/v2d) translation and season-to-season change.

    sigma_zeta answers "how much do hitters differ in how they translate?".
    """
    post = idata["posterior"].to_dataset()
    rows = []
    for name, label in (
        ("sigma_theta", "talent between hitters"),
        ("sigma_zeta", "hitter-specific translation"),
        ("sigma_omega", "season-to-season talent change"),
    ):
        if name in post:
            x = post[name].to_numpy().ravel()
            rows.append(
                {"sd": name, "meaning": label, "median": round(float(np.median(x)), 3),
                 "80%": f"[{np.quantile(x, 0.1):.3f}, {np.quantile(x, 0.9):.3f}]"}
            )  # fmt: skip
    return pl.DataFrame(rows)


def level_effects(idata: xr.DataTree) -> pl.DataFrame:
    """PCL and MLB effects vs IL: logit scale and percentage points at a typical IL hitter."""
    post = idata["posterior"].to_dataset().stack(sample=("chain", "draw"))
    alpha = post["alpha"].to_numpy()
    rows = []
    for env in ("PCL", "MLB"):
        g = post["gamma"].sel(env_free=env).to_numpy()
        pts = 100 * (expit(alpha + g) - expit(alpha))
        rows.append(
            {"env": env,
             "logit_median": round(float(np.median(g)), 3),
             "logit_80": f"[{np.quantile(g, 0.1):.3f}, {np.quantile(g, 0.9):.3f}]",
             "baseline_rate": round(100 * float(np.median(expit(alpha))), 2),
             "change_pts_median": round(float(np.median(pts)), 2),
             "change_pts_80": f"[{np.quantile(pts, 0.1):.2f}, {np.quantile(pts, 0.9):.2f}]"}
        )  # fmt: skip
    return pl.DataFrame(rows)


def park_extremes(idata: xr.DataTree, d: ModelData, k: int = 3) -> pl.DataFrame:
    """The k parks most and least favourable to the metric per env (median, logit scale)."""
    eta = idata["posterior"]["eta"].median(dim=("chain", "draw")).to_numpy()
    df = pl.DataFrame(
        {"venue": d.venue_names, "env": [v.split(":")[1] for v in d.venues], "eta": eta}
    )
    out = []
    for env in ("IL", "PCL", "MLB"):
        sub = df.filter(pl.col("env") == env).sort("eta")
        out += [sub.head(k), sub.tail(k)]
    return pl.concat(out).with_columns(pl.col("eta").round(3))
