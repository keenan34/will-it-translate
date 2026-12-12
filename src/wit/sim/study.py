"""The simulation study: which estimator of the AAA -> MLB shift survives call-up selection?

Estimators of gamma (the true logit shift), on each simulated world:

- A "all hitters": binomial GLMM on every AAA hitter plus call-ups' MLB rows. When selection
  depends only on observed AAA data (MAR), the selection mechanism factors out of this
  likelihood, so A should be unbiased.
- B "call-ups only": the same GLMM fit only on hitters who were called up. Their AAA lines were
  selected for being good, partly by luck, so the MLB comparison looks worse than it is.
- C "naive factor": pooled logit(MLB rate) - logit(AAA rate) among call-ups, the common
  "translation factor". Pure regression to the mean on top of selection.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import logit

from wit.config import Config, Simulation
from wit.models.glmm import fit_glmm
from wit.sim.simulate import Scenario, World, simulate

SCENARIOS: tuple[Scenario, ...] = ("mar", "mnar")
ESTIMATORS = {
    "A_all_hitters": "GLMM, every AAA hitter",
    "B_callups_only": "GLMM, call-ups only",
    "C_naive_factor": "Pooled MLB vs AAA rate, call-ups",
}


def _glmm_gamma(w: World, keep: np.ndarray) -> float:
    """Fit y ~ 1 + is_mlb + (1 | player) on the kept hitters' AAA rows and their MLB rows."""
    up = keep & w.called_up
    ids = np.flatnonzero(keep)
    code = np.full(len(keep), -1)
    code[ids] = np.arange(len(ids))
    mlb_ids = np.flatnonzero(up)
    g = np.concatenate([code[ids], code[mlb_ids]])
    is_mlb = np.concatenate([np.zeros(len(ids)), np.ones(len(mlb_ids))])
    X = np.column_stack([np.ones(len(g)), is_mlb])
    y = np.concatenate([w.y_aaa[ids], w.y_mlb[mlb_ids]]).astype(float)
    n = np.concatenate([w.n_aaa[ids], w.n_mlb[mlb_ids]]).astype(float)
    return float(fit_glmm(X, y, n, g).beta[1])


def estimate(w: World) -> dict[str, float]:
    up = w.called_up
    everyone = np.ones(len(up), dtype=bool)
    naive = logit(w.y_mlb[up].sum() / w.n_mlb[up].sum()) - logit(
        w.y_aaa[up].sum() / w.n_aaa[up].sum()
    )
    return {
        "A_all_hitters": _glmm_gamma(w, everyone),
        "B_callups_only": _glmm_gamma(w, up),
        "C_naive_factor": float(naive),
    }


def run_study(sim: Simulation, players: int, replications: int, seed: int) -> pl.DataFrame:
    """One row per (scenario, replication, estimator) with the estimate of gamma."""
    rows = []
    for si, scenario in enumerate(SCENARIOS):
        for r in range(replications):
            rng = np.random.default_rng([seed, si, r])
            w = simulate(sim, players, scenario, rng)
            for est, value in estimate(w).items():
                rows.append(
                    {"scenario": scenario, "rep": r, "estimator": est, "gamma_hat": value,
                     "callup_share": float(w.called_up.mean())}
                )  # fmt: skip
    return pl.DataFrame(rows)


def summarize(draws: pl.DataFrame, truth: float) -> pl.DataFrame:
    return (
        draws.group_by("scenario", "estimator")
        .agg(
            pl.col("gamma_hat").mean().alias("mean"),
            (pl.col("gamma_hat").mean() - truth).alias("bias"),
            pl.col("gamma_hat").std().alias("sd"),
            ((pl.col("gamma_hat") - truth) ** 2).mean().sqrt().alias("rmse"),
            pl.col("gamma_hat").quantile(0.05).alias("q05"),
            pl.col("gamma_hat").quantile(0.95).alias("q95"),
            pl.len().alias("reps"),
        )
        .with_columns(pl.col(pl.Float64).round(4))
        .sort("scenario", "estimator")
    )


def write_study(cfg: Config, draws: pl.DataFrame) -> Path:
    sim = cfg.simulation
    out = cfg.paths.results
    out.mkdir(parents=True, exist_ok=True)
    draws.write_csv(out / "sim_study.csv")
    table = summarize(draws, sim.gamma_mlb)
    head = "| " + " | ".join(table.columns) + " |"
    rule = "| " + " | ".join("---" for _ in table.columns) + " |"
    body = ["| " + " | ".join(str(v) for v in r) + " |" for r in table.iter_rows()]
    share = float(draws["callup_share"].mean())  # type: ignore[arg-type]
    lines = [
        "# Simulation study: does call-up selection bias the translation?",
        "",
        f"Truth: AAA K% {sim.base_rate:.0%}, talent SD {sim.sigma_talent} (logit), "
        f"MLB shift gamma = **{sim.gamma_mlb}** (logit). {sim.n_players} hitters per world, "
        f"{draws['rep'].n_unique()} worlds per scenario, about {share:.0%} called up.",
        "",
        "- **MAR**: call-ups chosen on observed AAA K% only.",
        "- **MNAR**: call-ups also chosen on a hidden scouting signal tied to true talent.",
        "",
        *[f"- **{k}**: {v}" for k, v in ESTIMATORS.items()],
        "",
        head,
        rule,
        *body,
        "",
    ]
    path = out / "sim_study.md"
    path.write_text("\n".join(lines))
    return path
