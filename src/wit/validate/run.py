"""Scores every model on every fold and metric, and writes the comparison tables."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit, logit

from wit.config import Config
from wit.features.build import METRICS, league_rate
from wit.models.baselines import MODELS, Context, Model, ModelUnavailable
from wit.validate.calibration import calibration_table
from wit.validate.metrics import interval_coverage, log_score_per_trial, weighted_rmse
from wit.validate.splits import bridge_pairs, folds, holdout_set, training_frame

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Results:
    scores: pl.DataFrame  # fold, metric, model, log_score, rmse, cov.., n_hitters, n_trials
    params: pl.DataFrame  # fitted parameters per fold, metric, model
    calibration: pl.DataFrame  # decile tables per fold, metric, model
    folds: pl.DataFrame  # holdout size per fold


def run_validation(
    cfg: Config, rows: pl.DataFrame, models: dict[str, Model] | None = None
) -> Results:
    models = models or MODELS
    scores, params, calib, sizes = [], [], [], []
    for fi, fold in enumerate(folds(cfg)):
        train = training_frame(rows, fold)
        hold = holdout_set(rows, fold)
        if not hold.features["batter_id"].equals(hold.outcomes["batter_id"]):
            raise ValueError("holdout features and outcomes are misaligned")
        ctx = Context(cfg, fold, train, bridge_pairs(train), hold)
        sizes.append(
            {"fold": fold.name, "target": fold.target, "train": str(fold.train_seasons),
             "holdout_hitters": hold.features.height, "bridge_pairs": ctx.pairs.height}
        )  # fmt: skip
        for mi, m in enumerate(METRICS):
            n_all = hold.outcomes[m.den].to_numpy()
            mask = n_all > 0
            k, n = hold.outcomes[m.num].to_numpy()[mask], n_all[mask]
            for ki, (name, model) in enumerate(models.items()):
                rng = np.random.default_rng([cfg.sampling.seed, fi, mi, ki])
                try:
                    pred = model(ctx, m, rng)
                except ModelUnavailable as e:
                    log.warning("%s %s %s skipped: %s", fold.name, m.name, name, e)
                    continue
                draws = pred.draws[mask]
                row = {
                    "fold": fold.name, "metric": m.name, "model": name,
                    "log_score": log_score_per_trial(k, n, draws),
                    "rmse": weighted_rmse(k, n, draws),
                    "n_hitters": int(mask.sum()), "n_trials": int(n.sum()),
                }  # fmt: skip
                for c in cfg.validation.intervals:
                    row[f"cov{round(c * 100)}"] = interval_coverage(k, n, draws, c, rng)
                # 80% coverage by MLB volume tercile. Missing variance in a model (e.g. real
                # change in a hitter between levels) shows up where binomial noise is smallest.
                band = np.digitize(n, np.quantile(n, [1 / 3, 2 / 3]))
                for b, label in enumerate(("low", "mid", "high")):
                    sel = band == b
                    row[f"cov80_{label}_volume"] = interval_coverage(
                        k[sel], n[sel], draws[sel], 0.8, rng
                    )
                scores.append(row)
                params += [
                    {"fold": fold.name, "metric": m.name, "model": name, "param": p, "value": v}
                    for p, v in pred.params.items()
                ]
                calib.append(
                    calibration_table(k, n, draws).with_columns(
                        pl.lit(fold.name).alias("fold"),
                        pl.lit(m.name).alias("metric"),
                        pl.lit(name).alias("model"),
                    )
                )
            log.info("%s %s scored", fold.name, m.name)
    scored = pl.DataFrame(scores)
    b0 = scored.filter(pl.col("model") == "B0").select(
        "fold", "metric", pl.col("log_score").alias("b0")
    )
    scored = (
        scored.join(b0, on=["fold", "metric"])
        .with_columns(((pl.col("log_score") - pl.col("b0")) * 1000).alias("skill_vs_b0_milli"))
        .drop("b0")
    )
    return Results(scored, pl.DataFrame(params), pl.concat(calib), pl.DataFrame(sizes))


# --- reporting ---


def _md(df: pl.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |"
    rule = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.iter_rows()]
    return "\n".join([head, rule, *body])


def _wide_bold_best(df: pl.DataFrame, value: str, higher_better: bool) -> pl.DataFrame:
    """metric x model table of `value` averaged over folds, best per row in bold.

    A model not yet scored on a metric (e.g. V1 before its fits) shows a dash.
    """
    avg = df.group_by("metric", "model").agg(pl.col(value).mean()).sort("metric", "model")
    wide = avg.pivot(on="model", index="metric", values=value)
    model_cols = [c for c in wide.columns if c != "metric"]
    out = []
    for r in wide.iter_rows(named=True):
        vals = {c: r[c] for c in model_cols if r[c] is not None}
        best = (max if higher_better else min)(vals, key=lambda c: vals[c])
        out.append(
            {"metric": r["metric"]}
            | {
                c: "-" if r[c] is None else (f"**{r[c]:.2f}**" if c == best else f"{r[c]:.2f}")
                for c in model_cols
            }
        )
    order = {m.name: i for i, m in enumerate(METRICS)}
    return pl.DataFrame(out).sort(pl.col("metric").replace_strict(order))


def translation_table(cfg: Config, rows: pl.DataFrame, res: Results) -> pl.DataFrame:
    """B4's MLB level effect per metric, in percentage points for a league-average AAA hitter."""
    out = []
    for fold in folds(cfg):
        train = training_frame(rows, fold)
        for m in METRICS:
            beta = res.params.filter(
                (pl.col("fold") == fold.name) & (pl.col("metric") == m.name)
                & (pl.col("model") == "B4") & (pl.col("param") == "beta_mlb")
            )["value"].item()  # fmt: skip
            aaa = league_rate(train, m, "aaa", fold.last_train)
            out.append(
                {"fold": fold.name, "metric": m.name, "aaa_league": round(100 * aaa, 2),
                 "mlb_effect_logit": round(beta, 3),
                 "translated": round(100 * float(expit(logit(aaa) + beta)), 2),
                 "change_pts": round(100 * (float(expit(logit(aaa) + beta)) - aaa), 2)}
            )  # fmt: skip
    return pl.DataFrame(out)


def write_results(cfg: Config, rows: pl.DataFrame, res: Results) -> Path:
    out = cfg.paths.results
    out.mkdir(parents=True, exist_ok=True)
    res.scores.write_csv(out / "baselines.csv")
    res.params.write_csv(out / "baseline_params.csv")
    res.calibration.write_csv(out / "calibration.csv")
    covs = [f"cov{round(c * 100)}" for c in cfg.validation.intervals]
    lines = [
        "# Baseline validation",
        "",
        "Time-ordered folds; every number is averaged over F1 and F2.",
        "",
        "## Folds",
        "",
        _md(res.folds),
        "",
        "## Log-score skill vs B0 (milli-nats per trial; higher is better)",
        "",
        _md(_wide_bold_best(res.scores, "skill_vs_b0_milli", higher_better=True)),
        "",
        "## PA-weighted RMSE of the projected rate (x100; lower is better)",
        "",
        _md(
            _wide_bold_best(
                res.scores.with_columns(pl.col("rmse") * 100), "rmse", higher_better=False
            )
        ),
        "",
        "## Predictive interval coverage (target: the nominal level)",
        "",
        "The volume columns split hitters into terciles of MLB trials. A model that is missing",
        "a source of variance under-covers most where binomial noise is smallest (high volume).",
        "",
        _md(
            res.scores.group_by("metric", "model")
            .agg(
                *[pl.col(c).mean().round(3) for c in covs],
                *[pl.col(f"cov80_{v}_volume").mean().round(3) for v in ("low", "mid", "high")],
            )
            .sort(
                pl.col("metric").replace_strict({m.name: i for i, m in enumerate(METRICS)}), "model"
            )
        ),
        "",
        "## MLB level effect from B4 (league-average AAA hitter)",
        "",
        _md(translation_table(cfg, rows, res)),
        "",
        "## Fitted baseline parameters",
        "",
        _md(
            res.params.with_columns(pl.col("value").round(4))
            .pivot(on="param", index=["fold", "metric", "model"], values="value")
            .sort("fold", "metric", "model")
        ),
        "",
    ]
    path = out / "baselines.md"
    path.write_text("\n".join(lines))
    return path
