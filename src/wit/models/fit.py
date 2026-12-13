"""Fits the Bayesian model for one metric and fold: checks, sampling, the gate, and a report."""

from __future__ import annotations

import logging
from pathlib import Path

import polars as pl

from wit.config import Config
from wit.features.build import Metric
from wit.models import checks
from wit.models.hierarchical import (
    DiagnosticsError,
    attach_player_ages,
    build_model,
    check_diagnostics,
    diagnose,
    model_data,
    posterior_path,
    sample,
    save,
)
from wit.validate.splits import Fold, training_frame

log = logging.getLogger(__name__)


class PriorCheckError(Exception):
    """The priors imply implausible rates before seeing any data."""


def _md(df: pl.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |"
    rule = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.iter_rows()]
    return "\n".join([head, rule, *body])


def fit_v1(cfg: Config, venue_rows: pl.DataFrame, metric: Metric, fold: Fold) -> Path:
    return fit_model(cfg, venue_rows, metric, fold, "v1")


def fit_model(
    cfg: Config, venue_rows: pl.DataFrame, metric: Metric, fold: Fold, version: str = "v1"
) -> Path:
    """Fit, gate and save. Returns the checks report path. Raises if any check fails.

    A posterior that fails the diagnostics gate is saved as *.failed.nc for inspection and is
    never picked up by validation.
    """
    train = training_frame(venue_rows, fold)
    d = model_data(train, metric)
    drop = tuple(cfg.model.drop_terms.get(metric.name, [])) if version != "v1" else ()
    model = build_model(d, cfg.model.priors, version, drop)
    log.info(
        "%s %s %s: %d rows, %d hitters (%d bridge, %d two-season), %d parks", version,
        metric.name, fold.name, len(d.y), len(d.players), len(d.bridge), len(d.two_season),
        len(d.venues),
    )  # fmt: skip

    prior = checks.prior_check(model, d, metric, cfg)
    if not prior["passes"]:
        raise PriorCheckError(f"{metric.name}: prior predictive check failed: {prior}")

    s = cfg.sampling
    over = s.fit_overrides.get(f"{version}/{metric.name}", {})
    draws = int(over.get("draws", s.draws_by_version.get(version, s.draws)))
    accept = over.get("target_accept", s.target_accept_by_version.get(version, s.target_accept))
    idata, seconds = sample(model, cfg, draws=draws, target_accept=accept)
    attach_player_ages(idata, d)
    diag = diagnose(idata)
    path = posterior_path(cfg, metric, fold.name, version)
    try:
        check_diagnostics(diag, cfg)
    except DiagnosticsError:
        save(idata, path.with_suffix(".failed.nc"))
        raise
    save(idata, path)
    log.info("%s %s %s: sampled in %.0f s, %s", version, metric.name, fold.name, seconds, diag)

    s = cfg.sampling
    lines = [
        f"# {version} checks: {metric.label}, {fold.name} (train {fold.train_seasons})",
        "",
        f"{len(d.y):,} rows, {len(d.players):,} hitters, {len(d.venues)} parks. "
        f"Sampling: nutpie, {s.chains} chains x {draws} draws ({s.tune} tune), "
        f"{seconds:.0f} s.",
        "",
        f"## Diagnostics (gate: R-hat < {s.max_rhat}, ESS > {s.min_ess}, no divergences)",
        "",
        f"- max R-hat **{diag.max_rhat:.4f}** ({diag.worst_rhat_var})",
        f"- min bulk ESS **{diag.min_ess_bulk:.0f}**, min tail ESS **{diag.min_ess_tail:.0f}**",
        f"- divergences **{diag.divergences}**",
        "",
        "## Prior predictive (rates implied by the priors alone)",
        "",
        _md(
            pl.DataFrame(
                [{k: round(v, 4) if isinstance(v, float) else v for k, v in prior.items()}]
            )
        ),
        "",
        "## Level effects vs International League",
        "",
        _md(checks.level_effects(idata)),
        "",
        "## Variance components (logit scale)",
        "",
        _md(checks.variance_components(idata)),
        "",
        "## Posterior predictive: spread of hitter rates, observed vs replicated",
        "",
        _md(checks.posterior_predictive_check(idata, d, cfg)),
        "",
        "## Park effects: extremes per level (logit scale, posterior median)",
        "",
        _md(checks.park_extremes(idata, d)),
        "",
    ]
    out = cfg.paths.results / f"{version}_checks" / f"{metric.name}_{fold.name}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    return out
