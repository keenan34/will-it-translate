from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from tests.conftest import config_for
from tests.validation_fixtures import synthetic_rows
from wit.features.build import METRIC_BY_NAME, league_rate
from wit.models.baselines import (
    MODELS,
    Context,
    b0_league_average,
    b1_raw_aaa,
    b3_marcel,
    fit_beta_phi,
    fit_shift,
)
from wit.validate.run import run_validation
from wit.validate.splits import Fold, bridge_pairs, holdout_set, training_frame

K = METRIC_BY_NAME["k_pct"]
FOLD = Fold("F1", 2025, (2023, 2024))


def context(tmp_path: Path, **kw: float) -> Context:
    rows = synthetic_rows(**kw)  # type: ignore[arg-type]
    train = training_frame(rows, FOLD)
    return Context(config_for(tmp_path), FOLD, train, bridge_pairs(train), holdout_set(rows, FOLD))


def test_fit_shift_recovers_planted_delta() -> None:
    rng = np.random.default_rng(0)
    base = rng.uniform(0.15, 0.3, 3000)
    n = rng.integers(50, 500, 3000).astype(float)
    k = rng.binomial(n.astype(int), expit(logit(base) + 0.4)).astype(float)
    assert abs(fit_shift(k, n, base) - 0.4) < 0.02


def test_fit_beta_phi_recovers_planted_phi() -> None:
    rng = np.random.default_rng(1)
    mu = rng.uniform(0.15, 0.3, 4000)
    p = rng.beta(mu * 80, (1 - mu) * 80)
    n = rng.integers(100, 600, 4000).astype(float)
    k = rng.binomial(n.astype(int), p).astype(float)
    assert 65 < fit_beta_phi(k, n, mu) < 98


def test_b0_predicts_last_seasons_mlb_league_rate(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    draws = b0_league_average(ctx, K, np.random.default_rng(0)).draws
    target = league_rate(ctx.train, K, "mlb", 2024)
    assert np.allclose(draws.mean(axis=1), target, atol=0.01)


def test_b1_falls_back_to_league_when_no_trials(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    feats = ctx.holdout.features.with_columns(
        **{K.den: 0, K.num: 0}
    )  # every holdout hitter has no AAA trials
    ctx = Context(ctx.cfg, ctx.fold, ctx.train, ctx.pairs, ctx.holdout.__class__(
        feats, ctx.holdout.outcomes))  # fmt: skip
    draws = b1_raw_aaa(ctx, K, np.random.default_rng(0)).draws
    assert np.allclose(draws.mean(axis=1), league_rate(ctx.train, K, "aaa", 2024), atol=0.01)


def test_b3_shrinks_and_finds_the_mlb_shift(tmp_path: Path) -> None:
    pred = b3_marcel(context(tmp_path, mlb_shift=0.3), K, np.random.default_rng(0))
    assert pred.params["c"] > 0  # noisy AAA rates should be regressed
    assert 0.15 < pred.params["delta"] < 0.45


def test_every_model_returns_valid_draws(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    for name, model in MODELS.items():
        draws = model(ctx, K, np.random.default_rng(0)).draws
        assert draws.shape == (ctx.holdout.features.height, ctx.cfg.validation.n_draws), name
        assert ((draws > 0) & (draws < 1)).all(), name


def test_glmm_beats_naive_baselines_on_synthetic_world(tmp_path: Path) -> None:
    cfg = config_for(tmp_path)
    res = run_validation(cfg, synthetic_rows(players=500))
    k = res.scores.filter(res.scores["metric"] == "k_pct")
    score = dict(zip(k["model"] + "-" + k["fold"], k["log_score"], strict=True))
    for fold in ("F1", "F2"):
        assert score[f"B4-{fold}"] > score[f"B1-{fold}"]
        assert score[f"B4-{fold}"] > score[f"B0-{fold}"]
