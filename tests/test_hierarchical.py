"""The Bayesian v1 model: structure, the diagnostics gate, projection, and recovery (slow)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pymc as pm
import pytest
import xarray as xr
from scipy.special import expit, logit

from tests.conftest import config_for
from wit.features.build import COUNT_COLUMNS, METRIC_BY_NAME
from wit.models.hierarchical import (
    Diagnostics,
    DiagnosticsError,
    build_v1,
    check_diagnostics,
    diagnose,
    model_data,
    predict_v1,
    sample,
)

K = METRIC_BY_NAME["k_pct"]


def venue_rows(
    seed: int = 0,
    players: int = 200,
    gamma_mlb: float = 0.3,
    parks: int = 2,
    zeta_sd: float = 0.0,
    mlb_share: float = 0.4,
) -> pl.DataFrame:
    """Hitters with AAA rows at two parks and, for ~40%, MLB rows: venue-grain like the mart.

    zeta_sd plants a hitter-specific MLB translation (the v2 term).
    """
    rng = np.random.default_rng(seed)
    theta = rng.normal(0, 0.35, players)
    zeta = rng.normal(0, zeta_sd, players) if zeta_sd else np.zeros(players)
    rows = []
    for season in (2023, 2024):
        for i in range(players):
            spots = [("aaa", "IL" if i % 3 else "PCL", 10 + i % parks)]
            if rng.random() < mlb_share:
                spots.append(("mlb", "MLB", 30 + i % parks))
            for level, env, venue in spots:
                pa = int(rng.integers(60, 400))
                shift = gamma_mlb + zeta[i] if level == "mlb" else (0.1 if env == "PCL" else 0.0)
                rec = dict.fromkeys(COUNT_COLUMNS, 0) | {
                    "pa": pa,
                    "k": int(rng.binomial(pa, expit(logit(0.22) + theta[i] + shift))),
                }
                rows.append(
                    {"batter_id": 1000 + i, "season": season, "level": level, "env": env,
                     "venue_id": venue, "venue_name": f"Park {venue}",
                     "age_mid": 25.0 + i % 6 + (season - 2023)} | rec
                )  # fmt: skip
    return pl.DataFrame(rows)


def test_model_data_indexes_venue_by_level() -> None:
    d = model_data(venue_rows(), K)
    assert d.venues == ["10:IL", "11:IL", "10:PCL", "11:PCL", "30:MLB", "31:MLB"]
    assert list(d.venue_env) == [0, 0, 1, 1, 2, 2]
    assert list(d.venue_level) == [0, 0, 0, 0, 1, 1]
    assert d.seasons == [2023, 2024]
    assert set(np.unique(d.env_idx)) == {0, 1, 2}
    assert len(d.players) == 200 and d.player_idx.max() == 199


def test_model_builds_with_expected_coords(tmp_path: Path) -> None:
    cfg = config_for(tmp_path)
    model = build_v1(model_data(venue_rows(), K), cfg.model.priors)
    assert list(model.coords["env_free"]) == ["PCL", "MLB"]
    assert len(model.coords["player"]) == 200
    names = {rv.name for rv in model.free_RVs}
    assert {
        "alpha",
        "gamma",
        "z_theta_raw",
        "z_eta_IL",
        "z_eta_MLB",
        "tau",
        "beta_age",
        "sigma_eta",
    } <= names


def test_talent_is_net_of_mean_and_age(tmp_path: Path) -> None:
    d = model_data(venue_rows(), K)
    model = build_v1(d, config_for(tmp_path).model.priors)
    z = pm.draw(model["z_theta"], draws=20, random_seed=1)
    assert np.allclose(z.sum(axis=1), 0, atol=1e-8)
    assert np.allclose(z @ d.player_age_c, 0, atol=1e-6)


CLEAN = Diagnostics(1.004, 900, 850, 0, "alpha")


@pytest.mark.parametrize(
    "diag",
    [
        Diagnostics(1.02, 900, 850, 0, "z_theta"),
        Diagnostics(1.004, 300, 850, 0, "alpha"),
        Diagnostics(1.004, 900, 350, 0, "alpha"),
        Diagnostics(1.004, 900, 850, 3, "alpha"),
    ],
)
def test_gate_rejects_bad_sampling(tmp_path: Path, diag: Diagnostics) -> None:
    with pytest.raises(DiagnosticsError):
        check_diagnostics(diag, config_for(tmp_path))


def test_gate_accepts_clean_sampling(tmp_path: Path) -> None:
    check_diagnostics(CLEAN, config_for(tmp_path))


def test_diagnose_reads_a_posterior() -> None:
    rng = np.random.default_rng(0)
    tree = xr.DataTree.from_dict(
        {
            "posterior": xr.Dataset(
                {"alpha": (("chain", "draw"), rng.normal(size=(4, 500)) + np.arange(4)[:, None])}
            ),
            "sample_stats": xr.Dataset({"diverging": (("chain", "draw"), np.zeros((4, 500)))}),
        }
    )
    d = diagnose(tree)
    assert d.max_rhat > 1.1 and d.divergences == 0 and d.worst_rhat_var == "alpha"


def fake_posterior(players: list[int], draws: int = 50) -> xr.DataTree:
    shape = (2, draws)
    post = xr.Dataset(
        {
            "alpha": (("chain", "draw"), np.full(shape, logit(0.2))),
            "gamma": (("chain", "draw", "env_free"), np.zeros((*shape, 2))),
            "beta_age": (("chain", "draw"), np.zeros(shape)),
            "sigma_theta": (("chain", "draw"), np.full(shape, 0.3)),
            "z_theta": (("chain", "draw", "player"), np.zeros((*shape, len(players)))),
            "tau": (("chain", "draw", "season"), np.zeros((*shape, 2))),
        },
        coords={"env_free": ["PCL", "MLB"], "player": players, "season": [2023, 2024]},
    )
    post["gamma"].loc[{"env_free": "MLB"}] = 0.5
    const = xr.Dataset(
        {"player_age_c": ("player", np.zeros(len(players))), "age_mean": ((), 26.0)},
        coords={"player": players},
    )
    return xr.DataTree.from_dict({"posterior": post, "constant_data": const})


def test_predict_uses_mlb_effect_and_prior_for_unseen_hitters() -> None:
    idata = fake_posterior([1, 2, 3])
    draws = predict_v1(
        idata, np.array([2, 99]), np.array([26.0, 26.0]), 200, np.random.default_rng(0)
    )
    assert draws.shape == (2, 200)
    # Known hitter has z = 0: every draw sits at expit(logit(.2) + .5).
    assert np.allclose(draws[0], expit(logit(0.2) + 0.5))
    # Unseen hitter gets talent from the prior, so his draws spread out.
    assert draws[1].std() > 0.02


@pytest.mark.slow
def test_recovers_mlb_effect(tmp_path: Path) -> None:
    cfg = config_for(tmp_path)
    d = model_data(venue_rows(seed=3, players=200, gamma_mlb=0.3, parks=8), K)
    idata, _ = sample(build_v1(d, cfg.model.priors), cfg, chains=2, draws=300, tune=800)
    g = idata["posterior"]["gamma"].sel(env_free="MLB").to_numpy().ravel()
    lo, hi = np.quantile(g, [0.02, 0.98])
    assert lo < 0.3 < hi
    assert diagnose(idata).divergences == 0


# --- v2 / v2d ---


def test_v2_indexes_bridge_and_two_season_hitters() -> None:
    rows = venue_rows()
    d = model_data(rows, K)
    both = rows.group_by("batter_id").agg(pl.col("level").n_unique().alias("k"))
    assert set(d.bridge) == set(both.filter(pl.col("k") == 2)["batter_id"])
    is_mlb = d.env_idx == 2
    assert (d.row_zeta[~is_mlb] == -1).all()  # zeta only ever touches MLB rows
    assert (d.row_zeta[is_mlb] >= 0).all()  # every MLB hitter here also has AAA rows
    assert set(np.unique(d.row_delta_sign)) == {-1.0, 1.0}  # everyone has both seasons


@pytest.mark.parametrize(
    ("version", "extra"),
    [("v2", {"z_zeta", "sigma_zeta"}), ("v2d", {"z_zeta", "sigma_zeta", "z_delta", "sigma_omega"})],
)
def test_v2_versions_add_their_terms(tmp_path: Path, version: str, extra: set[str]) -> None:
    from wit.models.hierarchical import build_model

    model = build_model(model_data(venue_rows(), K), config_for(tmp_path).model.priors, version)
    assert extra <= {rv.name for rv in model.free_RVs}
    zeta = pm.draw(model["zeta"], draws=10, random_seed=2)
    assert np.allclose(zeta.sum(axis=1), 0, atol=1e-8)  # translation deviations sum to zero


def test_predict_v2_uses_own_translation_or_a_fresh_one() -> None:
    idata = fake_posterior([1, 2, 3])
    post = idata["posterior"].to_dataset()
    shape = (post.sizes["chain"], post.sizes["draw"])
    post["sigma_zeta"] = (("chain", "draw"), np.full(shape, 0.3))
    post["zeta"] = (("chain", "draw", "bridge"), np.full((*shape, 1), 0.4))
    post = post.assign_coords(bridge=[2])
    tree = xr.DataTree.from_dict(
        {"posterior": post, "constant_data": idata["constant_data"].to_dataset()}
    )
    draws = predict_v1(tree, np.array([2, 3]), np.array([26.0, 26.0]), 400,
                       np.random.default_rng(0))  # fmt: skip
    # Hitter 2 had MLB rows: his own +0.4 translation, no extra spread.
    assert np.allclose(draws[0], expit(logit(0.2) + 0.5 + 0.4))
    # Hitter 3 never played in MLB in the window: a fresh translation, so his draws spread.
    assert draws[1].std() > 0.02


@pytest.mark.slow
def test_v2_recovers_translation_spread(tmp_path: Path) -> None:
    from wit.models.hierarchical import build_model

    cfg = config_for(tmp_path)
    rows = venue_rows(seed=5, players=400, gamma_mlb=0.3, parks=8, zeta_sd=0.4, mlb_share=0.6)
    d = model_data(rows, K)
    idata, _ = sample(build_model(d, cfg.model.priors, "v2"), cfg, chains=2, draws=400, tune=800)
    s = idata["posterior"]["sigma_zeta"].to_numpy().ravel()
    lo, hi = np.quantile(s, [0.02, 0.98])
    assert lo < 0.4 < hi
    assert diagnose(idata).divergences == 0


def test_dropped_terms_are_absent(tmp_path: Path) -> None:
    from wit.models.hierarchical import build_model

    priors = config_for(tmp_path).model.priors
    model = build_model(model_data(venue_rows(), K), priors, "v2d", drop=("zeta",))
    names = {rv.name for rv in model.free_RVs}
    assert "sigma_zeta" not in names and "sigma_omega" in names
