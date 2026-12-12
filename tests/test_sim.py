"""The simulation study's headline result, on the small configured size (slow)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.conftest import config_for
from wit.sim.simulate import simulate
from wit.sim.study import run_study, summarize


def test_world_has_the_configured_shape(tmp_path: Path) -> None:
    s = config_for(tmp_path).simulation
    w = simulate(s, 2000, "mar", np.random.default_rng(0))
    assert abs(w.called_up.mean() - s.callup_share) < 0.08
    # Called-up hitters had better (lower) observed AAA K% than the rest.
    rate = w.y_aaa / w.n_aaa
    assert rate[w.called_up].mean() < rate[~w.called_up].mean()


@pytest.mark.slow
def test_full_population_fit_is_unbiased_under_mar_and_callups_only_is_not(
    tmp_path: Path,
) -> None:
    cfg = config_for(tmp_path)
    s = cfg.simulation
    draws = run_study(s, s.test_players, s.test_replications, cfg.sampling.seed)
    table = summarize(draws, s.gamma_mlb)
    mar = {
        r["estimator"]: r for r in table.filter(table["scenario"] == "mar").iter_rows(named=True)
    }
    a, b = mar["A_all_hitters"], mar["B_callups_only"]
    se_a = a["sd"] / np.sqrt(a["reps"])
    assert abs(a["bias"]) < 3 * se_a + 0.01
    assert b["bias"] > abs(a["bias"]) + 0.02
