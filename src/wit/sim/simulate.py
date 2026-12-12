"""A simulated AAA -> MLB world with known truth, to test how call-up selection biases estimates.

Each hitter has a true talent theta on the logit scale. Everyone gets AAA plate appearances;
some get called up and get MLB plate appearances, where the true rate is shifted by gamma.
Call-ups favour hitters whose *observed* AAA strikeout rate was low:

- MAR: selection depends only on the observed AAA rate (data the model sees).
- MNAR: selection also depends on a hidden scouting signal correlated with true talent
  (information the model never sees), as real front offices do.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit, logit

from wit.config import Simulation

Scenario = Literal["mar", "mnar"]
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class World:
    theta: FloatArray  # true talent
    n_aaa: IntArray
    y_aaa: IntArray
    called_up: BoolArray
    n_mlb: IntArray  # meaningful only where called_up
    y_mlb: IntArray


def _standardize(x: FloatArray) -> FloatArray:
    out: FloatArray = (x - x.mean()) / x.std()
    return out


def simulate(sim: Simulation, players: int, scenario: Scenario, rng: np.random.Generator) -> World:
    alpha = float(logit(sim.base_rate))
    theta = rng.normal(0.0, sim.sigma_talent, players)
    n_aaa = rng.integers(sim.aaa_pa[0], sim.aaa_pa[1] + 1, players)
    y_aaa = rng.binomial(n_aaa, expit(alpha + theta))

    # Higher score = more likely called up. A low strikeout rate is good, hence the minus signs.
    score = _standardize(-(y_aaa / n_aaa))
    if scenario == "mnar":
        scouting = -theta + rng.normal(0.0, sim.scout_noise_sd, players)
        score = score + sim.mnar_weight * _standardize(scouting)
    cut = np.quantile(score, 1 - sim.callup_share)
    called_up = rng.random(players) < expit(sim.selection_slope * (score - cut))

    n_mlb = rng.integers(sim.mlb_pa[0], sim.mlb_pa[1] + 1, players)
    y_mlb = rng.binomial(n_mlb, expit(alpha + sim.gamma_mlb + theta))
    return World(theta, n_aaa, y_aaa, called_up, n_mlb, y_mlb)
