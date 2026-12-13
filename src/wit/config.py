"""Typed access to config.yaml. Every tunable number in the project lives there, not in code."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

DEFAULT_CONFIG_PATH = Path("config.yaml")


Level = Literal["mlb", "aaa"]
LEVELS: tuple[Level, ...] = ("mlb", "aaa")


class Paths(BaseModel):
    raw: Path
    warehouse: Path
    posteriors: Path
    results: Path
    reports: Path
    dbt_project: Path


class Sources(BaseModel):
    savant_csv: dict[Level, str]
    statsapi: str
    sport_ids: dict[Level, int]


class Ingest(BaseModel):
    user_agent: str
    window_days: int = Field(gt=0)
    row_cap: int = Field(gt=0)
    request_delay_s: float = Field(ge=1.0)  # never hammer Savant
    max_retries: int = Field(ge=0)
    timeout_s: float = Field(gt=0)


class Thresholds(BaseModel):
    min_aaa_pa: int = Field(gt=0)
    min_prospect_pa: int = Field(gt=0)
    hard_hit_ev: float = Field(gt=0)
    age_reference_mmdd: str = Field(pattern=r"^\d{2}-\d{2}$")


class Quality(BaseModel):
    reconcile_tolerance_pts: float = Field(gt=0)
    min_game_coverage: float = Field(gt=0, le=1)
    null_ev_share_warn: float = Field(gt=0, le=1)
    null_ev_share_error: float = Field(gt=0, le=1)
    max_season_drop: float = Field(gt=0, lt=1)
    min_bbe_for_ev_check: int = Field(gt=0)


class Sampling(BaseModel):
    seed: int
    chains: int = Field(ge=1)
    tune: int = Field(gt=0)
    draws: int = Field(gt=0)
    draws_by_version: dict[str, int] = Field(default_factory=dict)
    target_accept: float = Field(default=0.8, gt=0, lt=1)
    target_accept_by_version: dict[str, float] = Field(default_factory=dict)
    fit_overrides: dict[str, dict[str, float]] = Field(default_factory=dict)
    adaptation: Literal["diag", "low_rank"] = "diag"
    max_rhat: float = Field(gt=1.0)
    min_ess: int = Field(gt=0)


class Validation(BaseModel):
    target_seasons: list[int]
    train_window: int = Field(ge=1)
    n_draws: int = Field(ge=100)
    rate_floor: float = Field(gt=0, lt=0.5)
    age_center: float
    intervals: list[float]
    b3_c_grid: list[float]

    @model_validator(mode="after")
    def _intervals(self) -> Validation:
        if not all(0 < c < 1 for c in self.intervals):
            raise ValueError("intervals must be coverages strictly between 0 and 1")
        return self


class Simulation(BaseModel):
    n_players: int = Field(ge=50)
    replications: int = Field(ge=1)
    base_rate: float = Field(gt=0, lt=1)
    sigma_talent: float = Field(gt=0)
    gamma_mlb: float
    aaa_pa: tuple[int, int]
    mlb_pa: tuple[int, int]
    callup_share: float = Field(gt=0, lt=1)
    selection_slope: float = Field(gt=0)
    mnar_weight: float = Field(ge=0)
    scout_noise_sd: float = Field(gt=0)
    test_players: int = Field(ge=50)
    test_replications: int = Field(ge=1)


class Priors(BaseModel):
    alpha_sd: float = Field(gt=0)
    gamma_sd: float = Field(gt=0)
    beta_age_sd: float = Field(gt=0)
    sigma_theta: float = Field(gt=0)
    sigma_eta: float = Field(gt=0)
    season_sd: float = Field(gt=0)
    sigma_zeta: float = Field(gt=0)
    sigma_omega: float = Field(gt=0)


class ModelCfg(BaseModel):
    priors: Priors
    prior_check_draws: int = Field(ge=50)
    prior_check_k_range: tuple[float, float]
    prior_check_min_share: float = Field(gt=0, le=1)
    ppc_min_trials: int = Field(ge=1)
    drop_terms: dict[str, list[Literal["zeta", "omega"]]] = Field(default_factory=dict)


class Reliability(BaseModel):
    min_half_trials: int = Field(ge=1)


class Production(BaseModel):
    name: str
    target_season: int
    version: str


class Spike(BaseModel):
    start: date
    end: date
    check_players: list[str]

    @model_validator(mode="after")
    def _ordered(self) -> Spike:
        if self.end < self.start:
            raise ValueError("spike.end is before spike.start")
        return self


class Config(BaseModel):
    seasons: list[int]
    paths: Paths
    sources: Sources
    ingest: Ingest
    thresholds: Thresholds
    quality: Quality
    sampling: Sampling
    validation: Validation
    simulation: Simulation
    model: ModelCfg
    reliability: Reliability
    production: Production
    spike: Spike

    @model_validator(mode="after")
    def _seasons_sorted(self) -> Config:
        if self.seasons != sorted(set(self.seasons)):
            raise ValueError("seasons must be unique and ascending")
        for t in self.validation.target_seasons:
            if t - self.validation.train_window < self.seasons[0] or t not in self.seasons:
                raise ValueError(f"target season {t} lacks a full training window in seasons")
        return self


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> Config:
    with path.open() as f:
        return Config.model_validate(yaml.safe_load(f))
