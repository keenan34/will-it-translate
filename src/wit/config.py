"""Typed access to config.yaml. Every tunable number in the project lives there, not in code."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

DEFAULT_CONFIG_PATH = Path("config.yaml")


class Paths(BaseModel):
    raw: Path
    warehouse: Path
    posteriors: Path
    results: Path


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


class Sampling(BaseModel):
    seed: int
    chains: int = Field(ge=1)
    tune: int = Field(gt=0)
    draws: int = Field(gt=0)
    max_rhat: float = Field(gt=1.0)
    min_ess: int = Field(gt=0)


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
    ingest: Ingest
    thresholds: Thresholds
    sampling: Sampling
    spike: Spike

    @model_validator(mode="after")
    def _seasons_sorted(self) -> Config:
        if self.seasons != sorted(set(self.seasons)):
            raise ValueError("seasons must be unique and ascending")
        return self


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> Config:
    with path.open() as f:
        return Config.model_validate(yaml.safe_load(f))
