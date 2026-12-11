from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from wit.cli import app
from wit.config import Config, load_config

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def test_repo_config_loads() -> None:
    cfg = load_config(REPO_CONFIG)
    assert cfg.seasons[0] == 2023
    assert cfg.sampling.max_rhat <= 1.01


def test_request_delay_floor_enforced() -> None:
    raw = yaml.safe_load(REPO_CONFIG.read_text())
    raw["ingest"]["request_delay_s"] = 0.1
    with pytest.raises(ValidationError):
        Config.model_validate(raw)


def test_unsorted_seasons_rejected() -> None:
    raw = yaml.safe_load(REPO_CONFIG.read_text())
    raw["seasons"] = [2025, 2023]
    with pytest.raises(ValidationError):
        Config.model_validate(raw)


def test_cli_config_command() -> None:
    result = CliRunner().invoke(app, ["config", "--path", str(REPO_CONFIG)])
    assert result.exit_code == 0
    assert '"seed": 20261211' in result.output
