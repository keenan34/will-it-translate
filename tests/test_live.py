"""Real requests against Savant and the MLB Stats API. Never run in CI: `make test-network`."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from tests.conftest import config_for
from wit.ingest.http import PoliteClient
from wit.ingest.savant import ingest_level_season, partition_path
from wit.ingest.statsapi import season_dates
from wit.ingest.windows import Window

pytestmark = pytest.mark.network


@pytest.mark.parametrize("level", ["aaa", "mlb"])
def test_one_day_pull(tmp_path: Path, level: str) -> None:
    cfg = config_for(tmp_path)
    day = Window(date(2025, 6, 3), date(2025, 6, 3))
    client = PoliteClient(cfg.ingest)
    try:
        ingest_level_season(client, cfg, level, 2025, [day])  # type: ignore[arg-type]
    finally:
        client.close()
    df = pl.read_parquet(partition_path(cfg.paths.raw, level, 2025, day))  # type: ignore[arg-type]
    assert df.height > 1000
    assert {"game_pk", "batter", "zone", "launch_speed", "description"} <= set(df.columns)


def test_season_dates_live(tmp_path: Path) -> None:
    cfg = config_for(tmp_path)
    client = PoliteClient(cfg.ingest)
    try:
        start, end = season_dates(client, cfg, "aaa", 2025)
    finally:
        client.close()
    assert start.month == 3 and end.month == 9
