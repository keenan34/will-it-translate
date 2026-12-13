"""Builds the real dbt project on the hand-built fixture lake and checks every count.

Expected counts come from the hand-written oracle in tests/fixtures/warehouse.py, so these
tests check the SQL flag definitions, not just that the models run.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import pytest

from tests.conftest import config_for
from tests.fixtures import warehouse as fx
from wit.transform import dbt_build

Query = Callable[..., list[tuple[Any, ...]]]


@pytest.fixture(scope="module")
def con(tmp_path_factory: pytest.TempPathFactory) -> duckdb.DuckDBPyConnection:
    tmp = tmp_path_factory.mktemp("wh")
    cfg = config_for(tmp)
    fx.build(cfg.paths.raw)
    assert dbt_build(cfg, artifacts=tmp / "dbt"), "dbt build failed on fixtures"
    # dbt-duckdb keeps its connection open in this process, so match its (read-write) config.
    return duckdb.connect(str(cfg.paths.warehouse))


@pytest.fixture
def q(con: duckdb.DuckDBPyConnection) -> Query:
    """Run a query and fetch every row (DuckDB 2 blocks a connection with a half-read result)."""

    def run(sql: str, params: list[Any] | None = None) -> list[tuple[Any, ...]]:
        return con.execute(sql, params or []).fetchall()

    return run


CASES = [
    (1001, 2024, "IL"),
    (1001, 2025, "MLB"),
    (1002, 2024, "PCL"),
    (1003, 2024, "MLB"),
    (1003, 2025, "MLB"),
    (1004, 2025, "IL"),
]


@pytest.mark.parametrize(("batter", "season", "env"), CASES)
def test_counts_match_hand_written_oracle(q: Query, batter: int, season: int, env: str) -> None:
    cols = ", ".join(fx.COUNT_KEYS)
    rows = q(
        f"select {cols} from player_season_level where batter_id = ? and season = ? and env = ?",
        [batter, season, env],
    )
    assert len(rows) == 1
    assert dict(zip(fx.COUNT_KEYS, rows[0], strict=True)) == fx.expected_counts(batter, season, env)


def test_every_player_season_is_accounted_for(q: Query) -> None:
    assert q("select count(*) from player_season_level") == [(len(CASES),)]


def test_bridge_flags(con: duckdb.DuckDBPyConnection) -> None:
    df = con.sql(
        "select batter_id, season, is_bridge_same, is_bridge_next, first_mlb_season "
        "from cohorts order by batter_id, season"
    ).pl()
    bridge = df.filter(pl.col("is_bridge_next"))
    assert bridge.select("batter_id", "season").rows() == [(1001, 2024)]
    assert not df["is_bridge_same"].any()
    first = dict(df.select("batter_id", "first_mlb_season").unique().rows())
    assert first[1001] == 2025 and first[1003] == 2024 and first[1004] is None


def test_age_at_season_midpoint(q: Query) -> None:
    sql = "select age_mid from player_season_level where batter_id = 1001 and season = 2024"
    assert q(sql) == [(24.0,)]


def test_coverage_ignores_postponed_games(q: Query) -> None:
    sql = (
        "select games_final, games_in_savant, coverage from qa_coverage "
        "where level = 'aaa' and season = 2024"
    )
    assert q(sql) == [(2, 2, 1.0)]


def test_venue_split_sums_to_player_season(q: Query) -> None:
    sql = """
        select count(*) from (
            select batter_id, season, env, sum(pa) as pa, sum(bip) as bip
            from player_season_level_venue group by all
        ) v join player_season_level p using (batter_id, season, env)
        where v.pa != p.pa or v.bip != p.bip
    """
    assert q(sql) == [(0,)]


def test_reconciliation_test_fails_on_bad_official_totals(tmp_path: Path) -> None:
    """The data tests must actually bite: skew the official K count and the build fails."""
    cfg = config_for(tmp_path)
    fx.build(cfg.paths.raw)
    path = cfg.paths.raw / "statsapi" / "team_hitting" / "level=mlb" / "season=2025.parquet"
    df = pl.read_parquet(path)
    df.with_columns(pl.col("so") + 3).write_parquet(path)
    assert not dbt_build(cfg, artifacts=tmp_path / "dbt")


def test_batting_team_comes_from_half_inning(q: Query) -> None:
    rows = q("select batter_id, bat_team, sum(pa) from player_season_team group by all order by 1")
    teams = {b: t for b, t, _ in rows}
    assert teams == {1001: "AWY", 1002: "HOM", 1003: "AWY", 1004: "HOM"}
    pa = q("select sum(pa) from player_season_team")[0][0]
    assert pa == q("select sum(pa) from player_season_level")[0][0]
