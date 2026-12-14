"""The all-teams cohort, the Knights consistency check, and the team page's data."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from tests.conftest import config_for
from wit.features.build import METRICS
from wit.report.app_data import VALUES, build_app_data, team_info
from wit.report.projections import (
    ForecastExistsError,
    ForecastMismatchError,
    aaa_teams_cohort,
    check_matches_registered,
    team_rosters,
    write_prereg,
)

# Hitter 1 split time 60/50 (main team CLT); 2 had 30 PA, but is a registered Knight;
# 3 had 150 PA all in OMA; 4 tied 50/50 between NOR and DUR (DUR wins alphabetically);
# 5 had 10 PA for CLT on top of 120 for IOW.
TEAM_PA = pl.DataFrame(
    {
        "batter_id": [1, 1, 2, 3, 4, 4, 5, 5],
        "full_name": ["A", "A", "B", "C", "D", "D", "E", "E"],
        "team": ["CLT", "IOW", "CLT", "OMA", "NOR", "DUR", "IOW", "CLT"],
        "pa": [60, 50, 30, 150, 50, 50, 120, 10],
    }
)


def test_cohort_keeps_100_pa_hitters_and_registered_knights() -> None:
    c = aaa_teams_cohort(TEAM_PA, min_pa=100, always=[2])
    assert c["batter_id"].to_list() == [1, 2, 3, 4, 5]
    assert dict(zip(c["batter_id"], c["primary_team"], strict=True)) == {
        1: "CLT", 2: "CLT", 3: "OMA", 4: "DUR", 5: "IOW",
    }  # fmt: skip
    assert aaa_teams_cohort(TEAM_PA, min_pa=100, always=[])["batter_id"].to_list() == [1, 3, 4, 5]


def test_rosters_list_the_main_team_and_any_team_with_20_pa() -> None:
    c = aaa_teams_cohort(TEAM_PA, min_pa=100, always=[2])
    r = team_rosters(TEAM_PA, c)
    clt = r.filter(pl.col("team") == "CLT")["batter_id"].to_list()
    assert clt == [1, 2]  # 5's 10 PA for Charlotte are too few, and it isn't his main team
    assert sorted(r.filter(pl.col("batter_id") == 4)["team"].to_list()) == ["DUR", "NOR"]


def _proj(rate: float) -> pl.DataFrame:
    return pl.DataFrame({"batter_id": [1], "metric": ["k_pct"], "proj_median": [rate]})


def test_knights_check_fails_loudly_on_any_difference(tmp_path: Path) -> None:
    reg = tmp_path / "knights_2027.csv"
    _proj(0.2412).write_csv(reg)
    check_matches_registered(_proj(0.24121), reg)  # equal at 4 decimals
    with pytest.raises(ForecastMismatchError):
        check_matches_registered(_proj(0.2413), reg)


def test_all_teams_forecast_is_never_overwritten(tmp_path: Path) -> None:
    cfg = config_for(tmp_path)
    out = tmp_path / "prereg_all"
    out.mkdir()
    (out / "aaa_2027.csv").write_text("registered\n")
    with pytest.raises(ForecastExistsError):
        write_prereg(cfg, pl.DataFrame({"batter_id": [1]}), out, "abc", stem="aaa")
    assert (out / "aaa_2027.csv").read_text() == "registered\n"


def _teams(raw: Path) -> None:
    root = raw / "statsapi" / "teams"
    (root / "level=aaa").mkdir(parents=True)
    (root / "level=mlb").mkdir(parents=True)
    pl.DataFrame(
        {
            "team_id": [494, 541],
            "abbreviation": ["CLT", "OMA"],
            "name": ["Charlotte Knights", "Omaha Storm Chasers"],
            "league_name": ["International League", "International League"],
            "parent_org_id": [145, 118],
        }
    ).write_parquet(root / "level=aaa" / "season=2026.parquet")
    pl.DataFrame(
        {
            "team_id": [145, 118],
            "abbreviation": ["CWS", "KC"],
            "name": ["Chicago White Sox", "Kansas City Royals"],
        }
    ).write_parquet(root / "level=mlb" / "season=2026.parquet")


def test_mlb_lines_report_rates_and_main_team() -> None:
    from wit.features.build import COUNT_COLUMNS
    from wit.report.app_data import mlb_lines

    base = dict.fromkeys(COUNT_COLUMNS, 0)
    rows = pl.DataFrame(
        [
            base | {"batter_id": 1, "season": 2026, "level": "mlb", "age_mid": 25.0,
                    "pa": 100, "k": 25, "bip": 0},
            base | {"batter_id": 1, "season": 2026, "level": "aaa", "age_mid": 25.0, "pa": 50},
            base | {"batter_id": 2, "season": 2025, "level": "mlb", "age_mid": 30.0, "pa": 80},
        ]
    )  # fmt: skip
    team_pa = pl.DataFrame({"batter_id": [1, 1], "team": ["CWS", "KC"], "pa": [70, 30]})
    out = mlb_lines(rows, team_pa, 2026)
    assert set(out) == {1}  # hitter 2 had no 2026 MLB time
    assert out[1]["pa"] == 100 and out[1]["team"] == "CWS"
    assert out[1]["m"]["k_pct"] == [100, 0.25]
    assert out[1]["m"]["hard_hit"] == [0, None]  # no balls in play: no rate, not 0%


def test_app_data_has_every_team_hitter_and_metric(tmp_path: Path) -> None:
    _teams(tmp_path)
    teams = team_info(tmp_path, 2026)
    assert teams.to_dicts()[0] == {
        "abbr": "CLT", "name": "Charlotte Knights", "league": "IL", "org": "CWS",
        "org_name": "Chicago White Sox",
    }  # fmt: skip

    # Hitter 3 has no trials for any metric, so his AAA rate is NaN.
    hitters = [(1, "CLT", 150, 0.2), (3, "OMA", 0, float("nan"))]
    proj = pl.DataFrame(
        [
            {"batter_id": bid, "full_name": f"H{bid}", "aaa_pa": 150, "primary_team": team,
             "age": 24.5, "metric": m.name, "aaa_trials": n, "aaa_rate": rate,
             "proj_median": 0.21, "proj_p10": 0.18, "proj_p90": 0.25, "league_aaa": 0.2,
             "league_mlb": 0.22}
            for bid, team, n, rate in hitters
            for m in METRICS
        ]
    )  # fmt: skip
    rosters = pl.DataFrame(
        {"batter_id": [1, 3, 1], "team": ["CLT", "OMA", "OMA"], "pa": [150, 150, 25]}
    )
    data = build_app_data(proj, rosters, teams, {"tag": "prereg-2027-all"})

    json.dumps(data, allow_nan=False)  # NaN must become null, or browsers reject the file
    assert data["values"] == list(VALUES)
    assert [m["key"] for m in data["metrics"]] == [m.name for m in METRICS]
    assert {h["id"] for h in data["hitters"]} == {1, 3}
    h1 = next(h for h in data["hitters"] if h["id"] == 1)
    assert h1["teams"] == [["CLT", 150], ["OMA", 25]]
    assert h1["m"]["k_pct"] == [150, 0.2, 0.21, 0.18, 0.25]
    h3 = next(h for h in data["hitters"] if h["id"] == 3)
    assert h3["m"]["k_pct"][1] is None
