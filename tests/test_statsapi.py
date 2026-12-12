"""Parsers for MLB Stats API responses, against payloads shaped like the real ones."""

from datetime import date

from wit.ingest.statsapi import (
    parse_games,
    parse_people,
    parse_season_dates,
    parse_team_hitting,
    parse_teams,
)


def _game(pk: int, day: str, status: str, venue: int = 2745) -> dict[str, object]:
    return {
        "gamePk": pk,
        "gameType": "R",
        "season": "2025",
        "officialDate": day,
        "status": {"codedGameState": status},
        "venue": {"id": venue, "name": "Cheney Stadium"},
        "teams": {"home": {"team": {"id": 529}}, "away": {"team": {"id": 400}}},
    }


def test_season_dates() -> None:
    body = {
        "seasons": [{"regularSeasonStartDate": "2025-03-28", "regularSeasonEndDate": "2025-09-21"}]
    }
    assert parse_season_dates(body) == (date(2025, 3, 28), date(2025, 9, 21))


def test_suspended_game_listed_twice_keeps_last_listing() -> None:
    body = {
        "dates": [
            {"games": [_game(1, "2025-06-03", "T"), _game(2, "2025-06-03", "F")]},
            {"games": [_game(1, "2025-06-04", "F")]},
        ]
    }
    df = parse_games(body, "aaa")
    assert df.height == 2
    resumed = df.filter(df["game_pk"] == 1).row(0, named=True)
    assert resumed["status_code"] == "F" and resumed["official_date"] == "2025-06-04"
    assert resumed["venue_id"] == 2745 and resumed["home_team_id"] == 529


def test_empty_schedule() -> None:
    assert parse_games({"dates": []}, "mlb").height == 0


def test_teams_carry_league() -> None:
    body = {
        "teams": [
            {
                "id": 512,
                "name": "Toledo Mud Hens",
                "abbreviation": "TOL",
                "league": {"id": 117, "name": "International League"},
                "venue": {"id": 2767},
                "parentOrgId": 116,
            }
        ]
    }
    row = parse_teams(body, "aaa", 2025).row(0, named=True)
    assert row["league_id"] == 117 and row["home_venue_id"] == 2767


def test_team_hitting() -> None:
    stat = {
        "plateAppearances": 6143,
        "strikeOuts": 1275,
        "baseOnBalls": 702,
        "intentionalWalks": 10,
        "hitByPitch": 95,
        "gamesPlayed": 150,
    }
    body = {"stats": [{"splits": [{"team": {"id": 400}, "stat": stat}]}]}
    row = parse_team_hitting(body, "aaa", 2025).row(0, named=True)
    assert (row["pa"], row["so"], row["bb"], row["ibb"]) == (6143, 1275, 702, 10)


def test_people_tolerates_missing_fields() -> None:
    body = {
        "people": [
            {"id": 691019, "fullName": "Kyle Teel", "birthDate": "2002-02-15",
             "batSide": {"code": "L"}},
            {"id": 1, "fullName": "No Bio"},
        ]
    }  # fmt: skip
    df = parse_people(body)
    assert df.row(0) == (691019, "Kyle Teel", "2002-02-15", "L")
    assert df.row(1) == (1, "No Bio", None, None)
