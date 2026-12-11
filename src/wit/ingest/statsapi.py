"""Reference data from the public MLB Stats API: season dates, games, teams, players, totals.

Savant's CSV has no venue or league columns, so games (game_pk -> venue, home team) and teams
(team -> league) come from here. Official team hitting totals are the reconciliation target.
"""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from wit.config import Config, Level
from wit.ingest import manifest
from wit.ingest.http import BadResponse, PoliteClient

log = logging.getLogger(__name__)

PEOPLE_BATCH = 100


def parse_json(r: httpx.Response) -> dict[str, Any]:
    try:
        body = r.json()
    except ValueError as e:
        raise BadResponse(f"not JSON: {r.text[:80]!r}") from e
    if not isinstance(body, dict):
        raise BadResponse("unexpected JSON shape")
    return body


def _get(client: PoliteClient, cfg: Config, path: str, params: dict[str, Any]) -> dict[str, Any]:
    return client.get(f"{cfg.sources.statsapi}{path}", params, check=parse_json)


# --- parsers (pure, unit-tested against fixture JSON) ---


def parse_season_dates(body: dict[str, Any]) -> tuple[date, date]:
    s = body["seasons"][0]
    return (
        date.fromisoformat(s["regularSeasonStartDate"]),
        date.fromisoformat(s["regularSeasonEndDate"]),
    )


def parse_games(body: dict[str, Any], level: Level) -> pl.DataFrame:
    """One row per game_pk. Suspended games appear on several dates; keep the last listing."""
    rows = [
        {
            "game_pk": g["gamePk"],
            "level": level,
            "season": int(g["season"]),
            "official_date": g["officialDate"],
            "game_type": g["gameType"],
            "status_code": g["status"]["codedGameState"],
            "venue_id": g["venue"]["id"],
            "venue_name": g["venue"]["name"],
            "home_team_id": g["teams"]["home"]["team"]["id"],
            "away_team_id": g["teams"]["away"]["team"]["id"],
        }
        for d in body.get("dates", [])
        for g in d["games"]
    ]
    if not rows:
        return pl.DataFrame()
    return pl.DataFrame(rows).unique("game_pk", keep="last", maintain_order=True)


def parse_teams(body: dict[str, Any], level: Level, season: int) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "team_id": t["id"],
                "level": level,
                "season": season,
                "name": t["name"],
                "abbreviation": t.get("abbreviation"),
                "league_id": t["league"]["id"],
                "league_name": t["league"].get("name"),
                "parent_org_id": t.get("parentOrgId"),
                "home_venue_id": t.get("venue", {}).get("id"),
            }
            for t in body["teams"]
        ]
    )


def parse_team_hitting(body: dict[str, Any], level: Level, season: int) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "team_id": sp["team"]["id"],
                "level": level,
                "season": season,
                "pa": sp["stat"]["plateAppearances"],
                "so": sp["stat"]["strikeOuts"],
                "bb": sp["stat"]["baseOnBalls"],
                "ibb": sp["stat"]["intentionalWalks"],
                "hbp": sp["stat"]["hitByPitch"],
                "games": sp["stat"]["gamesPlayed"],
            }
            for sp in body["stats"][0]["splits"]
        ]
    )


def parse_people(body: dict[str, Any]) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "player_id": p["id"],
                "full_name": p["fullName"],
                "birth_date": p.get("birthDate"),
                "bats": p.get("batSide", {}).get("code"),
            }
            for p in body.get("people", [])
        ],
        schema={
            "player_id": pl.Int64,
            "full_name": pl.Utf8,
            "birth_date": pl.Utf8,
            "bats": pl.Utf8,
        },
    )


# --- fetchers ---


def season_dates(client: PoliteClient, cfg: Config, level: Level, season: int) -> tuple[date, date]:
    body = _get(client, cfg, f"/seasons/{season}", {"sportId": cfg.sources.sport_ids[level]})
    return parse_season_dates(body)


def _write(
    cfg: Config, table: str, df: pl.DataFrame, path: Path, level: str | None, season: int | None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)
    entry = manifest.Entry(f"statsapi_{table}", level, season, None, None, path, df.height)
    manifest.record(cfg.paths.warehouse, entry)


def ingest_reference(
    client: PoliteClient, cfg: Config, level: Level, season: int, force: bool = False
) -> None:
    """Games, teams and official hitting totals for one level-season."""
    sport_id = cfg.sources.sport_ids[level]
    root = cfg.paths.raw / "statsapi"

    def path(table: str) -> Path:
        return root / table / f"level={level}" / f"season={season}.parquet"

    if force or not path("games").exists():
        start, end = season_dates(client, cfg, level, season)
        body = _get(
            client,
            cfg,
            "/schedule",
            {"sportId": sport_id, "startDate": start, "endDate": end, "gameType": "R"},
        )
        _write(cfg, "games", parse_games(body, level), path("games"), level, season)
    if force or not path("teams").exists():
        body = _get(client, cfg, "/teams", {"sportId": sport_id, "season": season})
        _write(cfg, "teams", parse_teams(body, level, season), path("teams"), level, season)
    if force or not path("team_hitting").exists():
        body = _get(
            client,
            cfg,
            "/teams/stats",
            {
                "sportIds": sport_id,
                "season": season,
                "group": "hitting",
                "stats": "season",
                "gameType": "R",
            },
        )
        _write(
            cfg,
            "team_hitting",
            parse_team_hitting(body, level, season),
            path("team_hitting"),
            level,
            season,
        )


def ingest_people(client: PoliteClient, cfg: Config, player_ids: set[int]) -> int:
    """Fetch bios for player IDs not already on disk. Each run appends one new file."""
    root = cfg.paths.raw / "statsapi" / "people"
    have: set[int] = set()
    if root.exists() and any(root.glob("*.parquet")):
        have = set(pl.read_parquet(root / "*.parquet")["player_id"].to_list())
    todo = sorted(player_ids - have)
    if not todo:
        return 0
    frames = []
    for i in range(0, len(todo), PEOPLE_BATCH):
        ids = ",".join(str(x) for x in todo[i : i + PEOPLE_BATCH])
        frames.append(parse_people(_get(client, cfg, "/people", {"personIds": ids})))
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    _write(cfg, "people", pl.concat(frames), root / f"run_{stamp}.parquet", None, None)
    return len(todo)
