"""A tiny hand-built raw data lake that exercises every flag edge case in the warehouse.

Each PA template lists its pitches and, separately, the counts a correct warehouse must produce
for it. The expected counts are written by hand, not computed by the code under test, so they
are the oracle for the SQL flag logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

COUNT_KEYS = (
    "pitches", "pa", "k", "bb", "o_pitches", "o_swings", "z_swings", "z_contacts",
    "bip", "bbe", "hard_hit", "barrels",
)  # fmt: skip


@dataclass(frozen=True)
class Pitch:
    description: str
    zone: int | None
    events: str | None = None
    type: str = "S"
    launch_speed: float | None = None
    launch_angle: float | None = None
    launch_speed_angle: int | None = None


def _bip(zone: int, ev: float | None, la: float, lsa: int, events: str) -> Pitch:
    return Pitch("hit_into_play", zone, events, "X", ev, la, lsa)


# name -> (pitches, expected counts)
TEMPLATES: dict[str, tuple[list[Pitch], dict[str, int]]] = {
    # Chase whiff out of zone, then whiff in zone for strike three.
    "K": (
        [Pitch("called_strike", 5), Pitch("swinging_strike", 14),
         Pitch("swinging_strike", 5, "strikeout")],
        {"pitches": 3, "pa": 1, "k": 1, "o_pitches": 1, "o_swings": 1, "z_swings": 1},
    ),
    # Walk completed by a pitch-clock automatic ball (null zone: neither in nor out).
    "BB": (
        [Pitch("ball", 11, type="B"), Pitch("ball", 12, type="B"), Pitch("ball", 13, type="B"),
         Pitch("automatic_ball", None, "walk", "B")],
        {"pitches": 4, "pa": 1, "bb": 1, "o_pitches": 3},
    ),
    # Intentional walk: not a PA, not a walk.
    "IBB": (
        [Pitch("ball", None, "intent_walk", "B")],
        {"pitches": 1},
    ),
    # Foul tip counts as a whiff (Savant convention), then a barreled home run.
    "BARREL": (
        [Pitch("foul_tip", 4), _bip(5, 105.0, 27.0, 6, "home_run")],
        {"pitches": 2, "pa": 1, "z_swings": 2, "z_contacts": 1, "bip": 1, "bbe": 1,
         "hard_hit": 1, "barrels": 1},
    ),
    # Out-of-zone foul (chase with contact), then a soft groundout.
    "WEAK": (
        [Pitch("foul", 12), _bip(6, 80.0, 10.0, 2, "field_out")],
        {"pitches": 2, "pa": 1, "o_pitches": 1, "o_swings": 1, "z_swings": 1, "z_contacts": 1,
         "bip": 1, "bbe": 1},
    ),
    # Hard-hit ground ball that is not a barrel.
    "HARD": (
        [_bip(8, 98.0, -5.0, 3, "single")],
        {"pitches": 1, "pa": 1, "z_swings": 1, "z_contacts": 1, "bip": 1, "bbe": 1,
         "hard_hit": 1},
    ),
    # PA cut short by the inning ending on the bases: not a PA.
    "TRUNC": (
        [Pitch("ball", 11, "truncated_pa", "B")],
        {"pitches": 1, "o_pitches": 1},
    ),
    # Automatic strike (never a swing), then a blocked chase for strike three.
    "AUTOK": (
        [Pitch("automatic_strike", None), Pitch("called_strike", 5),
         Pitch("swinging_strike_blocked", 13, "strikeout")],
        {"pitches": 3, "pa": 1, "k": 1, "o_pitches": 1, "o_swings": 1},
    ),
    # Ball in play with no exit velocity (tracking miss): in play, so it counts in the
    # hard-hit/barrel denominator as weak contact, but it is not a tracked BBE.
    "NOEV": (
        [_bip(5, None, 0.0, 0, "single")],
        {"pitches": 1, "pa": 1, "z_swings": 1, "z_contacts": 1, "bip": 1},
    ),
}  # fmt: skip


@dataclass(frozen=True)
class Game:
    game_pk: int
    level: str
    season: int
    date: str
    venue_id: int
    home_team_id: int
    status: str = "F"


# Teams: 101 IL, 201 PCL, 301 MLB. Venues: 10 (IL park), 20 (PCL park), 30 (MLB park).
TEAMS = [
    (101, "aaa", 117, "International League"),
    (201, "aaa", 112, "Pacific Coast League"),
    (301, "mlb", 103, "American League"),
]
GAMES = [
    Game(1, "aaa", 2024, "2024-05-01", 10, 101),
    Game(2, "aaa", 2024, "2024-05-02", 20, 201),
    Game(6, "aaa", 2024, "2024-05-03", 10, 101, status="D"),  # postponed: not in Savant
    Game(3, "mlb", 2024, "2024-05-01", 30, 301),
    Game(4, "mlb", 2025, "2025-05-01", 30, 301),
    Game(5, "aaa", 2025, "2025-05-01", 10, 101),
]

# (batter, game_pk) -> PA templates. 1001 is the bridge player (AAA 2024 -> MLB 2025).
APPEARANCES: dict[tuple[int, int], list[str]] = {
    (1001, 1): ["K", "BB", "BARREL", "WEAK", "TRUNC", "IBB"],
    (1001, 4): ["K", "AUTOK", "BARREL", "HARD"],
    (1002, 2): ["BB", "WEAK", "HARD", "K", "NOEV"],
    (1003, 3): ["BARREL", "K"],
    (1003, 4): ["WEAK", "BB"],
    (1004, 5): ["K", "K", "BB"],
}

PEOPLE = [
    (1001, "Bridge Player", "2000-07-01", "R"),
    (1002, "Coast Hitter", "1998-01-15", "L"),
    (1003, "Big Leaguer", "1995-12-31", "S"),
    (1004, "Triple-A Only", "2001-07-02", "R"),
]


def expected_counts(batter: int, season: int, env: str) -> dict[str, int]:
    """Hand-written oracle: sum the template counts for one (batter, season, env)."""
    env_of_game = {1: "IL", 2: "PCL", 3: "MLB", 4: "MLB", 5: "IL"}
    season_of_game = {g.game_pk: g.season for g in GAMES}
    total = dict.fromkeys(COUNT_KEYS, 0)
    for (b, pk), templates in APPEARANCES.items():
        if b == batter and season_of_game[pk] == season and env_of_game[pk] == env:
            for name in templates:
                for key, n in TEMPLATES[name][1].items():
                    total[key] += n
    return total


def build(root: Path) -> None:
    """Write the raw lake under `root` in the same layout the ingester produces."""
    games = {g.game_pk: g for g in GAMES}
    rows: list[dict[str, str | None]] = []
    for (batter, pk), templates in APPEARANCES.items():
        g = games[pk]
        ab = 1 + sum(1 for r in rows if r["game_pk"] == str(pk) and r["pitch_number"] == "1")
        for name in templates:
            for i, p in enumerate(TEMPLATES[name][0], start=1):
                rows.append(
                    {
                        "pitch_type": "FF",
                        "game_pk": str(pk),
                        "game_date": g.date,
                        "game_year": str(g.season),
                        "at_bat_number": str(ab),
                        "pitch_number": str(i),
                        "batter": str(batter),
                        "pitcher": "9000",
                        "stand": "R",
                        "p_throws": "R",
                        "home_team": "HOM",
                        "away_team": "AWY",
                        # Odd batters are visitors (bat in the top), even batters are home.
                        "inning_topbot": "Top" if batter % 2 else "Bot",
                        "zone": None if p.zone is None else str(p.zone),
                        "description": p.description,
                        "events": p.events,
                        "type": p.type,
                        "bb_type": "fly_ball" if p.type == "X" else None,
                        "launch_speed": None if p.launch_speed is None else str(p.launch_speed),
                        "launch_angle": None if p.launch_angle is None else str(p.launch_angle),
                        "launch_speed_angle": (
                            None if p.type != "X" else str(p.launch_speed_angle)
                        ),
                    }
                )
            ab += 1

    pitches = pl.DataFrame(rows, schema={k: pl.Utf8 for k in rows[0]})
    for (level, season), part in pitches.join(
        pl.DataFrame(
            {"game_pk": [str(g.game_pk) for g in GAMES], "level": [g.level for g in GAMES]}
        ),
        on="game_pk",
    ).group_by(["level", "game_year"]):
        out = root / str(level) / f"season={season}" / "fixture.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        part.drop("level").write_parquet(out)

    # An off-day window: the ingester writes a one-column, zero-row file.
    empty = root / "mlb" / "season=2025" / "2025-07-14_2025-07-16.parquet"
    pl.DataFrame(schema={"pitch_type": pl.Utf8}).write_parquet(empty)

    _write_statsapi(root, pitches)


def _write_statsapi(root: Path, pitches: pl.DataFrame) -> None:
    api = root / "statsapi"
    seasons = sorted({g.season for g in GAMES})
    for level in ("aaa", "mlb"):
        for season in seasons:
            games = [g for g in GAMES if g.level == level and g.season == season]
            _put(
                api / "games" / f"level={level}" / f"season={season}.parquet",
                pl.DataFrame(
                    {
                        "game_pk": [g.game_pk for g in games],
                        "level": [level] * len(games),
                        "season": [season] * len(games),
                        "official_date": [g.date for g in games],
                        "game_type": ["R"] * len(games),
                        "status_code": [g.status for g in games],
                        "venue_id": [g.venue_id for g in games],
                        "venue_name": [f"Park {g.venue_id}" for g in games],
                        "home_team_id": [g.home_team_id for g in games],
                        "away_team_id": [999] * len(games),
                    }
                ),
            )
            teams = [t for t in TEAMS if t[1] == level]
            _put(
                api / "teams" / f"level={level}" / f"season={season}.parquet",
                pl.DataFrame(
                    {
                        "team_id": [t[0] for t in teams],
                        "level": [level] * len(teams),
                        "season": [season] * len(teams),
                        "name": [f"Team {t[0]}" for t in teams],
                        "abbreviation": ["TM"] * len(teams),
                        "league_id": [t[2] for t in teams],
                        "league_name": [t[3] for t in teams],
                        "parent_org_id": [None] * len(teams),
                        "home_venue_id": [None] * len(teams),
                    }
                ),
            )
            # Official totals consistent with the fixture, from the hand-written oracle.
            pa = k = bb = ibb = 0
            for (_batter, pk), templates in APPEARANCES.items():
                g = next(x for x in GAMES if x.game_pk == pk)
                if g.level == level and g.season == season:
                    for name in templates:
                        c = TEMPLATES[name][1]
                        pa += c.get("pa", 0)
                        k += c.get("k", 0)
                        bb += c.get("bb", 0)
                        ibb += name == "IBB"
            _put(
                api / "team_hitting" / f"level={level}" / f"season={season}.parquet",
                pl.DataFrame(
                    {
                        "team_id": [teams[0][0]],
                        "level": [level],
                        "season": [season],
                        "pa": [pa + ibb],
                        "so": [k],
                        "bb": [bb + ibb],
                        "ibb": [ibb],
                        "hbp": [0],
                        "games": [len(games)],
                    }
                ),
            )
    _put(
        api / "people" / "run_fixture.parquet",
        pl.DataFrame(
            PEOPLE,
            schema={"player_id": pl.Int64, "full_name": pl.Utf8, "birth_date": pl.Utf8,
                    "bats": pl.Utf8},
            orient="row",
        ),
    )  # fmt: skip


def _put(path: Path, df: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)
