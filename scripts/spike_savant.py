"""Day 1 data spike: is Triple-A pitch-level Statcast usable for this project?

Pulls one short window of AAA (Savant minors CSV export) and MLB (pybaseball) data and reports:
  - row counts, and whether the single AAA request hit Savant's row cap
  - whether every AAA game_pk is a Triple-A game per the MLB Stats API (sportId=11)
  - column overlap between levels
  - null rates for the columns the model needs
  - whether MLBAM batter IDs are shared across levels, for a few known 2025 call-ups

Not part of the pipeline. Raw responses are cached in data/spike/ so reruns make no requests.
Run: uv run python scripts/spike_savant.py
"""

from __future__ import annotations

import io
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path

import httpx
import polars as pl
from pybaseball import statcast, statcast_batter

from wit.config import load_config

SAVANT_MINORS_CSV = "https://baseballsavant.mlb.com/statcast-search-minors/csv"
STATSAPI = "https://statsapi.mlb.com/api/v1"
AAA_SPORT_ID = 11
MLB_SPORT_ID = 1
OUT = Path("data/spike")

# Columns the dbt staging model will need from both levels.
REQUIRED = [
    "game_pk", "game_date", "at_bat_number", "pitch_number", "batter", "pitcher",
    "home_team", "zone", "description", "events", "type", "bb_type",
    "launch_speed", "launch_angle", "launch_speed_angle",
]  # fmt: skip

cfg = load_config()
client = httpx.Client(headers={"User-Agent": cfg.ingest.user_agent}, timeout=cfg.ingest.timeout_s)


def cached(name: str, fetch: Callable[[], pl.DataFrame]) -> pl.DataFrame:
    path = OUT / f"{name}.parquet"
    if path.exists():
        return pl.read_parquet(path)
    df = fetch()
    df.write_parquet(path)
    return df


def savant_minors(params: dict[str, str]) -> pl.DataFrame:
    base = {
        "all": "true", "hfGT": "R|", "hfLevel": "AAA|", "player_type": "batter",
        "min_pitches": "0", "min_results": "0", "min_pas": "0", "group_by": "name",
        "sort_col": "pitches", "sort_order": "desc", "type": "details", "minors": "true",
    }  # fmt: skip
    time.sleep(cfg.ingest.request_delay_s)
    r = client.get(SAVANT_MINORS_CSV, params=base | params)
    r.raise_for_status()
    text = r.content.decode("utf-8-sig")  # Savant prepends a BOM
    return pl.read_csv(io.StringIO(text), infer_schema_length=None)


def mlb_from_pandas(pdf: object) -> pl.DataFrame:
    return pl.from_pandas(pdf)  # type: ignore[arg-type]


def schedule_game_pks(sport_id: int, start: date, end: date) -> set[int]:
    r = client.get(
        f"{STATSAPI}/schedule",
        params={"sportId": sport_id, "startDate": str(start), "endDate": str(end)},
    )
    r.raise_for_status()
    return {g["gamePk"] for d in r.json()["dates"] for g in d["games"]}


def lookup_mlbam_id(name: str) -> int | None:
    r = client.get(f"{STATSAPI}/people/search", params={"names": name, "sportIds": "1,11"})
    r.raise_for_status()
    people = r.json().get("people", [])
    return people[0]["id"] if people else None


def null_rates(df: pl.DataFrame, cols: list[str]) -> dict[str, float]:
    return {c: round(df[c].null_count() / df.height, 3) for c in cols if c in df.columns}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    s, e = cfg.spike.start, cfg.spike.end
    season = str(s.year)
    lines: list[str] = [f"# Spike report: {s} to {e}", ""]

    # 1. One AAA request for the whole window doubles as a row-cap probe.
    aaa = cached(
        "aaa_window",
        lambda: savant_minors(
            {"hfSea": f"{season}|", "game_date_gt": str(s), "game_date_lt": str(e)}
        ),
    )
    mlb = cached(
        "mlb_window",
        lambda: mlb_from_pandas(statcast(str(s), str(e), verbose=False, parallel=False)),
    )
    hit_cap = aaa.height >= cfg.ingest.row_cap
    lines += [
        "## Row counts",
        f"- AAA: {aaa.height:,} pitches, {aaa['game_pk'].n_unique()} games, "
        f"{aaa['batter'].n_unique()} batters",
        f"- MLB: {mlb.height:,} pitches, {mlb['game_pk'].n_unique()} games",
        f"- AAA single request at/over row_cap ({cfg.ingest.row_cap:,})? **{hit_cap}**",
        "",
    ]

    # 2. Is it really Triple-A? Every game_pk should be on the sportId=11 schedule.
    aaa_sched = schedule_game_pks(AAA_SPORT_ID, s, e)
    aaa_pks = set(aaa["game_pk"].unique().to_list())
    mlb_sched = schedule_game_pks(MLB_SPORT_ID, s, e)
    lines += [
        "## Level check (MLB Stats API schedule)",
        f"- AAA game_pks found on the sportId=11 schedule: "
        f"{len(aaa_pks & aaa_sched)}/{len(aaa_pks)}",
        f"- AAA scheduled games missing from Savant: {len(aaa_sched - aaa_pks)}",
        f"- AAA game_pks that are MLB games: {len(aaa_pks & mlb_sched)}",
        f"- AAA home_team values: {sorted(aaa['home_team'].unique().to_list())}",
        "",
    ]

    # 3. Columns.
    only_aaa = sorted(set(aaa.columns) - set(mlb.columns))
    only_mlb = sorted(set(mlb.columns) - set(aaa.columns))
    missing = {lvl: [c for c in REQUIRED if c not in df.columns]
               for lvl, df in (("aaa", aaa), ("mlb", mlb))}  # fmt: skip
    lines += [
        "## Columns",
        f"- AAA {len(aaa.columns)}, MLB {len(mlb.columns)}, shared "
        f"{len(set(aaa.columns) & set(mlb.columns))}",
        f"- Only in AAA: {only_aaa}",
        f"- Only in MLB: {only_mlb}",
        f"- Required columns missing: {missing}",
        "",
    ]

    # 4. Null rates. launch_* only exist on batted balls, so measure them there.
    rate_cols = ["zone", "description", "batter", "game_pk"]
    bip_cols = ["launch_speed", "launch_angle", "launch_speed_angle"]
    lines += ["## Null rates (all pitches / batted balls only)", "| col | AAA | MLB |",
              "| --- | --- | --- |"]  # fmt: skip
    aaa_r, mlb_r = null_rates(aaa, rate_cols), null_rates(mlb, rate_cols)
    for c in rate_cols:
        lines.append(f"| {c} | {aaa_r.get(c)} | {mlb_r.get(c)} |")
    aaa_bip = aaa.filter(pl.col("type") == "X")
    mlb_bip = mlb.filter(pl.col("type") == "X")
    aaa_b, mlb_b = null_rates(aaa_bip, bip_cols), null_rates(mlb_bip, bip_cols)
    for c in bip_cols:
        lines.append(f"| {c} (BBE) | {aaa_b.get(c)} | {mlb_b.get(c)} |")
    lines += [
        "",
        f"- AAA batted balls: {aaa_bip.height:,}; MLB batted balls: {mlb_bip.height:,}",
        f"- AAA description values: {sorted(aaa['description'].unique().drop_nulls().to_list())}",
        "",
    ]

    # 5. Shared IDs: each player's full season at both levels, queried by MLBAM ID.
    lines += ["## MLBAM ID check (2025 call-ups)", "| player | id | AAA pitches | MLB pitches |",
              "| --- | --- | --- | --- |"]  # fmt: skip
    for name in cfg.spike.check_players:
        pid = lookup_mlbam_id(name)
        if pid is None:
            lines.append(f"| {name} | not found | | |")
            continue
        slug = name.lower().replace(" ", "_")
        p_aaa = cached(
            f"id_{slug}_aaa",
            lambda pid=pid: savant_minors({"hfSea": f"{season}|", "batters_lookup[]": str(pid)}),
        )
        time.sleep(cfg.ingest.request_delay_s)
        p_mlb = cached(
            f"id_{slug}_mlb",
            lambda pid=pid: mlb_from_pandas(
                statcast_batter(f"{season}-03-01", f"{season}-11-30", pid)
            ),
        )
        ok_aaa = p_aaa.height > 0 and set(p_aaa["batter"].unique().to_list()) == {pid}
        ok_mlb = p_mlb.height > 0 and set(p_mlb["batter"].unique().to_list()) == {pid}
        lines.append(f"| {name} | {pid} | {p_aaa.height:,} {'ok' if ok_aaa else 'MISMATCH'} "
                     f"| {p_mlb.height:,} {'ok' if ok_mlb else 'MISMATCH'} |")  # fmt: skip

    report = "\n".join(lines) + "\n"
    (OUT / "report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
