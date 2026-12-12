"""Pitch-level Statcast pulls from Baseball Savant's CSV export, for MLB and Triple-A.

Both levels go through one code path. Responses are stored untouched: every column is kept as a
string, and all typing and cleaning happens in the dbt staging models.
"""

from __future__ import annotations

import io
import logging
from datetime import date
from pathlib import Path

import httpx
import polars as pl

from wit.config import Config, Level
from wit.ingest import manifest
from wit.ingest.http import BadResponse, PoliteClient
from wit.ingest.windows import Window, season_windows, split

log = logging.getLogger(__name__)

# Shared search parameters: regular season, every pitch seen by a batter, no grouping.
BASE_PARAMS: dict[str, str] = {
    "all": "true",
    "hfGT": "R|",
    "player_type": "batter",
    "min_pitches": "0",
    "min_results": "0",
    "min_pas": "0",
    "group_by": "name",
    "sort_col": "pitches",
    "sort_order": "desc",
    "type": "details",
}
LEVEL_PARAMS: dict[Level, dict[str, str]] = {
    "mlb": {},
    "aaa": {"hfLevel": "AAA|", "minors": "true"},
}


class RowCapError(Exception):
    """A single day still returned the row cap, so rows may be missing."""


def parse_csv(r: httpx.Response) -> pl.DataFrame:
    """Parse a Savant CSV body with every column as a string. An empty body means no games.

    Empty windows keep one column so the file still unions cleanly with the others.
    """
    text = r.content.decode("utf-8-sig").strip()  # Savant prepends a BOM
    if not text:
        return pl.DataFrame(schema={"pitch_type": pl.Utf8})
    header = text.split("\n", 1)[0]
    if "pitch_type" not in header:
        raise BadResponse(f"not a Statcast CSV (starts with {header[:80]!r})")
    return pl.read_csv(io.StringIO(text), infer_schema=False)


def window_params(level: Level, season: int, window: Window) -> dict[str, str]:
    return {
        **BASE_PARAMS,
        **LEVEL_PARAMS[level],
        "hfSea": f"{season}|",
        "game_date_gt": window.start.isoformat(),
        "game_date_lt": window.end.isoformat(),
    }


def fetch_window(
    client: PoliteClient, cfg: Config, level: Level, season: int, window: Window
) -> pl.DataFrame:
    """Fetch one window, halving it recursively while a response comes back at the row cap."""
    df = client.get(
        cfg.sources.savant_csv[level], window_params(level, season, window), check=parse_csv
    )
    if df.height < cfg.ingest.row_cap:
        return df
    if window.days == 1:
        raise RowCapError(f"{level} {window.start}: {df.height} rows from a single day")
    log.warning("%s %s hit the row cap (%d rows); splitting", level, window.name, df.height)
    halves = [fetch_window(client, cfg, level, season, half) for half in split(window)]
    return pl.concat(halves, how="diagonal")


def partition_path(raw: Path, level: Level, season: int, window: Window) -> Path:
    return raw / level / f"season={season}" / f"{window.name}.parquet"


def ingest_level_season(
    client: PoliteClient,
    cfg: Config,
    level: Level,
    season: int,
    windows: list[Window],
    force: bool = False,
) -> int:
    """Pull every window not already on disk. Returns the number of partitions written.

    One file per requested window, even if it had to be split to fit under the row cap, so a
    rerun's skip-if-exists check always finds it. Empty windows (off-days) still get a
    zero-row file, so they are never refetched either.
    """
    written = 0
    for window in windows:
        path = partition_path(cfg.paths.raw, level, season, window)
        if path.exists() and not force:
            continue
        df = fetch_window(client, cfg, level, season, window)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(path)
        manifest.record(
            cfg.paths.warehouse,
            manifest.Entry(
                f"savant_{level}", level, season, window.start, window.end, path, df.height
            ),
        )
        written += 1
        log.info("%s %s: %d rows", level, window.name, df.height)
    return written


def windows_for(start: date, end: date, cfg: Config) -> list[Window]:
    return season_windows(start, end, cfg.ingest.window_days)
