"""Orchestrates a full ingest: reference data, pitch-level windows, then player bios."""

from __future__ import annotations

import logging
from datetime import date

import duckdb

from wit.config import Config, Level
from wit.ingest import savant, statsapi
from wit.ingest.http import PoliteClient

log = logging.getLogger(__name__)


def raw_batter_ids(cfg: Config) -> set[int]:
    """Every batter ID present in the raw Savant partitions."""
    files = [str(p) for p in cfg.paths.raw.glob("*/season=*/*.parquet")]
    if not files:
        return set()
    with duckdb.connect() as con:
        rows = con.execute(
            "select distinct try_cast(batter as bigint) "
            "from read_parquet(?, union_by_name = true) where batter is not null",
            [files],
        ).fetchall()
    return {r[0] for r in rows if r[0] is not None}


def run_ingest(
    cfg: Config,
    levels: list[Level],
    seasons: list[int],
    start: date | None = None,
    end: date | None = None,
    force: bool = False,
) -> None:
    """Pull everything for the given levels and seasons. Safe to rerun: existing files are skipped.

    `start`/`end` clip the Savant windows (for smoke tests); reference data is always full-season.
    """
    client = PoliteClient(cfg.ingest)
    try:
        for season in seasons:
            for level in levels:
                statsapi.ingest_reference(client, cfg, level, season, force=force)
                s, e = statsapi.season_dates(client, cfg, level, season)
                windows = savant.windows_for(s, e, cfg)
                if start or end:
                    lo, hi = start or s, end or e
                    windows = [w for w in windows if w.end >= lo and w.start <= hi]
                log.info("%s %d: %d windows (%s to %s)", level, season, len(windows), s, e)
                n = savant.ingest_level_season(client, cfg, level, season, windows, force=force)
                log.info("%s %d: wrote %d partitions", level, season, n)
        added = statsapi.ingest_people(client, cfg, raw_batter_ids(cfg))
        log.info("people: fetched %d new bios", added)
    finally:
        client.close()
