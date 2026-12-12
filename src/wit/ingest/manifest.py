"""Audit log of every raw partition: what was pulled, when, how many rows, and a checksum."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import duckdb

DDL = """
create schema if not exists meta;
create table if not exists meta.ingest_manifest (
    source varchar not null,
    level varchar,
    season integer,
    window_start date,
    window_end date,
    path varchar not null,
    rows bigint not null,
    sha256 varchar not null,
    pulled_at timestamp not null
);
"""


@dataclass(frozen=True)
class Entry:
    source: str
    level: str | None
    season: int | None
    window_start: date | None
    window_end: date | None
    path: Path
    rows: int


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(warehouse: Path, entry: Entry) -> None:
    warehouse.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(warehouse)) as con:
        con.execute(DDL)
        con.execute(
            "insert into meta.ingest_manifest values (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                entry.source,
                entry.level,
                entry.season,
                entry.window_start,
                entry.window_end,
                str(entry.path),
                entry.rows,
                sha256(entry.path),
                datetime.now(UTC).replace(tzinfo=None),
            ],
        )
