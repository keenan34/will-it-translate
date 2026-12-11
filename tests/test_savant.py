"""Savant ingester behavior against a mock transport: no network, no sleeping."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path

import duckdb
import httpx
import polars as pl
import pytest

from tests.conftest import config_for
from wit.config import Config
from wit.ingest.http import PoliteClient
from wit.ingest.savant import RowCapError, ingest_level_season, partition_path
from wit.ingest.windows import Window

HEADER = "pitch_type,game_date,game_pk,batter,description\n"


def csv_one_row_per_day(request: httpx.Request) -> httpx.Response:
    lo = date.fromisoformat(request.url.params["game_date_gt"])
    hi = date.fromisoformat(request.url.params["game_date_lt"])
    days = (hi - lo).days + 1
    rows = "".join(f"FF,{lo},{i},1,ball\n" for i in range(days))
    return httpx.Response(200, content=("﻿" + HEADER + rows).encode())


def run(
    cfg: Config, handler: Callable[[httpx.Request], httpx.Response], window: Window, **kw: bool
) -> tuple[int, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    client = PoliteClient(cfg.ingest, transport=httpx.MockTransport(record), sleep=lambda _: None)
    n = ingest_level_season(client, cfg, "aaa", 2025, [window], **kw)
    return n, seen


WEEK = Window(date(2025, 6, 1), date(2025, 6, 4))


def test_window_at_row_cap_is_split_and_written_once(tmp_path: Path) -> None:
    cfg = config_for(tmp_path, row_cap=3)
    _, seen = run(cfg, csv_one_row_per_day, WEEK)
    spans = [(r.url.params["game_date_gt"], r.url.params["game_date_lt"]) for r in seen]
    assert spans == [
        ("2025-06-01", "2025-06-04"),
        ("2025-06-01", "2025-06-02"),
        ("2025-06-03", "2025-06-04"),
    ]
    df = pl.read_parquet(partition_path(cfg.paths.raw, "aaa", 2025, WEEK))
    assert df.height == 4
    assert df.columns == HEADER.strip().split(",")  # BOM stripped


def test_single_day_at_row_cap_raises(tmp_path: Path) -> None:
    cfg = config_for(tmp_path, row_cap=1)
    with pytest.raises(RowCapError):
        run(cfg, csv_one_row_per_day, Window(date(2025, 6, 1), date(2025, 6, 2)))


def test_aaa_requests_use_minors_endpoint(tmp_path: Path) -> None:
    cfg = config_for(tmp_path)
    _, seen = run(cfg, csv_one_row_per_day, WEEK)
    params = seen[0].url.params
    assert "statcast-search-minors" in str(seen[0].url)
    assert params["hfLevel"] == "AAA|" and params["hfGT"] == "R|" and params["hfSea"] == "2025|"


def test_user_agent_is_the_generic_one(tmp_path: Path) -> None:
    cfg = config_for(tmp_path)
    _, seen = run(cfg, csv_one_row_per_day, WEEK)
    assert seen[0].headers["User-Agent"] == cfg.ingest.user_agent
    assert "@" not in cfg.ingest.user_agent


def test_html_error_page_is_retried(tmp_path: Path) -> None:
    cfg = config_for(tmp_path)
    first = [httpx.Response(200, content=b"<html>Service busy</html>")]

    def handler(request: httpx.Request) -> httpx.Response:
        return first.pop() if first else csv_one_row_per_day(request)

    _, seen = run(cfg, handler, WEEK)
    assert len(seen) == 2
    assert partition_path(cfg.paths.raw, "aaa", 2025, WEEK).exists()


def test_server_errors_are_retried_then_succeed(tmp_path: Path) -> None:
    cfg = config_for(tmp_path)
    statuses = iter([503, 429])

    def handler(request: httpx.Request) -> httpx.Response:
        code = next(statuses, None)
        return httpx.Response(code) if code else csv_one_row_per_day(request)

    _, seen = run(cfg, handler, WEEK)
    assert len(seen) == 3


def test_client_errors_are_not_retried(tmp_path: Path) -> None:
    cfg = config_for(tmp_path)
    with pytest.raises(httpx.HTTPStatusError):
        run(cfg, lambda r: httpx.Response(404), WEEK)


def test_empty_window_writes_zero_row_file_and_manifest(tmp_path: Path) -> None:
    cfg = config_for(tmp_path)
    run(cfg, lambda r: httpx.Response(200, content=b""), WEEK)
    df = pl.read_parquet(partition_path(cfg.paths.raw, "aaa", 2025, WEEK))
    assert df.height == 0 and df.columns == ["pitch_type"]
    rows = (
        duckdb.connect(str(cfg.paths.warehouse))
        .execute("select level, season, rows from meta.ingest_manifest")
        .fetchall()
    )
    assert rows == [("aaa", 2025, 0)]


def test_existing_partitions_are_skipped_unless_forced(tmp_path: Path) -> None:
    cfg = config_for(tmp_path)
    assert run(cfg, csv_one_row_per_day, WEEK)[0] == 1
    n, seen = run(cfg, csv_one_row_per_day, WEEK)
    assert (n, len(seen)) == (0, 0)
    n, seen = run(cfg, csv_one_row_per_day, WEEK, force=True)
    assert (n, len(seen)) == (1, 1)


def test_columns_are_kept_as_raw_strings(tmp_path: Path) -> None:
    cfg = config_for(tmp_path)
    run(cfg, csv_one_row_per_day, WEEK)
    df = pl.read_parquet(partition_path(cfg.paths.raw, "aaa", 2025, WEEK))
    assert set(df.dtypes) == {pl.Utf8}
