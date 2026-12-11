"""Summarizes the built warehouse: volumes, coverage, reconciliation and cohort sizes."""

from __future__ import annotations

from pathlib import Path

import duckdb
import polars as pl

from wit.config import Config


def to_markdown(df: pl.DataFrame) -> str:
    header = "| " + " | ".join(df.columns) + " |"
    rule = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.iter_rows()]
    return "\n".join([header, rule, *body])


def queries(cfg: Config) -> dict[str, str]:
    min_pa = int(cfg.thresholds.min_aaa_pa)
    return {
        "Volume per level and season": """
        select level, season, count(*) as pitches, count(distinct game_pk) as games,
               count(distinct batter_id) as batters
        from stg_pitches group by all order by level, season
    """,
        "Savant game coverage": "select * from qa_coverage order by level, season",
        "Reconciliation with official MLB Stats API totals (pts)": """
        select level, season, k_pct_ours, k_pct_official, k_diff_pts,
               ubb_pct_ours, ubb_pct_official, ubb_diff_pts
        from qa_reconciliation order by level, season
    """,
        "Missing exit velocity by level-season": """
        select level, season, sum(batted_balls) as batted_balls,
               round(sum(null_ev) / sum(batted_balls), 4) as null_ev_share,
               round(sum(null_ev_grounders) / greatest(sum(null_ev), 1), 3)
                   as null_ev_ground_ball_share,
               count(*) filter (where batted_balls >= 50 and null_ev_share > 0.05)
                   as venues_over_5pct
        from qa_ev_tracking group by all order by level, season
    """,
        "Worst venue-seasons for missing exit velocity": """
        select level, season, venue_name, batted_balls, null_ev_share,
               null_ev_ground_ball_share
        from qa_ev_tracking where batted_balls >= 200
        order by null_ev_share desc limit 10
    """,
        "Bridge cohorts (AAA in season t)": f"""
        select season,
               count(*) filter (where aaa_pa > 0) as aaa_hitters,
               count(*) filter (where aaa_pa >= {min_pa}) as aaa_hitters_min_pa,
               count(*) filter (where is_bridge_same) as bridge_same_season,
               count(*) filter (where is_bridge_next) as bridge_next_season,
               count(*) filter (where is_bridge_next and mlb_pa_next >= 50) as bridge_next_50pa
        from cohorts group by all order by season
    """,
    }


FOLDS_NOTE = (
    "Validation folds score next-season MLB outcomes: **F1 = AAA 2024 → MLB 2025**, "
    "**F2 = AAA 2025 → MLB 2026** (the `bridge_next_season` column for 2024 and 2025). "
    "The spec's fallback threshold is about 80 hitters per fold."
)


def build_report(cfg: Config, warehouse: Path | None = None) -> str:
    path = warehouse or cfg.paths.warehouse
    lines = ["# Day 2 data report", ""]
    with duckdb.connect(str(path), read_only=True) as con:
        for title, sql in queries(cfg).items():
            df = con.sql(sql).pl()
            lines += [f"## {title}", "", to_markdown(df), ""]
    lines += [FOLDS_NOTE, ""]
    lines += [
        "## Metric conventions",
        "",
        "Defined once in `dbt/models/staging/stg_pitches.sql`:",
        "- PA excludes IBB and non-PA events (baserunning outs, truncated PAs).",
        "- BB% is unintentional walks per PA.",
        "- Whiffs include foul tips (Savant convention); automatic balls/strikes are never swings.",
        "- Zone 1-9 is in, 11-14 is out; null zone is neither.",
        f"- Hard-hit is EV ≥ {cfg.thresholds.hard_hit_ev} mph; barrel is launch_speed_angle = 6.",
        "",
    ]
    return "\n".join(lines)


def write_report(cfg: Config) -> Path:
    out = cfg.paths.reports / "day2.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_report(cfg))
    return out
