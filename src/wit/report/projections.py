"""2027 MLB projections for the 2026 Charlotte Knights, from the production posterior.

Each projection is the hitter's projected MLB *true-talent* rate next season: MLB environment,
an average park, the 2026 season effect, a fresh hitter-specific translation if he has no MLB
history, and a fresh season-to-season change (see predict_v1). The interval is the 80%
range of that talent, not of a box-score line, which would add binomial noise on top.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
import xarray as xr
from scipy.special import expit, logit

from wit.config import Config
from wit.features.build import METRICS, Metric
from wit.models.hierarchical import load, posterior_path, predict_v1
from wit.validate.splits import production_fold

CHARLOTTE, WHITE_SOX = "CLT", "CWS"
PLAIN_NAMES = {
    "k_pct": "Strikeout rate", "bb_pct": "Walk rate", "chase": "Chase rate",
    "z_contact": "Zone contact", "hard_hit": "Hard-hit rate", "barrel": "Barrel rate",
}  # fmt: skip
METRIC_ORDER = {m.name: i for i, m in enumerate(METRICS)}
# Which direction is good for the hitter, for plain-English summaries.
HIGHER_IS_BETTER = {
    "k_pct": False, "bb_pct": True, "chase": False, "z_contact": True, "hard_hit": True,
    "barrel": True,
}  # fmt: skip


def knights_cohort(warehouse: Path, season: int, min_pa: int) -> pl.DataFrame:
    """Hitters with >= min_pa PA for Charlotte, plus anyone who played for both CLT and CWS."""
    sql = f"""
        with t as (
            select batter_id, bat_team, sum(pa) as pa
            from player_season_team where season = {int(season)} group by all
        ),
        clt as (select batter_id, pa as clt_pa from t where bat_team = '{CHARLOTTE}'),
        cws as (select batter_id, pa as cws_pa from t where bat_team = '{WHITE_SOX}')
        select clt.batter_id, p.full_name, clt.clt_pa, coalesce(cws.cws_pa, 0) as cws_pa
        from clt
        left join cws using (batter_id)
        join stg_players p on p.player_id = clt.batter_id
        where clt.clt_pa >= {int(min_pa)} or cws.cws_pa > 0
        order by clt.clt_pa desc
    """
    with duckdb.connect(str(warehouse), read_only=True) as con:
        df: pl.DataFrame = con.sql(sql).pl()
    return df


@dataclass(frozen=True)
class LevelShift:
    """The typical AAA (IL) -> MLB change for an average hitter, from the posterior."""

    gamma_mlb: float  # logit, posterior median
    aaa_rate: float  # average IL hitter, 2026, average park
    mlb_rate: float


def level_shift(idata: xr.DataTree) -> LevelShift:
    post = idata["posterior"].to_dataset()
    alpha = post["alpha"].to_numpy().ravel()
    tau = post["tau"].isel(season=-1).to_numpy().ravel()
    g = post["gamma"].sel(env_free="MLB").to_numpy().ravel()
    return LevelShift(
        float(np.median(g)),
        float(np.median(expit(alpha + tau))),
        float(np.median(expit(alpha + tau + g))),
    )


def project_metric(
    cfg: Config,
    idata: xr.DataTree,
    m: Metric,
    aaa: pl.DataFrame,
    rng: np.random.Generator,
) -> pl.DataFrame:
    """One row per hitter: 2026 AAA line and the projected 2027 MLB talent with 80% range.

    `aaa` has batter_id, age_mid and the metric's counts for 2026 AAA (all AAA teams).
    `vs_flat` compares the projection with simply shifting his AAA rate by the average
    translation: positive means his projection sits above a flat translation.
    """
    draws = predict_v1(
        idata,
        aaa["batter_id"].to_numpy(),
        aaa["age_mid"].to_numpy().astype(float),
        cfg.validation.n_draws,
        rng,
    )
    shift = level_shift(idata)
    k = aaa[m.num].to_numpy().astype(float)
    n = aaa[m.den].to_numpy().astype(float)
    rate = np.where(n > 0, k / np.maximum(n, 1), np.nan)
    flat = expit(logit(np.clip(rate, 1e-3, 1 - 1e-3)) + shift.gamma_mlb)
    med = np.median(draws, axis=1)
    return pl.DataFrame(
        {
            "batter_id": aaa["batter_id"],
            "metric": m.name,
            "aaa_trials": n.astype(int),
            "aaa_rate": rate,
            "proj_median": med,
            "proj_p10": np.quantile(draws, 0.1, axis=1),
            "proj_p90": np.quantile(draws, 0.9, axis=1),
            "flat_translation": flat,
            "vs_flat": med - flat,
            "league_aaa": shift.aaa_rate,
            "league_mlb": shift.mlb_rate,
        }
    )


def aaa_2026(warehouse: Path, season: int, ids: list[int]) -> pl.DataFrame:
    """Each cohort hitter's AAA counts for the season, pooled over IL/PCL, with his age."""
    from wit.features.build import COUNT_COLUMNS, by_level, load_player_seasons

    rows = load_player_seasons(warehouse).filter(
        (pl.col("season") == season) & pl.col("batter_id").is_in(ids)
    )
    out = by_level(rows, "aaa").select("batter_id", "age_mid", *COUNT_COLUMNS)
    return out.sort("batter_id")


def build_projections(cfg: Config) -> pl.DataFrame:
    fold = production_fold(cfg)
    season = fold.last_train
    cohort = knights_cohort(cfg.paths.warehouse, season, cfg.thresholds.min_prospect_pa)
    aaa = aaa_2026(cfg.paths.warehouse, season, cohort["batter_id"].to_list())
    frames = []
    for i, m in enumerate(METRICS):
        idata = load(posterior_path(cfg, m, fold.name, cfg.production.version))
        rng = np.random.default_rng([cfg.sampling.seed, 2027, i])
        frames.append(project_metric(cfg, idata, m, aaa, rng))
    proj = pl.concat(frames)
    return cohort.join(proj, on="batter_id").sort("clt_pa", "metric", descending=[True, False])


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ForecastExistsError(Exception):
    """A registered forecast is already on disk; it is never overwritten."""


def write_prereg(cfg: Config, proj: pl.DataFrame, out_dir: Path, commit: str) -> Path:
    """The pre-registered forecast: projections plus a manifest that pins exactly what made it.

    Refuses to overwrite: once tagged and published, a forecast is only ever scored.
    """
    csv = out_dir / f"knights_{cfg.production.target_season}.csv"
    if csv.exists() or (out_dir / "manifest.json").exists():
        raise ForecastExistsError(f"{out_dir} already holds a registered forecast")
    out_dir.mkdir(parents=True, exist_ok=True)
    proj.with_columns(pl.col(pl.Float64).round(4)).write_csv(csv)
    fold = production_fold(cfg)
    manifest = {
        "forecast": "2027 MLB true-talent rates, 2026 Charlotte Knights "
        f"({proj['batter_id'].n_unique()} hitters)",
        "model": cfg.production.version,
        "train_seasons": list(fold.train_seasons),
        "code_commit": commit,
        "config_sha256": _sha(Path("config.yaml")),
        "projections_sha256": _sha(csv),
        "posteriors_sha256": {
            m.name: _sha(posterior_path(cfg, m, fold.name, cfg.production.version)) for m in METRICS
        },
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "scoring_plan": "After the 2027 season: log score and 80% coverage of each hitter's "
        "2027 MLB rates (hitters with MLB playing time), same harness as validation.",
    }
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path


# --- prospect cards ---


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def draft_line(rows: pl.DataFrame) -> str:
    """A template sentence for a card. Always marked DRAFT: Keenan rewrites these by hand."""
    by = {r["metric"]: r for r in rows.iter_rows(named=True)}
    k = by["k_pct"]
    holds = []
    for name, up in HIGHER_IS_BETTER.items():
        r = by[name]
        if r["aaa_trials"] == 0:
            continue
        better = r["vs_flat"] > 0 if up else r["vs_flat"] < 0
        if better:
            holds.append((abs(r["vs_flat"]), name))
    lead = (
        f"His {PLAIN_NAMES[max(holds)[1]].lower()} projects to hold up better than a flat "
        "translation; "
        if holds
        else ""
    )
    return (
        f"**DRAFT, Keenan edits:** {lead}expect K% around {100 * k['proj_median']:.0f}% "
        f"(80% range {100 * k['proj_p10']:.0f}-{100 * k['proj_p90']:.0f}%)."
    )


def cards_markdown(proj: pl.DataFrame) -> str:
    lines = [
        "# 2027 MLB projections: 2026 Charlotte Knights",
        "",
        "Projected MLB true-talent rates for 2027 from the production model (v2d, trained on "
        "2025-2026). The 80% range is for the hitter's underlying rate; a single season's box "
        "score adds noise on top. 'vs flat' compares the projection with shifting his 2026 AAA "
        "rate by the average AAA-to-MLB translation: it reflects sample size, park and age.",
        "",
    ]
    label = {m.name: m.label for m in METRICS}
    for bid in proj["batter_id"].unique(maintain_order=True):
        rows = proj.filter(pl.col("batter_id") == bid).sort(
            pl.col("metric").replace_strict(METRIC_ORDER)
        )
        first = rows.row(0, named=True)
        lines += [
            f"## {first['full_name']}",
            "",
            f"2026: {first['clt_pa']} PA for Charlotte"
            + (f", {first['cws_pa']} PA for the White Sox." if first["cws_pa"] else "."),
            "",
            "| skill | 2026 AAA | 2027 MLB projection | 80% range | vs flat |",
            "| --- | --- | --- | --- | --- |",
        ]
        for r in rows.iter_rows(named=True):
            aaa = "-" if r["aaa_trials"] == 0 else _pct(r["aaa_rate"])
            lines.append(
                f"| {label[r['metric']]} | {aaa} | {_pct(r['proj_median'])} | "
                f"{_pct(r['proj_p10'])}-{_pct(r['proj_p90'])} | {100 * r['vs_flat']:+.1f} pts |"
            )
        lines += ["", draft_line(rows), ""]
    return "\n".join(lines)
