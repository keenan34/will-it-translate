"""Gathers the data behind each chart from posteriors, results and the warehouse, then renders."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import polars as pl
import xarray as xr
from scipy.special import expit

from wit.config import Config
from wit.features.build import METRIC_BY_NAME, METRICS, by_level, load_player_seasons
from wit.models.hierarchical import load, posterior_path
from wit.report import charts
from wit.report.projections import PLAIN_NAMES
from wit.validate.reliability import load_halves, reliability_table
from wit.validate.splits import production_fold

CHARLOTTE_PARK = "Truist Field"
MIN_SHRINK_PA = 20  # the shrinkage chart hides 1-3 PA cameos that stretch the axes


def _post(cfg: Config, metric: str) -> xr.DataTree:
    fold = production_fold(cfg)
    return load(posterior_path(cfg, METRIC_BY_NAME[metric], fold.name, cfg.production.version))


def _q(x: np.ndarray) -> dict[str, float]:
    return {
        "median": float(np.median(x)),
        "p10": float(np.quantile(x, 0.1)),
        "p90": float(np.quantile(x, 0.9)),
    }


def translation_frame(cfg: Config) -> pl.DataFrame:
    """MLB effect per metric in points, for an average IL hitter in the latest season."""
    rows = []
    for m in METRICS:
        p = _post(cfg, m.name)["posterior"].to_dataset()
        base = (p["alpha"] + p["tau"].isel(season=-1)).to_numpy().ravel()
        g = p["gamma"].sel(env_free="MLB").to_numpy().ravel()
        rows.append({"label": m.label} | _q(100 * (expit(base + g) - expit(base))))
    return pl.DataFrame(rows)


def coverage_frame(cfg: Config) -> pl.DataFrame:
    s = pl.read_csv(cfg.paths.results / "baselines.csv")
    return (
        s.filter(pl.col("model").is_in(["V1", "V2d"]))
        .group_by("model")
        .agg(
            pl.col("cov80_low_volume").mean().alias("low"),
            pl.col("cov80_mid_volume").mean().alias("mid"),
            pl.col("cov80_high_volume").mean().alias("high"),
        )
        .sort("model")
    )


def calibration_frame(cfg: Config, metric: str = "k_pct") -> pl.DataFrame:
    c = pl.read_csv(cfg.paths.results / "calibration.csv")
    return (
        c.filter((pl.col("metric") == metric) & pl.col("model").is_in(["V2d", "B3"]))
        .group_by("model", "bin")
        .agg(
            ((pl.col("projected") * pl.col("hitters")).sum() / pl.col("hitters").sum()).alias(
                "projected"
            ),
            ((pl.col("observed") * pl.col("hitters")).sum() / pl.col("hitters").sum()).alias(
                "observed"
            ),
        )
    )


def shrinkage_frame(cfg: Config) -> pl.DataFrame:
    """Raw 2026 AAA K% vs the model's AAA talent (IL, average park, 2026), K% posterior."""
    idata = _post(cfg, "k_pct")
    p = idata["posterior"].to_dataset().median(dim=("chain", "draw"))
    const = idata["constant_data"]
    talent = expit(
        float(p["alpha"])
        + float(p["tau"].isel(season=-1))
        + p["z_theta"].to_numpy() * float(p["sigma_theta"])
        + float(p["beta_age"]) * const["player_age_c"].to_numpy()
    )
    tal = pl.DataFrame({"batter_id": p["player"].to_numpy(), "talent": talent})
    season = production_fold(cfg).last_train
    rows = load_player_seasons(cfg.paths.warehouse).filter(pl.col("season") == season)
    aaa = by_level(rows, "aaa").filter(pl.col("pa") >= MIN_SHRINK_PA)
    raw = aaa.select("batter_id", (pl.col("k") / pl.col("pa")).alias("raw"), "pa")
    return raw.join(tal, on="batter_id")


def parks_frame(cfg: Config) -> pl.DataFrame:
    """AAA park effects on hard-hit%, in points vs an average AAA park."""
    p = _post(cfg, "hard_hit")["posterior"].to_dataset()
    alpha = p["alpha"].to_numpy().ravel()
    with duckdb.connect(str(cfg.paths.warehouse), read_only=True) as con:
        names = dict(
            con.sql(
                "select venue_id, any_value(venue_name) from stg_games "
                "where level = 'aaa' group by 1"
            ).fetchall()
        )
    rows = []
    for v in p["venue"].to_numpy():
        vid, env = str(v).split(":")
        if env == "MLB":
            continue
        eta = p["eta"].sel(venue=v).to_numpy().ravel()
        name = names.get(int(vid), vid)
        rows.append({"venue": name} | _q(100 * (expit(alpha + eta) - expit(alpha))))
    return pl.DataFrame(rows)


def reliability_frame(cfg: Config) -> pl.DataFrame:
    t = reliability_table(cfg, load_halves(cfg.paths.warehouse))
    labels = PLAIN_NAMES
    return t.select(pl.col("metric").replace_strict(labels).alias("label"), "level", "stabilize_pa")


def make_all(cfg: Config, projections: pl.DataFrame, out: Path) -> list[Path]:
    k = projections.filter(pl.col("metric") == "k_pct")
    tr, cov, cal = translation_frame(cfg), coverage_frame(cfg), calibration_frame(cfg)
    shr, pk, rel = shrinkage_frame(cfg), parks_frame(cfg), reliability_frame(cfg)
    paths: list[Path] = []
    paths += charts.save_both(lambda th: charts.dumbbell(k, th), out, "knights_k_pct")
    paths += charts.save_both(lambda th: charts.translation(tr, th), out, "translation")
    paths += charts.save_both(lambda th: charts.coverage(cov, th), out, "coverage_by_volume")
    paths += charts.save_both(lambda th: charts.calibration(cal, th), out, "calibration_k_pct")
    paths += charts.save_both(lambda th: charts.shrinkage(shr, th), out, "shrinkage_k_pct")
    paths += charts.save_both(
        lambda th: charts.parks(pk, th, CHARLOTTE_PARK), out, "aaa_parks_hard_hit"
    )
    paths += charts.save_both(lambda th: charts.reliability(rel, th), out, "reliability")
    return paths
