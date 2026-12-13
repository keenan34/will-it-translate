"""Projections, prospect cards and charts, on fake posteriors and synthetic frames."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit, logit

from tests.conftest import config_for
from tests.test_hierarchical import fake_posterior
from wit.features.build import COUNT_COLUMNS, METRICS
from wit.report import charts
from wit.report.projections import cards_markdown, draft_line, level_shift, project_metric

K = next(m for m in METRICS if m.name == "k_pct")


def aaa_frame() -> pl.DataFrame:
    rec = dict.fromkeys(COUNT_COLUMNS, 0)
    return pl.DataFrame(
        [
            {"batter_id": 2, "age_mid": 26.0} | rec | {"pa": 400, "k": 80},
            {"batter_id": 3, "age_mid": 26.0} | rec | {"pa": 120, "k": 40},
        ]
    )


def test_projection_intervals_and_flat_translation(tmp_path: Path) -> None:
    cfg = config_for(tmp_path)
    idata = fake_posterior([1, 2, 3])
    out = project_metric(cfg, idata, K, aaa_frame(), np.random.default_rng(0))
    assert out.height == 2
    assert (out["proj_p10"] <= out["proj_median"]).all()
    assert (out["proj_median"] <= out["proj_p90"]).all()
    # Fake posterior: alpha = logit(.2), MLB shift +0.5, everyone at zero talent.
    shift = level_shift(idata)
    assert np.isclose(shift.mlb_rate, expit(logit(0.2) + 0.5))
    row = out.filter(pl.col("batter_id") == 2).row(0, named=True)
    assert np.isclose(row["aaa_rate"], 0.2)
    assert np.isclose(row["flat_translation"], expit(logit(0.2) + 0.5))
    assert np.isclose(row["vs_flat"], row["proj_median"] - row["flat_translation"])


def card_rows(vs_chase: float) -> pl.DataFrame:
    base = {
        "batter_id": 7,
        "full_name": "Test Hitter",
        "clt_pa": 300,
        "cws_pa": 0,
        "aaa_trials": 300,
        "aaa_rate": 0.2,
        "proj_p10": 0.2,
        "proj_p90": 0.3,
    }
    return pl.DataFrame(
        [
            base
            | {
                "metric": m.name,
                "proj_median": 0.25,
                "vs_flat": vs_chase if m.name == "chase" else 0.0,
            }
            for m in METRICS
        ]
    )


def test_draft_line_is_marked_and_names_a_skill_that_holds_up() -> None:
    line = draft_line(card_rows(vs_chase=-0.03))  # lower chase than a flat translation: good
    assert line.startswith("**DRAFT, Keenan edits:**")
    assert "chase" in line and "25%" in line


def test_cards_have_one_section_per_hitter() -> None:
    md = cards_markdown(card_rows(-0.01))
    assert md.count("## Test Hitter") == 1
    assert md.count("| K% |") == 1 and "DRAFT" in md


def test_every_chart_renders(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    names = [f"Hitter {i}" for i in range(6)]
    k = pl.DataFrame({"full_name": names, "aaa_rate": rng.uniform(0.15, 0.3, 6)}).with_columns(
        (pl.col("aaa_rate") + 0.03).alias("proj_median"),
        (pl.col("aaa_rate") + 0.0).alias("proj_p10"),
        (pl.col("aaa_rate") + 0.06).alias("proj_p90"),
    )
    labels = [m.label for m in METRICS]
    tr = pl.DataFrame({"label": labels, "median": rng.normal(0, 2, 6)}).with_columns(
        (pl.col("median") - 0.5).alias("p10"), (pl.col("median") + 0.5).alias("p90")
    )
    cov = pl.DataFrame(
        {"model": ["V1", "V2d"], "low": [0.83, 0.85], "mid": [0.73, 0.82], "high": [0.62, 0.77]}
    )
    p = np.linspace(0.15, 0.32, 10)
    cal = pl.DataFrame(
        {
            "model": ["V2d"] * 10 + ["B3"] * 10,
            "projected": [*p, *p],
            "observed": [*(p + 0.004), *(p - 0.01)],
        }
    )
    shr = pl.DataFrame({"raw": rng.uniform(0.1, 0.35, 50), "pa": rng.integers(50, 500, 50)})
    shr = shr.with_columns((0.22 + 0.5 * (pl.col("raw") - 0.22)).alias("talent"))
    pk = pl.DataFrame(
        {
            "venue": ["Truist Field", "Park A", "Park B"],
            "median": [1.0, -0.5, 0.2],
            "p10": [0.5, -1.0, -0.2],
            "p90": [1.5, 0.0, 0.6],
        }
    )
    rel = pl.DataFrame(
        {
            "label": labels * 2,
            "level": ["aaa"] * 6 + ["mlb"] * 6,
            "stabilize_pa": [69, 152, 51, 65, 78, 87, 69, 170, 47, 71, 82, 88],
        }
    )
    makers = {
        "dumbbell": lambda t: charts.dumbbell(k, t),
        "translation": lambda t: charts.translation(tr, t),
        "coverage": lambda t: charts.coverage(cov, t),
        "calibration": lambda t: charts.calibration(cal, t),
        "shrinkage": lambda t: charts.shrinkage(shr, t),
        "parks": lambda t: charts.parks(pk, t, "Truist Field"),
        "reliability": lambda t: charts.reliability(rel, t),
    }
    for name, make in makers.items():
        paths = charts.save_both(make, tmp_path, name)
        assert [p.name for p in paths] == [f"{name}.png", f"{name}-dark.png", f"{name}-site.png"]
        assert all(p.stat().st_size > 10_000 for p in paths)


def test_registered_forecast_is_never_overwritten(tmp_path: Path) -> None:
    import pytest

    from wit.report.projections import ForecastExistsError, write_prereg

    cfg = config_for(tmp_path)
    out = tmp_path / "prereg"
    out.mkdir()
    (out / "knights_2027.csv").write_text("registered\n")
    with pytest.raises(ForecastExistsError):
        write_prereg(cfg, pl.DataFrame({"batter_id": [1]}), out, "abc")
    assert (out / "knights_2027.csv").read_text() == "registered\n"
