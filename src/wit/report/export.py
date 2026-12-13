"""Exports the write-up's tables as small Markdown files (report/_generated/), so the Quarto
page renders from committed inputs without the warehouse or posteriors."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from wit.config import Config
from wit.features.build import METRICS
from wit.models.hierarchical import diagnose, load, posterior_path
from wit.report.figures import reliability_frame, translation_frame
from wit.report.projections import PLAIN_NAMES
from wit.sim.study import summarize
from wit.validate.splits import production_fold

MODELS_SHOWN = ("B0", "B1", "B2", "B3", "B4", "V1", "V2d")
MODEL_NAMES = {
    "B0": "League average", "B1": "Raw AAA line", "B2": "AAA + flat shift",
    "B3": "Marcel-style", "B4": "Mixed model (ML)", "V1": "Bayesian v1",
    "V2d": "Production (v2d)",
}  # fmt: skip


def md(df: pl.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |"
    rule = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = [
        "| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in df.iter_rows()
    ]
    return "\n".join([head, rule, *body]) + "\n"


def skill_table(scores: pl.DataFrame) -> pl.DataFrame:
    """Log-score skill vs B0 (milli-nats per trial), metric x model, best in bold."""
    avg = (
        scores.filter(pl.col("model").is_in(MODELS_SHOWN))
        .group_by("metric", "model")
        .agg(pl.col("skill_vs_b0_milli").mean())
    )
    rows = []
    for m in METRICS:
        sub = {
            r["model"]: r["skill_vs_b0_milli"]
            for r in avg.filter(pl.col("metric") == m.name).iter_rows(named=True)
        }
        best = max(sub, key=lambda k: sub[k])
        rows.append(
            {"Skill": PLAIN_NAMES[m.name]}
            | {
                MODEL_NAMES[k]: (f"**{sub[k]:.2f}**" if k == best else f"{sub[k]:.2f}")
                for k in MODELS_SHOWN
                if k in sub
            }
        )
    return pl.DataFrame(rows)


def summary_table(scores: pl.DataFrame) -> pl.DataFrame:
    return (
        scores.filter(pl.col("model").is_in(MODELS_SHOWN))
        .group_by("model")
        .agg(
            pl.col("skill_vs_b0_milli").mean().alias("Mean skill"),
            (100 * pl.col("cov80").mean()).round(0).cast(pl.Int64).alias("80% coverage (%)"),
            (100 * pl.col("cov80_high_volume").mean())
            .round(0)
            .cast(pl.Int64)
            .alias("Everyday players (%)"),
        )
        .sort("Mean skill", descending=True)
        .with_columns(pl.col("model").replace_strict(MODEL_NAMES).alias("Model"))
        .with_columns(pl.col("Mean skill").map_elements(lambda v: f"{v:.2f}", return_dtype=pl.Utf8))
        .select("Model", "Mean skill", "80% coverage (%)", "Everyday players (%)")
    )


def gate_table(cfg: Config) -> pl.DataFrame:
    fold = production_fold(cfg)
    rows = []
    for m in METRICS:
        d = diagnose(load(posterior_path(cfg, m, fold.name, cfg.production.version)))
        rows.append(
            {"Skill": PLAIN_NAMES[m.name], "Max R-hat": f"{d.max_rhat:.3f}",
             "Min bulk ESS": f"{d.min_ess_bulk:.0f}", "Min tail ESS": f"{d.min_ess_tail:.0f}",
             "Divergences": d.divergences}
        )  # fmt: skip
    return pl.DataFrame(rows)


def export_tables(cfg: Config, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    scores = pl.read_csv(cfg.paths.results / "baselines.csv")
    tr = (
        translation_frame(cfg)
        .with_columns(
            pl.col("label")
            .replace_strict({m.label: PLAIN_NAMES[m.name] for m in METRICS})
            .alias("Skill"),
            pl.format("{} to {}", pl.col("p10").round(1), pl.col("p90").round(1)).alias(
                "80% interval"
            ),
            pl.col("median").round(1).alias("Change (points)"),
        )
        .select("Skill", "Change (points)", "80% interval")
    )
    sim = summarize(pl.read_csv(cfg.paths.results / "sim_study.csv"), cfg.simulation.gamma_mlb)
    sim = sim.select(
        pl.col("scenario").str.to_uppercase().alias("Selection"),
        pl.col("estimator")
        .replace_strict(
            {
                "A_all_hitters": "A: every AAA hitter",
                "B_callups_only": "B: call-ups only",
                "C_naive_factor": "C: naive factor",
            }
        )
        .alias("Estimator"),
        pl.col("bias")
        .map_elements(lambda v: f"{v:+.3f}", return_dtype=pl.Utf8)
        .alias("Bias (logit)"),
        pl.col("sd").map_elements(lambda v: f"{v:.3f}", return_dtype=pl.Utf8).alias("SD"),
    )
    rel = (
        reliability_frame(cfg)
        .pivot(on="level", index="label", values="stabilize_pa")
        .rename({"label": "Skill", "aaa": "Triple-A (PA)", "mlb": "MLB (PA)"})
        .sort("MLB (PA)")
    )
    tables = {
        "skill.md": skill_table(scores),
        "summary.md": summary_table(scores),
        "translation.md": tr,
        "sim.md": sim,
        "reliability.md": rel,
        "gate.md": gate_table(cfg),
    }
    paths = []
    for name, df in tables.items():
        p = out / name
        p.write_text(md(df))
        paths.append(p)
    return paths
