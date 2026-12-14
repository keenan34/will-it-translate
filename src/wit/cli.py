"""Command-line entrypoint. Each pipeline stage becomes a subcommand as it is built."""

from __future__ import annotations

import logging
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from wit.config import DEFAULT_CONFIG_PATH, LEVELS, load_config

app = typer.Typer(help="Will It Translate: AAA to MLB hitter projections.", no_args_is_help=True)


class LevelChoice(StrEnum):
    mlb = "mlb"
    aaa = "aaa"
    all = "all"


@app.callback()
def main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@app.command()
def config(path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Validate config.yaml and print the resolved values."""
    typer.echo(load_config(path).model_dump_json(indent=2))


@app.command()
def ingest(
    level: LevelChoice = LevelChoice.all,
    season: Annotated[list[int] | None, typer.Option(help="Repeatable; default: all")] = None,
    start: Annotated[str | None, typer.Option(help="Clip Savant windows (YYYY-MM-DD)")] = None,
    end: Annotated[str | None, typer.Option(help="Clip Savant windows (YYYY-MM-DD)")] = None,
    force: bool = False,
) -> None:
    """Pull raw Savant pitches and MLB Stats API reference data. Existing files are skipped."""
    from wit.ingest.pipeline import run_ingest

    cfg = load_config()
    levels = list(LEVELS) if level is LevelChoice.all else [level.value]
    run_ingest(
        cfg,
        levels,  # type: ignore[arg-type]  # validated by LevelChoice
        season or cfg.seasons,
        start=date.fromisoformat(start) if start else None,
        end=date.fromisoformat(end) if end else None,
        force=force,
    )


@app.command()
def transform() -> None:
    """Build the dbt warehouse and run every data test."""
    from wit.transform import dbt_build

    if not dbt_build(load_config()):
        raise typer.Exit(code=1)


@app.command("report-data")
def report_data() -> None:
    """Write the data report (volumes, coverage, reconciliation, cohort sizes)."""
    from wit.report_data import write_report

    typer.echo(f"wrote {write_report(load_config())}")


@app.command()
def validate() -> None:
    """Score B0-B4 and V1 (where fit) on the time-ordered folds; write data/results/baselines.*.

    V1 is scored from saved posteriors; metrics/folds without one are skipped with a warning.
    """
    from wit.features.build import load_player_seasons
    from wit.models.baselines import MODELS
    from wit.models.hierarchical import projection
    from wit.validate.run import run_validation, write_results

    cfg = load_config()
    rows = load_player_seasons(cfg.paths.warehouse)
    bayes = {"V1": projection("v1"), "V2": projection("v2"), "V2d": projection("v2d")}
    res = run_validation(cfg, rows, {**MODELS, **bayes})
    typer.echo(f"wrote {write_results(cfg, rows, res)}")


PREREG_DIR = Path("predictions/prereg_2027")
FIGURES_DIR = Path("docs/figures")


def _git_commit() -> str:
    import subprocess

    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
    return sha + ("+uncommitted-changes" if dirty.stdout.strip() else "")


@app.command()
def project(
    prereg: Annotated[
        bool, typer.Option(help="Write the registered forecast (refuses to overwrite)")
    ] = False,
) -> None:
    """2027 MLB projections for the 2026 Knights: working CSV and cards in data/reports.

    --prereg writes the registered forecast to predictions/ instead, and refuses if one exists.
    """
    from wit.report.projections import build_projections, cards_markdown, write_prereg

    cfg = load_config()
    proj = build_projections(cfg)
    out = cfg.paths.reports
    out.mkdir(parents=True, exist_ok=True)
    if prereg:
        write_prereg(cfg, proj, PREREG_DIR, _git_commit())
        out_csv = PREREG_DIR
    else:
        out_csv = out / f"projections_{cfg.production.target_season}.csv"
        proj.write_csv(out_csv)
    (out / "prospects.md").write_text(cards_markdown(proj))
    typer.echo(f"{proj['batter_id'].n_unique()} hitters; wrote {out_csv} and {out}/prospects.md")


PREREG_ALL_DIR = Path("predictions/prereg_2027_all")


@app.command("project-all")
def project_all(
    prereg: Annotated[
        bool, typer.Option(help="Write the registered forecast (refuses to overwrite)")
    ] = False,
) -> None:
    """2027 MLB projections for every 2026 AAA hitter with 100+ PA, on all 30 teams.

    The Knights rows are checked against the registered prereg-2027 forecast first.
    --prereg writes the registered all-teams forecast to predictions/ and refuses if one exists.
    """
    from wit.report.projections import build_all_projections, write_prereg

    cfg = load_config()
    target = cfg.production.target_season
    proj = build_all_projections(cfg, PREREG_DIR / f"knights_{target}.csv")
    if prereg:
        write_prereg(
            cfg,
            proj,
            PREREG_ALL_DIR,
            _git_commit(),
            stem="aaa",
            forecast=f"2027 MLB true-talent rates, every 2026 Triple-A hitter with "
            f"{cfg.thresholds.min_prospect_pa}+ PA plus the registered Knights cohort, 30 teams",
            extra={"knights_rows": "identical to the prereg-2027 forecast (checked at build)"},
        )
        out_csv = PREREG_ALL_DIR / f"aaa_{target}.csv"
    else:
        cfg.paths.reports.mkdir(parents=True, exist_ok=True)
        out_csv = cfg.paths.reports / f"projections_all_{target}.csv"
        proj.write_csv(out_csv)
    n_teams = proj["primary_team"].n_unique()
    typer.echo(f"{proj['batter_id'].n_unique()} hitters, {n_teams} teams; wrote {out_csv}")


@app.command("export-app")
def export_app(
    out: Annotated[Path, typer.Option(help="Where to write teams.json")] = Path(
        "data/reports/app/teams.json"
    ),
) -> None:
    """Write the "pick your team" page's data from the registered all-teams forecast."""
    import hashlib
    import json

    import polars as pl

    from wit.features.build import load_player_seasons
    from wit.report.app_data import CARD_VALUES, build_app_data, mlb_lines, report_card, team_info
    from wit.report.projections import aaa_team_pa, team_rosters
    from wit.validate.splits import production_fold

    cfg = load_config()
    season = production_fold(cfg).last_train
    csv = PREREG_ALL_DIR / f"aaa_{cfg.production.target_season}.csv"
    proj = pl.read_csv(csv)
    cohort = proj.unique("batter_id").select("batter_id", "primary_team")
    rosters = team_rosters(aaa_team_pa(cfg.paths.warehouse, season), cohort)
    meta = {
        "season": season,
        "target_season": cfg.production.target_season,
        "model": cfg.production.version,
        "tag": "prereg-2027-all",
        "forecast_sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
    }
    rows = load_player_seasons(cfg.paths.warehouse)
    mlb = mlb_lines(rows, aaa_team_pa(cfg.paths.warehouse, season, "mlb"), season)
    data = build_app_data(proj, rosters, team_info(cfg.paths.raw, season), meta, mlb)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    in_mlb = sum(h["mlb"] is not None for h in data["hitters"])
    n_teams, n_hitters = len(data["teams"]), len(data["hitters"])
    typer.echo(f"{n_teams} teams, {n_hitters} hitters ({in_mlb} with MLB time); wrote {out}")

    seasons = report_card(cfg, rows)
    card_path = out.with_name("report_card.json")
    card = {"values": list(CARD_VALUES), "seasons": seasons}
    card_path.write_text(json.dumps(card, separators=(",", ":")) + "\n")
    sizes = ", ".join(f"{s['season']}: {len(s['hitters'])}" for s in seasons)
    typer.echo(f"report card ({sizes} hitters, matches published validation); wrote {card_path}")


@app.command()
def charts() -> None:
    """Render every README / write-up figure (light and dark) into docs/figures/."""
    import polars as pl

    from wit.report.figures import make_all

    cfg = load_config()
    proj = pl.read_csv(PREREG_DIR / f"knights_{cfg.production.target_season}.csv")
    for p in make_all(cfg, proj, FIGURES_DIR):
        typer.echo(f"wrote {p}")


@app.command()
def report() -> None:
    """Export the write-up tables to report/_generated/ and render report/ with Quarto."""
    import shutil
    import subprocess

    from wit.report.export import export_tables

    cfg = load_config()
    for path in export_tables(cfg, Path("report/_generated")):
        typer.echo(f"wrote {path}")
    if shutil.which("quarto") is None:
        typer.echo("quarto not found: tables exported, page not rendered")
        raise typer.Exit(code=1)
    subprocess.run(["quarto", "render", "report"], check=True)


@app.command()
def reliability() -> None:
    """Split-half reliability and stabilization points; cross-checked against v1's talent SD."""
    from wit.features.build import METRICS
    from wit.models.hierarchical import load, posterior_path
    from wit.validate.reliability import load_halves, reliability_table
    from wit.validate.splits import folds

    cfg = load_config()
    last = folds(cfg)[-1].name  # the most recent fold's posterior
    sigma = {}
    for m in METRICS:
        path = posterior_path(cfg, m, last, "v1")
        if path.exists():
            sigma[m.name] = float(load(path)["posterior"]["sigma_theta"].median())
    table = reliability_table(cfg, load_halves(cfg.paths.warehouse), sigma)
    lines = [
        "# Reliability: how fast does each skill stabilize?",
        "",
        "Split-half (whole games by game_pk parity), pooled over 2023-2026 hitter-seasons with "
        f"at least {cfg.reliability.min_half_trials} trials in each half. r_full_season is the "
        "Spearman-Brown step-up. stabilize_trials is where reliability reaches 0.5; "
        "stabilize_pa converts it to plate appearances. model_stabilize_trials is what v1's "
        f"talent SD ({last}) implies: 1 / (sigma_theta^2 p (1 - p)).",
        "",
        "| " + " | ".join(table.columns) + " |",
        "| " + " | ".join("---" for _ in table.columns) + " |",
        *["| " + " | ".join(str(v) for v in r) + " |" for r in table.iter_rows()],
        "",
    ]
    out = cfg.paths.results / "reliability.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    typer.echo(f"wrote {out}")


@app.command()
def fit(
    metric: Annotated[list[str], typer.Option(help="Repeatable, e.g. --metric k_pct")],
    fold: Annotated[str, typer.Option(help="F1, F2 or all")] = "all",
    version: Annotated[str, typer.Option(help="v1, v2 or v2d")] = "v1",
    production: Annotated[bool, typer.Option(help="Fit the production window")] = False,
    force: bool = False,
) -> None:
    """Fit a Bayesian version per metric and fold: prior check, sampling, gate, report."""
    from wit.features.build import METRIC_BY_NAME, load_player_season_venues
    from wit.models.fit import fit_model
    from wit.models.hierarchical import posterior_path
    from wit.validate.splits import folds, production_fold

    cfg = load_config()
    rows = load_player_season_venues(cfg.paths.warehouse)
    chosen = (
        [production_fold(cfg)] if production else [f for f in folds(cfg) if fold in ("all", f.name)]
    )
    for name in metric:
        m = METRIC_BY_NAME[name]
        for f in chosen:
            if posterior_path(cfg, m, f.name, version).exists() and not force:
                typer.echo(f"{version} {name} {f.name}: posterior exists, skipping (--force)")
                continue
            typer.echo(f"wrote {fit_model(cfg, rows, m, f, version)}")


@app.command()
def sim(
    replications: Annotated[int | None, typer.Option(help="Default: config")] = None,
) -> None:
    """Run the selection-bias simulation study; write data/results/sim_study.*."""
    from wit.sim.study import run_study, write_study

    cfg = load_config()
    s = cfg.simulation
    draws = run_study(s, s.n_players, replications or s.replications, cfg.sampling.seed)
    typer.echo(f"wrote {write_study(cfg, draws)}")


@app.command()
def doctor() -> None:
    """Check that PyTensor found a C compiler. Without one, PyMC sampling is very slow."""
    import pytensor

    cxx = pytensor.config.cxx  # type: ignore[attr-defined]  # not re-exported in stubs
    if not cxx:
        typer.echo("PyTensor has no C compiler (pure-Python fallback). Install build-essential.")
        raise typer.Exit(code=1)
    typer.echo(f"PyTensor compiler: {cxx}")
