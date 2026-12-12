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
    from wit.models.hierarchical import v1_projection
    from wit.validate.run import run_validation, write_results

    cfg = load_config()
    rows = load_player_seasons(cfg.paths.warehouse)
    res = run_validation(cfg, rows, {**MODELS, "V1": v1_projection})
    typer.echo(f"wrote {write_results(cfg, rows, res)}")


@app.command()
def fit(
    metric: Annotated[list[str], typer.Option(help="Repeatable, e.g. --metric k_pct")],
    fold: Annotated[str, typer.Option(help="F1, F2 or all")] = "all",
    force: bool = False,
) -> None:
    """Fit Bayesian v1 per metric and fold: prior check, sampling, diagnostics gate, report."""
    from wit.features.build import METRIC_BY_NAME, load_player_season_venues
    from wit.models.fit import fit_v1
    from wit.models.hierarchical import posterior_path
    from wit.validate.splits import folds

    cfg = load_config()
    rows = load_player_season_venues(cfg.paths.warehouse)
    chosen = [f for f in folds(cfg) if fold in ("all", f.name)]
    for name in metric:
        m = METRIC_BY_NAME[name]
        for f in chosen:
            if posterior_path(cfg, m, f.name).exists() and not force:
                typer.echo(f"{name} {f.name}: posterior exists, skipping (use --force)")
                continue
            typer.echo(f"wrote {fit_v1(cfg, rows, m, f)}")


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
