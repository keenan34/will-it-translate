"""Command-line entrypoint. Each pipeline stage becomes a subcommand as it is built."""

from __future__ import annotations

from pathlib import Path

import typer

from wit.config import DEFAULT_CONFIG_PATH, load_config

app = typer.Typer(help="Will It Translate: AAA to MLB hitter projections.", no_args_is_help=True)


@app.command()
def config(path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Validate config.yaml and print the resolved values."""
    typer.echo(load_config(path).model_dump_json(indent=2))


@app.command()
def doctor() -> None:
    """Check that PyTensor found a C compiler. Without one, PyMC sampling is very slow."""
    import pytensor

    cxx = pytensor.config.cxx  # type: ignore[attr-defined]  # not re-exported in stubs
    if not cxx:
        typer.echo("PyTensor has no C compiler (pure-Python fallback). Install build-essential.")
        raise typer.Exit(code=1)
    typer.echo(f"PyTensor compiler: {cxx}")
