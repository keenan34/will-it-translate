# Will It Translate
Bayesian hierarchical model translating Triple-A Statcast hitter rates to MLB projections.
Portfolio project for a White Sox R&D application. Quality and honesty over cleverness.

## Environment
Develop in WSL2 Ubuntu, repo at ~/will-it-translate (Linux filesystem, not /mnt/c).
PyTensor needs gcc for fast sampling: `make doctor` must report a compiler.

## Stack
Python 3.12, uv, Polars, DuckDB, dbt-duckdb, PyMC 5 + nutpie, ArviZ, statsmodels, Typer, pytest, ruff, mypy, Quarto.

## Commands
uv sync | make check (lint + typecheck + fast tests) | make test-slow | make doctor | make spike
Pipeline targets (added as built): make data | transform | fit | validate | report | all

## Rules
- All config (seasons, thresholds, seeds, paths) lives in config.yaml. No magic numbers in code.
- Raw data is immutable. Cleaning happens in dbt models only.
- Model on counts with binomial likelihoods. Never fit on rates.
- Non-centered parameterization for every hierarchical effect.
- Validation is time-ordered. Never let target-season MLB data into training. Tests enforce this.
- Fail loudly: sampling must pass R-hat < 1.01, ESS > 400, zero divergences.
- Every new module ships with pytest tests. CI uses fixtures in tests/fixtures only, no network.
- Anything that fits a model or runs the simulation study is `@pytest.mark.slow` with a small
  version (~200 players, 2 chains, 300 draws). PR CI runs `-m "not slow"` and must stay ~2 min.
- Be polite to Baseball Savant: chunked pulls, backoff, caching, never refetch existing partitions.
  The User-Agent is generic; never put personal info in request headers.
- Prefer small, reviewable diffs. Explain modeling choices in docstrings.
- NOTES.md is Keenan's decision log, written in his own words. Do not write entries in it;
  put raw findings in data/ reports or PR descriptions for him to summarize.

## Known v1 limitations (write up in the appendix)
- Talent is constant within a fold's training window (random-walk talent is a v2 item).
- AAA venue effects for hard-hit%/barrel% mix park and Hawk-Eye calibration.
- ABS: Triple-A used ABS from 2023-24, MLB adopted the challenge system in 2026.
- Selection on unobserved scouting info (probed by the simulation study).
