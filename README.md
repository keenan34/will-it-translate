# Will It Translate

How do Triple-A hitters' plate discipline and contact quality translate to MLB? This project uses a Bayesian hierarchical model on pitch-level Statcast data. It is validated out of sample on 2025 and 2026 call-ups, and it projects current Charlotte Knights hitters.

Work in progress. Results, the headline chart and the write-up land here as the project ships.

## Reproduce

Requires Linux or WSL2 with `build-essential` and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
make doctor   # confirms PyTensor found a C compiler
make check    # lint, typecheck, fast tests (incl. the dbt warehouse built on fixtures)
make data     # pull 2023-2026 AAA + MLB pitch data and MLB Stats API reference data (~3.5 h, resumable)
make transform    # build the DuckDB warehouse with dbt and run every data test
make report-data  # volumes, game coverage, reconciliation with official totals, cohort sizes
```

The pull is deliberately slow: one request at a time with a pause in between, cached so nothing is fetched twice.
