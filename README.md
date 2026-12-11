# Will It Translate

How do Triple-A hitters' plate discipline and contact quality translate to MLB? This project uses a Bayesian hierarchical model on pitch-level Statcast data. It is validated out of sample on 2025 and 2026 call-ups, and it projects current Charlotte Knights hitters.

Work in progress. Results, the headline chart and the write-up land here as the project ships.

## Reproduce

Requires Linux or WSL2 with `build-essential` and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
make doctor   # confirms PyTensor found a C compiler
make check    # lint, typecheck, fast tests
```
