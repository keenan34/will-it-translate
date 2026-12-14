# Will It Translate

**Going from Triple-A to MLB, a hitter's plate discipline takes a real hit: about +2.7 points of strikeout rate and −3.2 points of walk rate. His contact quality carries over almost untouched.** A Bayesian hierarchical model on 5.6 million pitches of Statcast data was tested on 2025 and 2026 call-ups, beat every baseline on all six skills, and projects every 2026 Charlotte Knights hitter for 2027.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/knights_k_pct-dark.png">
  <img alt="2026 Triple-A strikeout rate and projected 2027 MLB strikeout rate, with 80% ranges, for 27 Charlotte Knights hitters" src="docs/figures/knights_k_pct.png">
</picture>

Write-up: **[www.keenanjajeh.com/will-it-translate](https://www.keenanjajeh.com/will-it-translate/)**, a plain-language main section plus a technical appendix.

Pick your team: **[www.keenanjajeh.com/will-it-translate/teams](https://www.keenanjajeh.com/will-it-translate/teams/)** shows every 2026 Triple-A hitter's projected 2027 MLB skills, team by team.

## Key findings

1. **Discipline drops, contact holds.** Moving from an average International League park to MLB, the changes are:
   - strikeout rate: +2.7 points
   - walk rate: −3.2
   - chase rate: +2.5
   - zone contact: −0.7
   - hard-hit and barrel rates: within ±0.3 of zero
2. **Honest uncertainty needs two extra ideas.** Hitters translate differently, and they change from season to season. Without those two terms, only 62–63% of everyday players landed inside their 80% ranges. With them, 77% did, and 82% of all hitters.
3. **Studying only call-ups is biased.** In 200 simulated worlds with a known answer, a call-ups-only model overstated the MLB strikeout penalty by about 20%. Keeping every Triple-A hitter in the model removed the bias.

## Validation

Time-ordered: train on 2023-24 and score MLB 2025, then train on 2024-25 and score MLB 2026, with about 400 hitters each. The production model was chosen by a rule written down before the results were read.

| Model | Log-score skill (mean of 6) | 80% coverage | Everyday players |
| --- | --- | --- | --- |
| **Production (v2d)** | **1.48** | 82% | 77% |
| Bayesian v1 | 1.12 | 74% | 63% |
| Mixed model (GLMM, ML) | 1.11 | 73% | 62% |
| Marcel-style | 0.60 | 83% | 78% |
| League average | 0.00 | 82% | 81% |

Skill is milli-nats per trial relative to the league average; higher is better. v2d is best on every one of the six skills. Full tables are in the write-up appendix and `data/results/` (after `make all`).

## How the model works

Every Triple-A and MLB hitter-season, split by ballpark, is modeled as successes out of trials. Each hitter has one underlying talent shared by both levels, adjusted for league, park, season and age, plus a hitter-specific translation and a season-to-season change. Partial pooling pulls small samples toward the average by an amount the data decides.

It's fit in PyMC with nutpie. Every fit must pass a convergence gate (R-hat < 1.01, ESS > 400, zero divergences), and the gate was never loosened. Every structural choice was forced by a failing check; the write-up's appendix lists each one and why.

## Pre-registered forecast

`predictions/prereg_2027/` holds the 2027 projections for all 27 Knights hitters, plus a manifest pinning the code commit, config and posterior checksums. It's tagged **`prereg-2027`**. The code refuses to overwrite it (`wit project --prereg`). A public copy is published with the write-up. The forecast will be scored after the 2027 season.

`predictions/prereg_2027_all/` does the same for every 2026 Triple-A hitter with 100+ PA (565 hitters, 30 teams), tagged **`prereg-2027-all`** (`wit project-all --prereg`). Its Knights rows are checked to be identical to `prereg-2027` before anything is written. `wit export-app` turns it into the team page's data.

## Reproduce

Linux or WSL2, with `build-essential` and [uv](https://docs.astral.sh/uv/). [Quarto](https://quarto.org) is needed for the write-up.

```bash
uv sync
make doctor   # PyTensor found a C compiler (without one, sampling is very slow)
make check    # lint, typecheck, offline tests (incl. dbt built on fixtures): ~1 min
make all      # raw data to write-up: data, transform, fit-all, validate, sim, reliability, charts, report
```

Roughly how long `make all` takes from scratch:
- **About 3.5 hours for the Savant pull.** It's deliberately polite, resumable, and never re-fetches anything.
- **About 1.5 hours of model fits** on a 16-core machine.

`make all` never touches the registered forecast.

**Fits are reproducible to the gate, not to the byte.** nutpie isn't bit-reproducible run to run, even with a fixed seed. A re-run passes the same gate, but its numbers can differ in the last decimals.

## Limitations

- **Scouting information:** teams also select call-ups on things the data can't see. A simulation puts this bias at about half a strikeout point.
- **No aging:** a two-season window can't separate aging from league drift. The `v2d` model treats age as a trait of the hitter, not a trajectory.
- **Rule changes:** Triple-A has used ABS since 2023, and MLB added the challenge system in 2026. The MLB chase penalty grew from +0.4 to +1.0 to +2.4 points across windows, which is an open question.
- **Ball tracking:** about 1% of Triple-A batted balls go untracked, almost all of them weak grounders. They're counted as weak contact.
- **The highest projected strikeout rates** run a couple of points too high.

## How AI was used and checked

Built with Claude Code, one planned stage and one PR at a time. Each stage was planned first, and every non-mechanical modeling decision went to me with diagnostics and trade-offs. The machine-checkable parts were checked by machine:
- data that reconciles exactly to official totals
- 90 tests, including parameter recovery on planted answers
- an unloosened convergence gate
- a pre-registered model-choice rule
- a forecast the code cannot overwrite

## Tools

| Job | Tools |
| --- | --- |
| Data sources | Baseball Savant (pitch-level Statcast) and the MLB Stats API (schedules, ballparks, leagues, player bios, official totals) |
| Download | httpx with tenacity backoff: one request at a time, cached, resumable |
| Storage and cleaning | DuckDB (a single-file database), dbt (SQL models plus automatic data tests), Polars |
| Modeling | PyMC (Bayesian model), nutpie (sampler), ArviZ (diagnostics), NumPy and SciPy (baselines and the from-scratch GLMM) |
| Charts and write-up | matplotlib (validated color palette, light, dark and site themes), Quarto (the write-up page) |
| Code quality | pytest (90 tests), ruff, mypy, pre-commit, GitHub Actions CI |
| Environment | Python 3.12 with uv, Typer CLI, Make, WSL2 Ubuntu |
| Build partner | Claude Code |
