# Will It Translate
Bayesian hierarchical model translating Triple-A Statcast hitter rates to MLB projections.
Portfolio project for a White Sox R&D application. Quality and honesty over cleverness.

## Environment
Develop in WSL2 Ubuntu, repo at ~/will-it-translate (Linux filesystem, not /mnt/c).
PyTensor needs gcc for fast sampling: `make doctor` must report a compiler.

## Stack
Python 3.12, uv, Polars, DuckDB, dbt-duckdb, PyMC 5 + nutpie, ArviZ, statsmodels, Typer, pytest, ruff, mypy, Quarto.

## Commands
uv sync | make check (lint + typecheck + fast tests, incl. dbt build on fixtures) | make doctor
make test-slow | make test-network (real requests, never in CI) | make spike
make data (wit ingest: resumable, skips existing partitions) | make transform (dbt build + tests)
make report-data (data/reports/day2.md) | make validate (baselines B0-B4 on folds F1/F2)
make sim (selection-bias simulation study). Still to come: make fit | report | all
Don't run `transform` while `ingest` is running: both open data/warehouse.duckdb.

## Validation (src/wit/validate, src/wit/models)
- Folds: F1 trains 2023-24 and predicts MLB 2025; F2 trains 2024-25 and predicts MLB 2026
  (narrow window = talent-drift decision). training_frame() raises on any season >= target.
- Holdout = AAA PA in T-1 and MLB PA in T. Features only from the window; outcomes from T.
- Every model returns draws of each hitter's rate; all scoring runs off draws. Primary
  metric: log score per trial (mixture over draws), plus weighted RMSE and interval coverage
  (count intervals: talent + binomial noise), also by MLB-volume tercile.
- B0-B3 get a beta predictive with phi fit on in-window AAA t -> MLB t+1 pairs, so they are
  judged on the projection, not on fake certainty. B4 is a Laplace-ML binomial GLMM
  (models/glmm.py) with plug-in beta.
- Known: B4 under-covers high-volume hitters (missing between-level talent change). That is
  the evidence for the spec's v2 player-specific translation term.

## Data layout
- data/raw/{mlb,aaa}/season=YYYY/{start}_{end}.parquet: raw Savant CSV, every column a string.
- data/raw/statsapi/{games,teams,team_hitting}/level=../season=YYYY.parquet, statsapi/people/.
- data/warehouse.duckdb: meta.ingest_manifest plus the dbt models. The model reads
  `player_season_level` (counts per batter, season, env) and `player_season_level_venue`.
- env is IL, PCL or MLB (the home team's league), the level effect's three values.

## Metric conventions (defined once, in dbt/models/staging/stg_pitches.sql)
- PA excludes IBB and non-PA events (truncated_pa, caught stealing, pickoffs, ...).
- BB% is unintentional (walk only). K is strikeout or strikeout_double_play.
- Swings include foul tips and bunt attempts. automatic_ball/automatic_strike (pitch clock) and
  pitchouts are never swings. Whiffs include foul tips (Savant convention).
- In zone = 1-9, out = 11-14, null zone is neither. BBE = type X with measured EV.
- Hard-hit = EV >= 95 (config). Barrel = launch_speed_angle 6.
- Missing EV is not random: almost all are ground balls (qa_ev_tracking). Dropping them biases
  hard-hit%/barrel% up at poorly tracked venues. Handle deliberately when modeling.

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
- AAA venue effects for hard-hit%/barrel% mix park and Hawk-Eye calibration, and venues differ
  in how many (mostly weak, grounded) batted balls go untracked.
- ABS: Triple-A used ABS from 2023-24, MLB adopted the challenge system in 2026.
- Selection on unobserved scouting info (probed by the simulation study).
