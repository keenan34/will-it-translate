# Will It Translate
Bayesian hierarchical model translating Triple-A Statcast hitter rates to MLB projections.
Portfolio project for a White Sox R&D application. Quality and honesty over cleverness.

## Environment
Develop in WSL2 Ubuntu, repo at ~/will-it-translate (Linux filesystem, not /mnt/c).
PyTensor needs gcc for fast sampling: `make doctor` must report a compiler.

## Stack
Python 3.12, uv, Polars, DuckDB, dbt-duckdb, PyMC 6 + nutpie, ArviZ 1.x (DataTree), Typer,
pytest, ruff, mypy, Quarto.

## Commands
uv sync | make check (lint + typecheck + fast tests, incl. dbt build on fixtures) | make doctor
make test-slow | make test-network (real requests, never in CI) | make spike
make data (wit ingest: resumable, skips existing partitions) | make transform (dbt build + tests)
make report-data (data/reports/day2.md) | make validate (baselines B0-B4 on folds F1/F2)
make sim (selection-bias simulation study) | make fit (Bayesian v1, all metrics, both folds;
wit fit --metric k_pct [--fold F1] [--version v2d] [--production] [--force])
make project (2027 Knights projections -> predictions/prereg_2027/, data/reports/prospects.md)
make charts (docs/figures/*.png, light + dark) | make report (tables -> report/_generated, Quarto
render -> report/_site/index.html) | make fit-all | make all (raw data to write-up).
wit project writes working projections to data/reports; only wit project --prereg writes
predictions/, and it refuses to overwrite. make all never touches the registered forecast.
Quarto lives in ~/opt (tarball install, no root), linked from ~/.local/bin.
Don't run `transform` while `ingest` is running: both open data/warehouse.duckdb.
Fits take ~1 min each. Run long jobs detached (setsid nohup) and poll: WSL sessions can drop.

## Bayesian v1 (src/wit/models/hierarchical.py, fit.py, checks.py)
- Venue-grain binomial: alpha + theta[hitter] + gamma[IL/PCL/MLB] + eta[park] + tau[season]
  + beta_age * hitter's mean age. Every structural choice below was forced by a failed check;
  the reasons are in the module docstring. Do not undo them without re-running the gate.
- Sum-to-zero / projections remove ridges: talent is projected to sum to zero and be
  uncorrelated with age; parks are ZeroSumNormal within each env; seasons are ZeroSumNormal.
- No within-hitter aging: a two-season window cannot separate aging from league drift (APC).
- Gate: prior predictive (K% >= 90% of rates in 5-45%), then R-hat/ESS/divergences on every
  sampled parameter. A failed fit is saved as *.failed.nc and never used by validation.
- nutpie low_rank adaptation was tried and diverged badly; keep diag.
- Versions (wit fit --version): v1; v2 adds zeta (hitter-specific MLB translation, bridge
  hitters only, zero-sum); v2d adds season-to-season talent change (delta for two-season
  hitters, zero-sum). Projection draws a fresh zeta for hitters with no MLB rows and a fresh
  next-season change with SD sigma_omega * sqrt(1 + 1/S). v2d fixed v1's high-volume
  under-coverage (Day 5: K% 61% -> 78%, chase 56% -> 78% at 80%).
- Production model: V2d (pre-registered rule; best log score on all six metrics), refit on
  2025-26 (fold P) to project 2027. For hard-hit and BB%, zeta is dropped (config model.drop_terms): sigma_zeta ~0.07 could not be told apart
  from 0 and chains disagreed. Per-fit sampler overrides live in sampling.fit_overrides.
- nutpie is NOT bit-reproducible run to run even with a fixed seed (parallel chains): an
  identical re-run can move R-hat/ESS. Never re-run a failed fit hoping it passes; fix the
  cause and record it in config.

## Reliability (wit reliability, dbt player_season_half)
- Split-half by game_pk parity, Spearman-Brown, stabilization point M = trials to r = 0.5.
- The model-implied M (1 / (sigma_theta^2 p (1 - p))) runs 1.2-1.6x faster than split-half:
  real data has extra-binomial noise; same missing-variance story as the coverage gap.

## Production model decision rule (fixed before the Day 5 results were read)
Best average log-score skill across the six metrics, provided 80% coverage is 70-90% overall
and >= 65% for high-volume hitters. If Bayesian versions don't beat B4, say so.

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
- Missing EV is not random: almost all are ground balls (qa_ev_tracking). Keenan's decision
  (Day 4): hard-hit% and barrel% use every ball in play (`bip`) as the denominator, so
  untracked balls count as weak contact. Exact for barrels, a mild assumption for hard-hit.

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
- v1 holds talent constant across levels and seasons; v2d relaxes both (iid season changes,
  no persistence beyond the window mean).
- No explicit aging in projections (APC confounding in a two-season window).
- v1 under-covers high-volume hitters, like B4; v2d fixes it.
- AAA venue effects for hard-hit%/barrel% mix park and Hawk-Eye calibration, and venues differ
  in how many (mostly weak, grounded) batted balls go untracked.
- ABS: Triple-A used ABS from 2023-24, MLB adopted the challenge system in 2026.
- Selection on unobserved scouting info (probed by the simulation study).

## Pre-registered forecast (predictions/prereg_2027/)
- knights_2027.csv + manifest.json (code commit, config/posterior sha256s), tagged prereg-2027.
- Never edit these files after the tag; score them after the 2027 season instead.
- Knights = 100+ PA for CLT in 2026 (bat_team from inning_topbot) or any CLT+CWS hitter.
- Prospect card sentences are DRAFTs for Keenan to rewrite by hand.
