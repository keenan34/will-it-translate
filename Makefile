.PHONY: all fit-all report install lint typecheck test test-slow test-network check doctor spike data transform report-data validate sim fit reliability project charts

install:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest -m "not slow and not network"

test-slow:
	uv run pytest -m "slow"

test-network:
	uv run pytest -m "network"

check: lint typecheck test

doctor:
	uv run wit doctor

spike:
	uv run python scripts/spike_savant.py

data:
	uv run wit ingest

transform:
	uv run wit transform

report-data:
	uv run wit report-data

validate:
	uv run wit validate

sim:
	uv run wit sim

fit:
	uv run wit fit --metric k_pct --metric bb_pct --metric chase --metric z_contact --metric hard_hit --metric barrel

reliability:
	uv run wit reliability

project:
	uv run wit project

charts:
	uv run wit charts

METRICS = --metric k_pct --metric bb_pct --metric chase --metric z_contact --metric hard_hit --metric barrel

# Every fit the results depend on. Existing posteriors are skipped; delete to refit.
fit-all:
	uv run wit fit --version v1 $(METRICS)
	uv run wit fit --version v2d $(METRICS)
	uv run wit fit --version v2d --production $(METRICS)

report:
	uv run wit report

# Raw data to write-up. Never touches the registered forecast in predictions/.
all: data transform fit-all validate sim reliability charts report
