.PHONY: install lint typecheck test test-slow check doctor spike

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

check: lint typecheck test

doctor:
	uv run wit doctor

spike:
	uv run python scripts/spike_savant.py
