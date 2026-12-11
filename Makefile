PYTHON ?= python
VENV_DIR ?= .venv

.PHONY: setup lint format test data train-smoke train clean

setup:
	$(PYTHON) -m venv $(VENV_DIR)
	$(VENV_DIR)/bin/pip install --upgrade pip
	$(VENV_DIR)/bin/pip install -e ".[dev]"

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

test:
	pytest -v

data:
	dvc repro

train-smoke:
	$(PYTHON) -m roadscan.train --smoke

train:
	$(PYTHON) -m roadscan.train

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
