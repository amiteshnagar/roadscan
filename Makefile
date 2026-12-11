PYTHON ?= python
VENV_DIR ?= .venv

.PHONY: setup lint format test clean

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

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
