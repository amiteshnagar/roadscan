PYTHON ?= python
VENV_DIR ?= .venv

.PHONY: setup lint format test data train-smoke train evaluate gate export-onnx serve drift-report relabel-export clean

setup:
	$(PYTHON) -m venv $(VENV_DIR)
	$(VENV_DIR)/bin/pip install --upgrade pip
	$(VENV_DIR)/bin/pip install -e ".[all]"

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

evaluate:
	$(PYTHON) -m roadscan.evaluate

gate:
	$(PYTHON) -m roadscan.gate

export-onnx:
	$(PYTHON) -m roadscan.export_onnx

serve:
	uvicorn roadscan.api.app:app --host 0.0.0.0 --port 8000

drift-report:
	$(PYTHON) -m roadscan.monitoring.drift

relabel-export:
	$(PYTHON) -m roadscan.monitoring.relabel_export

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
