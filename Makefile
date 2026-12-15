PY ?= .venv/bin/python
VIDEOS ?= data/videos

.PHONY: setup test test-all lint fixtures tables table-filters table-reps table-floor table-pose mlflow

setup:            ## create .venv and install everything
	python3.12 -m venv .venv && .venv/bin/pip install -U pip && .venv/bin/pip install -e ".[all]"

test:             ## fast tests (no model weights, no video)
	$(PY) -m pytest -m "not slow"

test-all:         ## includes real pose backends (downloads weights once)
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests scripts && $(PY) -m mypy

fixtures:         ## regenerate anonymized synthetic keypoint fixtures
	$(PY) scripts/make_fixtures.py

table-filters:    ## results/filters.md
	$(PY) -m onset.bench.filters

table-reps:       ## results/reps.md
	$(PY) -m onset.bench.reps

table-floor:      ## results/floor.md
	$(PY) -m onset.bench.floor

table-pose:       ## results/pose.md (needs clips in $(VIDEOS))
	$(PY) -m onset.bench.pose --videos $(VIDEOS)

tables: table-filters table-reps table-floor

mlflow:           ## browse every run behind every table
	MLFLOW_ALLOW_FILE_STORE=true $(PY) -m mlflow ui --backend-store-uri ./mlruns

ml:               ## learned squat model: nested evaluation + exports (see dvc.yaml)
	.venv/bin/dvc repro

golden:           ## parity data for the web engine tests
	$(PY) scripts/export_golden.py
