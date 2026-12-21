# Run order: audit -> splits -> baselines -> mlp -> eval -> leak
# Every notebook is executed top to bottom in place (outputs and execution counters kept).
#   make all                    full pipeline
#   DLC_SAMPLE_FRAC=0.3 make all  reduced copy of the data (state it in the report)

PY      ?= .venv/bin/python
JUPYTER ?= .venv/bin/jupyter
RUN      = $(JUPYTER) nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1

.PHONY: all audit splits clean baselines mlp eval leak test screenshots verify-md5 env

all: audit splits baselines mlp eval leak test

env:
	uv venv --python 3.12 .venv || python3 -m venv .venv
	$(PY) -m pip install --upgrade pip || true
	$(PY) -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

verify-md5:
	bash scripts/verify_md5.sh

audit:
	$(RUN) notebooks/01_audit.ipynb

splits:
	$(RUN) notebooks/02_cleaning_splits.ipynb

# "clean" = Task 2 (cleaning + splits), as named in the team guide
clean: splits

baselines:
	$(RUN) notebooks/03_baselines.ipynb

mlp:
	$(RUN) notebooks/04_mlp.ipynb

eval:
	$(RUN) notebooks/05_evaluation.ipynb

leak:
	$(RUN) notebooks/06_leakage_experiment.ipynb

test:
	$(PY) -m pytest -q tests

screenshots:
	$(PY) scripts/make_screenshots.py
