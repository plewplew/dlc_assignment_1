# DLC Assignment 1: Leakage-free data preparation and MLP intrusion detection (CIC-IDS2017)

Binary detector (BENIGN = 0, any attack = 1) on CIC-IDS2017 `MachineLearningCSV`, built without
information leakage, compared with logistic regression and gradient boosting, plus a deliberately
leaky pipeline that measures how much leakage inflates results.

## Contents

| Path | What |
|---|---|
| `notebooks/01_audit.ipynb` ... `06_leakage_experiment.ipynb` | Tasks 1-6, executed top to bottom with outputs |
| `src/` | All logic: `config.py` (paths, seeds, **every decision**), `data_io`, `audit`, `cleaning`, `splits`, `preprocess`, `models_baseline`, `mlp`, `metrics`, `leakage`, `plots`, `store`, `nb` |
| `manifests/split_manifest.csv.gz` + `_meta.json` | Split manifest: `(file_id, row_in_file, split)` for every kept row + per-split fingerprints |
| `reports/results/` | Every number the notebooks produced (`summary.json`, CSV tables, `test_access_log.txt`) |
| `reports/figures/`, `reports/tables/` | Figures (PNG) and LaTeX tables made by the notebooks |
| `reports/screenshots/` | Appendix A screenshots (code + output + execution counter), `index.md` lists captions |
| `reports/report.tex` | IEEE (IEEEtran) report skeleton wired to the figures/tables/screenshots; prose = TODO |
| `notes/decisions.md` | Table of all decisions with evidence pointers; reasons to be written by the team |
| `notes/answers_template.md` | All task questions with "where to look"; answers to be written by the team |
| `reports/ai_use_log.md` | AI-use log for Appendix B |
| `tests/test_pipeline.py` | Zero overlap, scaler fitted on train only, manifest rebuild, unit tests |

## Setup

```bash
cd dlc-a1
python3 -m venv .venv            # or: uv venv --python 3.12 .venv
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
# exact environment of the submitted run: requirements-lock.txt
# screenshots only (optional): .venv/bin/pip install playwright   (uses an installed Chrome/Chromium)
```

## Data

Path: **`data/raw/`** (git-ignored; never commit or upload the dataset).

* **Official (preferred):** download `MachineLearningCSV.zip` and `MachineLearningCSV.md5` from the
  CIC-IDS2017 page (folder `CIC-IDS-2017/CSVs`; the site asks for a registration form), put both in
  `data/raw/` and run `make verify-md5`. If the zip exists, the code reads it directly.
* **Used for the submitted run:** the official page needed a registration form, so the eight
  `MachineLearningCVE` CSVs were taken from the public Hugging Face mirror `c01dsnap/CIC-IDS2017`
  (`bash scripts/download_data_mirror.sh`, checked against `scripts/mirror_sha256.txt`) into
  `data/raw/MachineLearningCVE/`. The MD5 of every CSV is in `reports/results/raw_file_md5.csv`;
  `make verify-md5` prints the per-CSV MD5 inside the official zip so the two can be compared.
  Row counts match the published ones (2,830,743 rows, 78 features + Label).
* No data reduction: `SAMPLE_FRAC = 1.0`. With little RAM use e.g. `DLC_SAMPLE_FRAC=0.3 make all`
  (every notebook then prints a warning; state it in the report).

## Run order and commands

```bash
make all            # = audit splits baselines mlp eval leak test
# or one step at a time, in this order:
make audit          # 01  Task 1  data audit
make splits         # 02  Task 2  cleaning, splits, overlap proof, manifest, preprocessing
make baselines      # 03  Task 3  logistic regression + gradient boosting (validation tuning)
make mlp            # 04  Task 4  MLP, 3 seeds
make eval           # 05  Task 5  test set, opened once
make leak           # 06  Task 6  naive (leaky) pipeline
make test           # pytest
make screenshots    # Appendix A PNGs from the executed notebooks
```

Notebooks 03-06 only read what 02 wrote (`data/processed/`, `artifacts/preprocess_pipeline.joblib`).
After changing a decision in `src/config.py`, re-run from the notebook listed in
`notes/decisions.md`. Notebook 05 logs every test-set access in
`reports/results/test_access_log.txt` (append-only; entries with `SAMPLE_FRAC=0.05` come from a 5%
smoke test of the code before the full run).

## Seeds

| What | Seed |
|---|---|
| Python `random`, NumPy, PyTorch (`src/seed.py`, called first in every notebook) | `SEED = 42` |
| Split, tuning subsample, scikit-learn models (`random_state` passed explicitly) | `SEED = 42` |
| MLP final configuration (init, dropout, batch order) | `MLP_SEEDS = [0, 1, 2]` |

`torch.use_deterministic_algorithms(True)` is set; CPU only.

## Hardware and measured run time (submitted run)

AMD Ryzen 7 7745HX (8 cores / 16 threads), 31 GB RAM, Linux 7.0, Python 3.12.3, PyTorch 2.16 CPU
build (8 threads, no GPU used). Peak RAM about 8 GB (notebook 06).

| Step | Notebook | Measured time |
|---|---|---|
| audit | 01 | 49 s (+ about 15 s on the very first run, when the CSVs are parsed and cached) |
| splits | 02 | 70 s |
| baselines | 03 | 219 s |
| mlp | 04 | about 280 s (3 seeds: 96 + 69 + 107 s of training) |
| eval | 05 | 12 s |
| leak | 06 | 75 s |
| **total** | | about 12 min (+ 8 s pytest) |

## Decisions in the submitted run (`src/config.py`)

`USE_DEST_PORT=False`, `CONFLICT_POLICY="drop_all"`, `NEGATIVE_POLICY="flag_and_clip"`,
`STRATIFY_BY="label_orig"`, split 70/15/15, `TUNE_SUBSAMPLE=300000`, HGB `l2_regularization=1.0`
fixed (see `reports/results/hgb_l2_diagnosis.txt`), MLP `(128, 64)`, dropout 0.2, Adam lr 1e-3,
weight decay 1e-5, batch 2048, patience 5, `pos_weight = n_neg / n_pos`,
`THRESHOLD_RULE="max_f1"` on validation, naive pipeline trained with gradient boosting.

## Leakage safeguards in the code

* Column removal (identical columns, optional Destination Port) happens before deduplication,
  deduplication and conflict handling before the split (`src/cleaning.py`).
* Every fitted preprocessing step (imputer, negative-value flags, constant-feature removal,
  scaler) is inside one scikit-learn `Pipeline` that is fitted on the training split only
  (`src/preprocess.py`); the test `test_scaler_fitted_on_train_only` checks it.
* Zero overlap of feature-vector hashes between splits is asserted in notebook 02 and in pytest.
* Hyperparameters, early stopping and thresholds use the validation split only; the test split is
  first loaded in notebook 05 and scored once per model through `TestSetGuard`.

## Live changes for the defence (each takes one line in `src/config.py`)

| Change | Setting | Re-run |
|---|---|---|
| Keep Destination Port | `USE_DEST_PORT = True` | 02 -> 06 |
| Keep one label for conflicting duplicates | `CONFLICT_POLICY = "keep_one"` | 02 -> 06 |
| Clip only, no flag columns | `NEGATIVE_POLICY = "clip"` | 02 -> 06 |
| Different `pos_weight` / dropout / layers | `MLP_CONFIG[...]` | 04, 05 |
| Threshold rule | `THRESHOLD_RULE = "recall_at_fpr"` | 05 |
| MLP in the leakage experiment too | `NAIVE_MODELS = ["hgb", "mlp"]` | 06 |

## Still to do by the team (not generated)

Audit conclusions (`CONCLUSIONS` dict in notebook 01, then re-run 01), reasons in
`notes/decisions.md`, answers in `notes/answers_template.md`, the report prose in
`reports/report.tex`, Appendix B, `TEAM.md`, and committing your own work under your own Git
identities.
