"""Central configuration: paths, seeds and every data decision in one place.

Change a decision here, then re-run the notebooks from the first one it affects
(see README.md, "Run order"). Every notebook prints the values it used.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
RAW_ZIP = DATA_RAW / "MachineLearningCSV.zip"      # official archive (preferred)
RAW_MD5 = DATA_RAW / "MachineLearningCSV.md5"
RAW_DIR = DATA_RAW / "MachineLearningCVE"          # extracted CSVs (fallback)
INTERIM = ROOT / "data" / "interim"                # parquet cache of the raw concat
PROCESSED = ROOT / "data" / "processed"            # cleaned splits + arrays (gitignored)
ARTIFACTS = ROOT / "artifacts"                     # fitted pipeline, models, scores (gitignored)
MANIFESTS = ROOT / "manifests"                     # split manifest (committed)
FIGURES = ROOT / "reports" / "figures"
RESULTS = ROOT / "reports" / "results"
TABLES = ROOT / "reports" / "tables"

for _p in (INTERIM, PROCESSED, ARTIFACTS, MANIFESTS, FIGURES, RESULTS, TABLES):
    _p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Data files (order matters: it defines the global row ids in the manifest)
# --------------------------------------------------------------------------
FILES = [
    ("Monday-WorkingHours.pcap_ISCX.csv", "Mon"),
    ("Tuesday-WorkingHours.pcap_ISCX.csv", "Tue"),
    ("Wednesday-workingHours.pcap_ISCX.csv", "Wed"),
    ("Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv", "Thu-AM"),
    ("Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv", "Thu-PM"),
    ("Friday-WorkingHours-Morning.pcap_ISCX.csv", "Fri-AM"),
    ("Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv", "Fri-PM-PortScan"),
    ("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv", "Fri-PM-DDoS"),
]
DAY_ORDER = [d for _, d in FILES]
LABEL_COL = "Label"          # original label (after stripping the column name)
LABEL_ORIG = "label_orig"    # repaired original label, kept for per-attack analysis
TARGET = "y"                 # binary target: BENIGN = 0, any attack = 1
META_COLS = ["day", "file_id", "row_in_file"]

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
SEED = 42                    # splits, subsampling, sklearn models
MLP_SEEDS = [0, 1, 2]        # final MLP configuration is run with each seed
# CPU threads for PyTorch: default = physical cores (logical CPUs / 2); override with DLC_N_THREADS
N_THREADS = int(os.environ.get("DLC_N_THREADS", max(1, (os.cpu_count() or 2) // 2)))

# Reduced copy of the data for machines with little RAM (1.0 = full data).
# Set with the environment variable DLC_SAMPLE_FRAC, e.g. DLC_SAMPLE_FRAC=0.3.
SAMPLE_FRAC = float(os.environ.get("DLC_SAMPLE_FRAC", "1.0"))

# --------------------------------------------------------------------------
# Task 1: audit options
# --------------------------------------------------------------------------
# Re-read the CSVs as float64 once to check whether float32 creates extra duplicates.
CHECK_FLOAT64_DUPLICATES = True

# --------------------------------------------------------------------------
# Task 2: data decisions (YOU justify them in notes/decisions.md)
# --------------------------------------------------------------------------
USE_DEST_PORT = False              # keep "Destination Port" as a feature?
CONFLICT_POLICY = "drop_all"       # "drop_all" | "keep_one" (majority label)
NEGATIVE_POLICY = "flag_and_clip"  # "flag_and_clip" | "clip"
STRATIFY_BY = "label_orig"         # "label_orig" (also stratifies y) | "y"
SPLIT_RATIOS = (0.70, 0.15, 0.15)  # train / validation / test

# --------------------------------------------------------------------------
# Task 3: baselines
# --------------------------------------------------------------------------
TUNE_SUBSAMPLE = 300_000           # stratified subsample of TRAIN used for tuning
# scikit-learn >= 1.10 replaced C by alpha = 1 / C (C is deprecated); the table also shows C.
LR_GRID = {"alpha": [100.0, 10.0, 1.0, 0.1, 0.01, 0.001]}   # = C in {0.01, ..., 1000}
HGB_GRID = {
    "learning_rate": [0.05, 0.1, 0.2],
    "max_leaf_nodes": [31, 127],
    "max_iter": [200, 500],
}
# Fixed for every HGB fit. With l2_regularization=0 the first full run diverged: raw scores
# reached ~2.9e5 and validation PR-AUC fell from 0.9999 to 0.9966 after ~250 trees (see
# reports/results/hgb_l2_diagnosis.txt, scripts/hgb_stability_check.py). l2 > 0 bounds the
# Newton leaf values -G / (H + l2) when the hessians H of confidently classified flows -> 0.
HGB_FIXED = {"l2_regularization": 1.0}

# --------------------------------------------------------------------------
# Task 4: MLP
# --------------------------------------------------------------------------
MLP_CONFIG = {
    "hidden": (128, 64),     # two hidden layers
    "dropout": 0.2,
    "lr": 1e-3,              # Adam learning rate
    "weight_decay": 1e-5,    # Adam weight decay (L2)
    "batch_size": 2048,
    "max_epochs": 40,
    "patience": 5,           # early stopping on validation PR-AUC
    "min_delta": 1e-5,       # smallest PR-AUC gain that counts as improvement
    "pos_weight": "neg_over_pos",   # "neg_over_pos" | "sqrt_neg_over_pos" | "none"
    "device": "cpu",
}

# --------------------------------------------------------------------------
# Task 5: evaluation
# --------------------------------------------------------------------------
THRESHOLD_RULE = "max_f1"    # "max_f1" | "recall_at_fpr"  (chosen on VALIDATION)
MAX_FPR = 0.01               # used only by "recall_at_fpr"
RARE_LABELS = ["Heartbleed", "Web Attack - Sql Injection", "Infiltration"]
FLOWS_PER_DAY = 1_000_000    # SOC volume for the false-alarms-per-day conversion

# --------------------------------------------------------------------------
# Task 6: leakage experiment
# --------------------------------------------------------------------------
NAIVE_MODELS = ["hgb"]  # models trained on the naive pipeline (add "mlp" for the MLP as well)


def decisions() -> dict:
    """All settings that change the data or the evaluation, for printing/logging."""
    return {
        "SAMPLE_FRAC": SAMPLE_FRAC,
        "USE_DEST_PORT": USE_DEST_PORT,
        "CONFLICT_POLICY": CONFLICT_POLICY,
        "NEGATIVE_POLICY": NEGATIVE_POLICY,
        "STRATIFY_BY": STRATIFY_BY,
        "SPLIT_RATIOS": SPLIT_RATIOS,
        "SEED": SEED,
        "MLP_SEEDS": MLP_SEEDS,
        "TUNE_SUBSAMPLE": TUNE_SUBSAMPLE,
        "THRESHOLD_RULE": THRESHOLD_RULE,
        "MAX_FPR": MAX_FPR,
    }
