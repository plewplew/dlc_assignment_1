"""Why HGB uses l2_regularization=1.0: train/validation only, the test split is not loaded.

Fits the selected configuration with l2 = 0 and l2 = 1 on the full training split and prints the
validation PR-AUC every 50 trees and the largest absolute raw score.
Run after notebook 02:  .venv/bin/python scripts/hgb_stability_check.py
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from src import config as C  # noqa: E402
from src.metrics import pr_auc  # noqa: E402
from src.store import load_split  # noqa: E402

tr, va = load_split("train"), load_split("val")
for l2 in (0.0, 1.0):
    t0 = time.time()
    m = HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=31, max_iter=500,
                                       l2_regularization=l2, early_stopping=False,
                                       random_state=C.SEED).fit(tr["X"], tr["y"])
    curve = [round(pr_auc(va["y"], p[:, 1]), 6)
             for i, p in enumerate(m.staged_predict_proba(va["X"])) if (i + 1) % 50 == 0]
    print(f"l2_regularization={l2}: fit {time.time() - t0:.0f} s | validation PR-AUC after 50, 100, ..., 500 trees: "
          f"{curve} | max |raw score| = {float(np.abs(m.decision_function(va['X'])).max()):.1f}")
