"""Task 3: logistic regression and gradient-boosted trees, tuned on VALIDATION PR-AUC."""
from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from . import config as C
from .metrics import pr_auc


def make_lr(seed: int = C.SEED, **params) -> LogisticRegression:
    """Logistic regression; class_weight='balanced' re-weights the minority class.

    params: hyperparameters from the search, e.g. {"alpha": 10.0}: the L2 penalty
    strength. scikit-learn >= 1.10 uses alpha = 1 / C (the classic C is deprecated).
    """
    return LogisticRegression(class_weight="balanced", max_iter=2000, tol=1e-4,
                              random_state=seed, **params)


def make_hgb(seed: int = C.SEED, **params) -> HistGradientBoostingClassifier:
    """Histogram gradient boosting. Internal early stopping is off: the number of
    trees (max_iter) is a hyperparameter chosen on our own validation set.
    C.HGB_FIXED (l2_regularization=1.0) is applied to every fit for numerical stability."""
    return HistGradientBoostingClassifier(early_stopping=False, random_state=seed,
                                          **{**C.HGB_FIXED, **params})


def grid(spec: dict) -> list[dict]:
    keys = list(spec)
    return [dict(zip(keys, vals)) for vals in itertools.product(*spec.values())]


def stratified_subsample(strat: np.ndarray, n: int, seed: int = C.SEED) -> np.ndarray:
    """Positional indices of a stratified subsample of size n (or everything)."""
    if n >= len(strat):
        return np.arange(len(strat))
    keep, _ = train_test_split(np.arange(len(strat)), train_size=n, stratify=strat,
                               random_state=seed)
    return np.sort(keep)


def positive_scores(model):
    return lambda X: model.predict_proba(X)[:, 1]


def search(name: str, make_fn, candidates: list[dict], X_fit, y_fit, X_val, y_val) -> pd.DataFrame:
    """Fit every candidate on (X_fit, y_fit); score PR-AUC on validation."""
    rows = []
    for params in candidates:
        model = make_fn(**params)
        t0 = time.perf_counter()
        model.fit(X_fit, y_fit)
        fit_s = time.perf_counter() - t0
        score = pr_auc(y_val, positive_scores(model)(X_val))
        rows.append({**params, "val_pr_auc": score, "fit_seconds": round(fit_s, 1)})
        shown = ", ".join(f"{k}={v}" for k, v in params.items())
        print(f"[{name}] {shown:<55} val PR-AUC = {score:.6f}  ({fit_s:.1f} s)")
    return pd.DataFrame(rows)
