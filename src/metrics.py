"""Tasks 3-6: metrics, threshold choice on validation, timing and the test-set guard."""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)

from . import config as C


def pr_auc(y, scores) -> float:
    """PR-AUC, computed as average precision (step-wise area under the PR curve)."""
    return float(average_precision_score(y, scores))


# --------------------------------------------------------------------------
# Threshold: chosen on VALIDATION, applied unchanged to TEST
# --------------------------------------------------------------------------
def choose_threshold(y_val, s_val, rule: str = C.THRESHOLD_RULE,
                     max_fpr: float = C.MAX_FPR) -> tuple[float, dict]:
    """Return (threshold, validation statistics at that threshold).

    max_f1         threshold that maximises F1 on validation
    recall_at_fpr  highest recall on validation with FPR <= max_fpr
    """
    y_val = np.asarray(y_val)
    s_val = np.asarray(s_val)
    if rule == "max_f1":
        p, r, t = precision_recall_curve(y_val, s_val)
        p, r = p[:-1], r[:-1]                      # last point has no threshold
        f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
        i = int(np.argmax(f1))
        thr = float(t[i])
    elif rule == "recall_at_fpr":
        fpr, tpr, t = roc_curve(y_val, s_val)
        ok = np.flatnonzero((fpr <= max_fpr) & np.isfinite(t))
        i = int(ok[np.argmax(tpr[ok])])            # first index = highest threshold among ties
        thr = float(t[i])
    else:
        raise ValueError(rule)
    stats = binary_metrics(y_val, s_val, thr)
    return thr, {f"val_{k}": v for k, v in stats.items()
                 if k in ("f1", "precision", "recall", "fpr")}


def binary_metrics(y, scores, thr: float) -> dict:
    y = np.asarray(y).astype(int)
    scores = np.asarray(scores)
    pred = (scores >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "pr_auc": pr_auc(y, scores),
        "roc_auc": float(roc_auc_score(y, scores)),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
        "accuracy": float((tp + tn) / len(y)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "threshold": float(thr),
    }


def per_label_recall(labels, y, pred, rare=C.RARE_LABELS) -> pd.DataFrame:
    """Detection rate per original label, with the number of test examples.

    For BENIGN the 'detected' column counts false alarms (benign flagged as attack).
    """
    df = pd.DataFrame({"label": np.asarray(labels), "y": np.asarray(y), "pred": np.asarray(pred)})
    out = df.groupby("label").agg(n_test=("y", "size"), flagged=("pred", "sum"))
    out["detected / total"] = out["flagged"].astype(str) + " / " + out["n_test"].astype(str)
    out["recall"] = (out["flagged"] / out["n_test"]).round(4)
    out.loc["BENIGN", "recall"] = np.nan
    out["note"] = ""
    out.loc["BENIGN", "note"] = "flagged = false alarms"
    for lab in rare:
        if lab in out.index:
            out.loc[lab, "note"] = "few examples: counts only, no conclusions"
    return out.sort_values("n_test", ascending=False)


# --------------------------------------------------------------------------
# Timing
# --------------------------------------------------------------------------
def inference_seconds_per_10k(predict_fn, X, n: int = 10_000, repeats: int = 5) -> float:
    """Median wall time of predict_fn on n rows (one warm-up call first)."""
    Xn = X[:n]
    predict_fn(Xn)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        predict_fn(Xn)
        times.append(time.perf_counter() - t0)
    return float(np.median(times)) * (10_000 / len(Xn))


# --------------------------------------------------------------------------
# Test-set guard
# --------------------------------------------------------------------------
class TestSetGuard:
    """Scores the test set at most once per model in a run, and logs every access.

    The log (reports/results/test_access_log.txt) is append-only, so it also
    shows how many times the evaluation notebook has been run in total.
    """

    __test__ = False  # not a pytest test class

    def __init__(self, X_test, log_path: Path = C.RESULTS / "test_access_log.txt"):
        self._X = X_test
        self.log_path = Path(log_path)
        self.used: set[str] = set()
        self.run_id = datetime.now().isoformat(timespec="seconds")

    def score(self, model_name: str, score_fn):
        if model_name in self.used:
            raise RuntimeError(f"test set already scored for '{model_name}' in this run")
        self.used.add(model_name)
        with open(self.log_path, "a") as fh:
            fh.write(f"{self.run_id}\tmodel={model_name}\tn_test={len(self._X)}"
                     f"\tSAMPLE_FRAC={C.SAMPLE_FRAC}\tTHRESHOLD_RULE={C.THRESHOLD_RULE}\n")
        return np.asarray(score_fn(self._X))
