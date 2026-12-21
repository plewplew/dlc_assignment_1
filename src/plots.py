"""Figures for the notebooks and the report (axes labelled, with units)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 9,
})
BENIGN_C, ATTACK_C = "#4C72B0", "#C44E52"


def _save(fig, path: Path | None):
    if path is not None:
        fig.savefig(path)
    return fig


def label_distribution_per_day(share: pd.DataFrame, path: Path | None = None):
    """Benign vs attack flows per capture session (log scale)."""
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    x = np.arange(len(share))
    ax.bar(x - 0.2, share["benign"], 0.4, label="BENIGN", color=BENIGN_C)
    ax.bar(x + 0.2, share["attacks"].clip(lower=0.8), 0.4, label="attack", color=ATTACK_C)
    ax.set_yscale("log")
    ax.set_xticks(x, share.index.astype(str), rotation=20, ha="right")
    ax.set_xlabel("Capture session (CSV file)")
    ax.set_ylabel("Number of flows (log scale)")
    ax.set_title("Flows per capture session and class")
    ax.legend()
    return _save(fig, path)


def label_counts(counts: pd.Series, path: Path | None = None, title="Flows per label"):
    counts = counts.sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    colors = [BENIGN_C if k == "BENIGN" else ATTACK_C for k in counts.index]
    ax.barh(counts.index.astype(str), counts.values, color=colors)
    ax.set_xscale("log")
    ax.set_xlabel("Number of flows (log scale)")
    ax.set_ylabel("Label")
    ax.set_title(title)
    for i, v in enumerate(counts.values):
        ax.text(v * 1.1, i, f"{v:,}", va="center", fontsize=7)
    return _save(fig, path)


def learning_curves(histories: dict, path: Path | None = None):
    """Train/validation loss and validation PR-AUC per epoch, one line per seed."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for seed, h in histories.items():
        l1, = axes[0].plot(h["epoch"], h["train_loss"], "-", label=f"train, seed {seed}")
        axes[0].plot(h["epoch"], h["val_loss"], "--", color=l1.get_color(),
                     label=f"validation, seed {seed}")
        axes[1].plot(h["epoch"], h["val_pr_auc"], "-o", ms=3, color=l1.get_color(),
                     label=f"seed {seed}")
        best = h["val_pr_auc"].idxmax()
        axes[1].plot(h.loc[best, "epoch"], h.loc[best, "val_pr_auc"], "*", ms=11,
                     color=l1.get_color())
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted BCE loss (dimensionless)")
    axes[0].set_title("Training and validation loss")
    axes[0].legend(fontsize=7)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation PR-AUC (dimensionless)")
    axes[1].set_title("Validation PR-AUC (star = kept checkpoint)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, path)


def confusion(cm: np.ndarray, title: str, path: Path | None = None):
    fig, ax = plt.subplots(figsize=(4, 3.4))
    im = ax.imshow(cm, cmap="Blues", norm=plt.matplotlib.colors.LogNorm(vmin=1, vmax=cm.max()))
    names = ["BENIGN (0)", "attack (1)"]
    ax.set_xticks([0, 1], names)
    ax.set_yticks([0, 1], names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.grid(False)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center",
                color="white" if v > cm.max() / 10 else "black")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Number of test flows (log scale)")
    return _save(fig, path)


def pr_curves(curves: dict, path: Path | None = None, title="Precision-recall curves (test set)"):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for name, (y, s) in curves.items():
        p, r, _ = precision_recall_curve(y, s)
        for ax in axes:
            ax.plot(r, p, label=name)
    axes[0].set_title(title)
    axes[1].set_title("Zoom on the top-right corner")
    axes[1].set_xlim(0.9, 1.001)
    axes[1].set_ylim(0.9, 1.001)
    for ax in axes:
        ax.set_xlabel("Recall (fraction of attacks detected)")
        ax.set_ylabel("Precision (fraction of alarms that are attacks)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, path)


def per_label_recall_bars(tab: pd.DataFrame, title: str, path: Path | None = None):
    t = tab.drop(index="BENIGN", errors="ignore").sort_values("recall")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh(t.index.astype(str), t["recall"], color=ATTACK_C)
    for i, (r, txt) in enumerate(zip(t["recall"], t["detected / total"])):
        ax.text(min(r, 1.0) + 0.01, i, txt, va="center", fontsize=7)
    ax.set_xlim(0, 1.25)
    ax.set_xlabel("Recall on the test set (fraction detected)")
    ax.set_ylabel("Attack label")
    ax.set_title(title)
    return _save(fig, path)
