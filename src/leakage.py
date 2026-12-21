"""Task 6: a deliberately NAIVE pipeline, used only to measure leakage.

Differences from the clean pipeline (everything else is identical):
  1. no deduplication and no handling of conflicting duplicates,
  2. the preprocessing (imputer, scaler, ...) is fitted on ALL rows,
  3. the raw rows are split at random (70/15/15, same seed), not stratified.
The same feature columns as the clean pipeline are used, so that only the
three leakage routes above differ.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C
from .audit import row_hashes
from .cleaning import repair_labels


def naive_frame(raw: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Raw rows with a label, same feature columns as the clean data. No dedup."""
    df = raw.loc[raw[C.LABEL_COL].notna(), feats + [C.LABEL_COL]].copy()
    df[C.LABEL_ORIG] = repair_labels(df.pop(C.LABEL_COL))
    df[C.TARGET] = (df[C.LABEL_ORIG] != "BENIGN").astype(np.int8)
    return df.reset_index(drop=True)


def naive_split(n_rows: int, ratios=C.SPLIT_RATIOS, seed: int = C.SEED) -> dict[str, np.ndarray]:
    """Plain random split of the raw rows (no stratification, no dedup)."""
    idx = np.arange(n_rows)
    rest = ratios[1] + ratios[2]
    train, temp = train_test_split(idx, test_size=rest, random_state=seed, shuffle=True)
    val, test = train_test_split(temp, test_size=ratios[2] / rest, random_state=seed, shuffle=True)
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


def copy_counts(df: pd.DataFrame, feats: list[str], splits: dict) -> pd.DataFrame:
    """How many val/test rows have an exact copy in the naive training split."""
    h_x = row_hashes(df, feats)                        # feature vector only
    h_xy = row_hashes(df, feats + [C.LABEL_ORIG])      # feature vector + label
    train_x = set(h_x[splits["train"]].tolist())
    train_xy = set(h_xy[splits["train"]].tolist())
    rows = []
    for name in ("val", "test"):
        ix = splits[name]
        in_x = np.fromiter((h in train_x for h in h_x[ix]), bool, len(ix))
        in_xy = np.fromiter((h in train_xy for h in h_xy[ix]), bool, len(ix))
        rows.append({
            "split": name, "rows": len(ix),
            "exact copy (features+label) in train": int(in_xy.sum()),
            "%": round(100 * in_xy.mean(), 2),
            "same feature vector in train": int(in_x.sum()),
            "% ": round(100 * in_x.mean(), 2),
        })
    return pd.DataFrame(rows)


def seen_mask(df: pd.DataFrame, feats: list[str], splits: dict, part: str = "test") -> np.ndarray:
    """True for rows of `part` whose exact row (features+label) also occurs in naive train."""
    h_xy = row_hashes(df, feats + [C.LABEL_ORIG])
    train_xy = set(h_xy[splits["train"]].tolist())
    return np.fromiter((h in train_xy for h in h_xy[splits[part]]), bool, len(splits[part]))
