"""Task 2 (part 1): cleaning steps that happen BEFORE the split.

None of these steps learns a statistic from the data that a model could use:
they remove structurally redundant columns, exact copies of rows and rows
whose label is contradictory, and repair label strings. Everything that is
estimated from data (imputation values, scaling, constant-feature removal)
lives in src/preprocess.py and is fitted on the training split only.

Mandatory order: columns -> duplicates -> (conflicts) -> split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .audit import identical_column_groups, row_hashes
from .data_io import feature_columns

DEST_PORT = "Destination Port"


def repair_labels(labels: pd.Series) -> pd.Series:
    """Replace every run of non-printable / non-ASCII characters by '-'.

    'Web Attack \\x96 Brute Force' -> 'Web Attack - Brute Force'
    """
    fixed = (labels.str.replace(r"[^\x20-\x7e]+", "-", regex=True)
             .str.replace(r"\s+", " ", regex=True)
             .str.strip())
    # The repair must not merge two different labels into one.
    assert fixed.nunique() == labels.nunique(), "label repair merged labels"
    return fixed


def columns_to_drop(df: pd.DataFrame, feats: list[str], use_dest_port: bool) -> pd.DataFrame:
    """Columns removed before deduplication, with the reason for each.

    Within a group of identical columns the first one (in file order) is kept.
    """
    rows = []
    for group in identical_column_groups(df, feats):
        keep = group[0]
        for col in group[1:]:
            rows.append({"column": col, "reason": f"identical to '{keep}'"})
    if not use_dest_port and DEST_PORT in feats:
        rows.append({"column": DEST_PORT,
                     "reason": "USE_DEST_PORT=False (testbed-specific port shortcut)"})
    return pd.DataFrame(rows, columns=["column", "reason"])


def duplicate_summary(df: pd.DataFrame, feats: list[str], label: str = C.LABEL_ORIG) -> dict:
    """Exact duplicates and conflicting duplicates for a given feature set."""
    exact = int(df.duplicated(subset=feats + [label]).sum())
    h = row_hashes(df, feats)
    tmp = pd.DataFrame({"h": h, "label": df[label].to_numpy()}).drop_duplicates()
    n_lab = tmp.groupby("h")["label"].size()
    conflict_groups = int((n_lab > 1).sum())
    conflict_rows_after_dedup = int(n_lab[n_lab > 1].sum())
    return {
        "features": len(feats),
        "rows": len(df),
        "exact_duplicates": exact,
        "rows_after_exact_dedup": len(df) - exact,
        "conflicting_groups": conflict_groups,
        "conflicting_rows_after_dedup": conflict_rows_after_dedup,
    }


def clean(raw: pd.DataFrame, use_dest_port: bool = C.USE_DEST_PORT,
          conflict_policy: str = C.CONFLICT_POLICY, verbose: bool = True):
    """Columns -> exact duplicates -> conflicting duplicates.

    Returns (clean_df, report). clean_df has the kept features, `label_orig`,
    the binary target `y` and the bookkeeping columns day/file_id/row_in_file.
    """
    if conflict_policy not in ("drop_all", "keep_one"):
        raise ValueError(conflict_policy)
    stages = [("raw rows", len(raw))]

    # 0. rows without a label are empty lines in the CSV
    df = raw[raw[C.LABEL_COL].notna()].copy()
    stages.append(("drop rows with missing label", len(df)))

    # 1. label repair (stateless, one-to-one) + binary target
    df[C.LABEL_ORIG] = repair_labels(df[C.LABEL_COL])
    df[C.TARGET] = (df[C.LABEL_ORIG] != "BENIGN").astype(np.int8)
    df = df.drop(columns=[C.LABEL_COL])

    # 2. COLUMNS FIRST: drop columns that duplicate another column (+ port)
    feats = feature_columns(df)
    dropped = columns_to_drop(df, feats, use_dest_port)
    df = df.drop(columns=dropped["column"].tolist())
    feats = feature_columns(df)

    # 3. EXACT DUPLICATES: same features and same label (day ignored)
    h_all = row_hashes(df, feats)
    pair_counts = (pd.DataFrame({"h": h_all, "label": df[C.LABEL_ORIG].to_numpy()})
                   .value_counts().rename("n").reset_index())
    exact = df.duplicated(subset=feats + [C.LABEL_ORIG], keep="first").to_numpy()
    df = df[~exact]
    h = h_all[~exact]
    stages.append(("drop exact duplicate rows", len(df)))

    # 4. CONFLICTING DUPLICATES: same features, different labels
    tmp = pd.DataFrame({"h": h, "label": df[C.LABEL_ORIG].to_numpy()})
    n_labels = tmp.groupby("h")["label"].transform("nunique").to_numpy()
    in_conflict = n_labels > 1
    if conflict_policy == "drop_all":
        keep = ~in_conflict
    else:  # keep_one: keep the label seen most often before deduplication
        majority = (pair_counts.sort_values(["h", "n", "label"], ascending=[True, False, True])
                    .drop_duplicates("h").set_index("h")["label"])
        is_majority = tmp["label"].to_numpy() == tmp["h"].map(majority).to_numpy()
        keep = ~in_conflict | is_majority
    conflict_rows = int(in_conflict.sum())
    conflict_groups = int(pd.Series(h[in_conflict]).nunique())
    df = df[keep]
    h = h[keep]
    stages.append((f"conflicting duplicates ({conflict_policy})", len(df)))

    # every remaining feature vector must be unique, otherwise splits could overlap
    assert not pd.Series(h).duplicated().any(), "duplicate feature vectors remain"

    df = df.reset_index(drop=True)
    stage_df = pd.DataFrame(stages, columns=["stage", "rows"])
    stage_df["removed"] = (-stage_df["rows"].diff()).fillna(0).astype(int)
    report = {
        "stages": stage_df,
        "dropped_columns": dropped,
        "features": feats,
        "conflict_groups": conflict_groups,
        "conflict_rows": conflict_rows,
    }
    if verbose:
        print(stage_df.to_string(index=False))
    return df, report


def label_counts_before_after(raw: pd.DataFrame, clean_df: pd.DataFrame) -> pd.DataFrame:
    before = repair_labels(raw[C.LABEL_COL].dropna()).value_counts().rename("raw")
    after = clean_df[C.LABEL_ORIG].value_counts().rename("clean")
    out = pd.concat([before, after], axis=1).fillna(0).astype(int)
    out["removed"] = out["raw"] - out["clean"]
    out["removed_%"] = (100 * out["removed"] / out["raw"]).round(2)
    return out.sort_values("raw", ascending=False)
