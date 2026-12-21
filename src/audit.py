"""Task 1: descriptive audit of the raw data.

Nothing here looks at how a feature relates to the label: the audit only
counts problems. Choosing what to do about them is Task 2.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd

from . import config as C

NON_ASCII = re.compile(r"[^\x20-\x7e]")


# --------------------------------------------------------------------------
# Feature categories. Every CICFlowMeter feature is a count, a length, a
# duration, a rate, a flag counter or a window size: none can be negative.
# --------------------------------------------------------------------------
def feature_category(col: str) -> str:
    if "Init_Win_bytes" in col:
        return "window size"
    if "Header Length" in col:
        return "header length"
    if any(k in col for k in ("Duration", "IAT", "Active", "Idle")):
        return "duration / inter-arrival time"
    if col.endswith("/s") or "Rate" in col:
        return "rate"
    if "Port" in col:
        return "port number"
    if "Flag" in col:
        return "flag counter"
    return "count / length / size"


def row_hashes(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """64-bit hash of each row over `cols` (NaN hashes consistently)."""
    return pd.util.hash_pandas_object(df[cols], index=False).to_numpy()


# --------------------------------------------------------------------------
# Distributions
# --------------------------------------------------------------------------
def label_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Rows per day x label, with totals."""
    tab = pd.crosstab(df["day"], df[C.LABEL_COL].fillna("<missing>"),
                      margins=True, margins_name="Total")
    return tab


def attack_share_per_day(df: pd.DataFrame) -> pd.DataFrame:
    is_attack = df[C.LABEL_COL].ne("BENIGN") & df[C.LABEL_COL].notna()
    out = df.assign(attack=is_attack).groupby("day", observed=True)["attack"].agg(
        rows="size", attacks="sum")
    out["benign"] = out["rows"] - out["attacks"]
    out["attack_%"] = (100 * out["attacks"] / out["rows"]).round(2)
    return out[["rows", "benign", "attacks", "attack_%"]]


# --------------------------------------------------------------------------
# Duplicates
# --------------------------------------------------------------------------
def duplicate_tables(df: pd.DataFrame, feats: list[str], dup_mask: np.ndarray,
                     any_copy_mask: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Duplicate counts per label and per day.

    extra_copies  rows removed by keep-first deduplication
    rows_with_copy rows that have at least one identical row elsewhere
    """
    tmp = pd.DataFrame({
        "label": df[C.LABEL_COL].fillna("<missing>"),
        "day": df["day"],
        "extra_copies": dup_mask,
        "rows_with_copy": any_copy_mask,
    })
    per_label = tmp.groupby("label").agg(
        rows=("extra_copies", "size"),
        extra_copies=("extra_copies", "sum"),
        rows_with_copy=("rows_with_copy", "sum"),
    )
    per_label["extra_copies_%"] = (100 * per_label["extra_copies"] / per_label["rows"]).round(2)
    per_day = tmp.groupby("day", observed=True).agg(
        rows=("extra_copies", "size"),
        extra_copies=("extra_copies", "sum"),
        rows_with_copy=("rows_with_copy", "sum"),
    )
    per_day["extra_copies_%"] = (100 * per_day["extra_copies"] / per_day["rows"]).round(2)
    return per_label.sort_values("rows", ascending=False), per_day


def conflicting_groups(df: pd.DataFrame, h_feat: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """Groups of identical feature vectors that carry more than one label.

    Returns (label-pair table, boolean mask of rows inside a conflicting group).
    """
    tmp = pd.DataFrame({"h": h_feat, "label": df[C.LABEL_COL].fillna("<missing>").to_numpy()})
    n_labels = tmp.groupby("h")["label"].nunique()
    bad = n_labels.index[n_labels > 1]
    mask = tmp["h"].isin(bad).to_numpy()
    sets = (tmp[mask].groupby("h")["label"]
            .agg(lambda s: " | ".join(sorted(set(s)))))
    rows_per_group = tmp[mask].groupby("h").size()
    pairs = (pd.DataFrame({"labels": sets, "rows": rows_per_group})
             .groupby("labels").agg(groups=("rows", "size"), rows=("rows", "sum"))
             .sort_values("rows", ascending=False))
    return pairs, mask


# --------------------------------------------------------------------------
# Invalid values
# --------------------------------------------------------------------------
def nan_inf_negative(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Per column: NaN, +Inf, -Inf and finite negative values."""
    X = df[feats]
    arr = X.to_numpy()
    nan = np.isnan(arr).sum(axis=0)
    pinf = np.isposinf(arr).sum(axis=0)
    ninf = np.isneginf(arr).sum(axis=0)
    neg = ((arr < 0) & np.isfinite(arr)).sum(axis=0)
    out = pd.DataFrame({
        "category": [feature_category(c) for c in feats],
        "nan": nan, "pos_inf": pinf, "neg_inf": ninf, "negative": neg,
    }, index=pd.Index(feats, name="column"))
    return out


def per_day_counts(df: pd.DataFrame, cols: list[str], kind: str) -> pd.DataFrame:
    """Per-day count of NaN / Inf / negative values for the given columns."""
    X = df[cols].to_numpy()
    if kind == "nan":
        m = np.isnan(X)
    elif kind == "inf":
        m = np.isinf(X)
    elif kind == "negative":
        m = (X < 0) & np.isfinite(X)
    else:
        raise ValueError(kind)
    return (pd.DataFrame(m, columns=cols).assign(day=df["day"].reset_index(drop=True))
            .groupby("day", observed=True).sum())


# --------------------------------------------------------------------------
# Redundant columns
# --------------------------------------------------------------------------
def constant_columns(df: pd.DataFrame, feats: list[str]) -> list[str]:
    return [c for c in feats if df[c].nunique(dropna=False) <= 1]


def identical_column_groups(df: pd.DataFrame, feats: list[str]) -> list[list[str]]:
    """Groups of columns whose values are identical in every row.

    Constant columns are left out (they are trivially identical to each other
    and are reported separately).
    """
    const = set(constant_columns(df, feats))
    buckets: dict[str, list[str]] = {}
    for c in feats:
        if c in const:
            continue
        digest = hashlib.sha1(
            pd.util.hash_pandas_object(df[c], index=False).to_numpy().tobytes()
        ).hexdigest()
        buckets.setdefault(digest, []).append(c)
    groups = []
    for cols in buckets.values():
        if len(cols) < 2:
            continue
        # confirm with an exact comparison, not only the hash
        first = df[cols[0]].to_numpy()
        same = [c for c in cols if np.array_equal(first, df[c].to_numpy(), equal_nan=True)]
        if len(same) > 1:
            groups.append(same)
    return groups


# --------------------------------------------------------------------------
# Strings
# --------------------------------------------------------------------------
def label_encoding_problems(labels: pd.Series) -> pd.DataFrame:
    """Label strings with characters outside printable ASCII."""
    vc = labels.dropna().value_counts()
    rows = []
    for lab, n in vc.items():
        bad = NON_ASCII.findall(lab)
        if bad or lab != lab.strip():
            raw = lab.encode("latin-1")
            non_ascii_bytes = bytes(b for b in raw if b > 0x7E)
            try:
                as_utf8 = repr(raw.decode("utf-8"))
            except UnicodeDecodeError:
                as_utf8 = "(not valid UTF-8)"
            rows.append({
                "label as read (latin-1)": repr(lab),
                "rows": int(n),
                "non-ASCII bytes": non_ascii_bytes.hex(" "),
                "decoded as UTF-8": as_utf8,
            })
    return pd.DataFrame(rows)


def header_problems(info: dict) -> pd.DataFrame:
    """Raw column names with leading/trailing spaces or repeated names."""
    rows = []
    for fname, header in info["headers"].items():
        stripped = [h.strip() for h in header]
        rows.append({
            "file": fname,
            "columns": len(header),
            "names_with_spaces": sum(h != h.strip() for h in header),
            "repeated_names": len(stripped) - len(set(stripped)),
        })
    return pd.DataFrame(rows)
