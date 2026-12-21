"""Task 2 (part 2): stratified 70/15/15 split, overlap proof and split manifest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C
from .audit import row_hashes
from .cleaning import repair_labels

SPLITS = ("train", "val", "test")
MANIFEST_PATH = C.MANIFESTS / "split_manifest.csv.gz"
MANIFEST_META = C.MANIFESTS / "split_manifest_meta.json"


def strat_key(df: pd.DataFrame, by: str = C.STRATIFY_BY, min_rows: int = 7) -> np.ndarray:
    """Stratification key.

    by="label_orig" stratifies on the original label, which also stratifies the
    binary y and keeps every attack type in every split. A label with fewer
    than `min_rows` rows cannot be split 70/15/15 in two stratified steps, so
    such labels are pooled into a "_rare_attack" stratum, and if that pool is
    still too small, into the largest attack label (only happens with a
    reduced SAMPLE_FRAC; with the full data every label has >= 11 rows).
    """
    if by == "y":
        return df[C.TARGET].to_numpy()
    key = df[C.LABEL_ORIG].astype(str).to_numpy(dtype=object)
    counts = pd.Series(key).value_counts()
    small = counts.index[counts < min_rows]
    key = np.where(np.isin(key, small), "_rare_attack", key)
    if 0 < (key == "_rare_attack").sum() < min_rows:
        attacks = counts.drop(index=["BENIGN", *small], errors="ignore")
        key = np.where(key == "_rare_attack", attacks.idxmax(), key)
    return key


def three_way_split(df: pd.DataFrame, ratios=C.SPLIT_RATIOS, seed: int = C.SEED,
                    by: str = C.STRATIFY_BY) -> dict[str, np.ndarray]:
    """Two-step stratified split -> positional indices per split."""
    assert abs(sum(ratios) - 1.0) < 1e-9
    strat = strat_key(df, by)
    idx = np.arange(len(df))
    rest = ratios[1] + ratios[2]
    train, temp = train_test_split(idx, test_size=rest, stratify=strat, random_state=seed)
    val, test = train_test_split(temp, test_size=ratios[2] / rest, stratify=strat[temp],
                                 random_state=seed)
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


# --------------------------------------------------------------------------
# Overlap proof
# --------------------------------------------------------------------------
def split_hashes(df: pd.DataFrame, feats: list[str], splits: dict) -> dict[str, np.ndarray]:
    """One 64-bit hash per feature vector (label excluded), per split."""
    h = row_hashes(df, feats)
    return {name: h[ix] for name, ix in splits.items()}


def overlap_table(hashes: dict[str, np.ndarray]) -> pd.DataFrame:
    sets = {k: set(v.tolist()) for k, v in hashes.items()}
    rows = []
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        rows.append({"pair": f"{a} / {b}", "shared feature-vector hashes": len(sets[a] & sets[b])})
    for k, v in hashes.items():
        rows.append({"pair": f"{k} (within split)",
                     "shared feature-vector hashes": int(len(v) - len(sets[k]))})
    return pd.DataFrame(rows)


def digest(h: np.ndarray) -> str:
    """Order-independent fingerprint of a split: sha256 of its sorted hashes."""
    return hashlib.sha256(np.sort(h.astype(np.uint64)).tobytes()).hexdigest()


# --------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------
def save_manifest(df: pd.DataFrame, splits: dict, hashes: dict, meta: dict,
                  path: Path = MANIFEST_PATH, meta_path: Path = MANIFEST_META) -> pd.DataFrame:
    """Write one row per kept raw row: (file, file_id, row_in_file, split)."""
    split_col = np.empty(len(df), dtype=object)
    for name, ix in splits.items():
        split_col[ix] = name
    man = pd.DataFrame({
        "file_id": df["file_id"].to_numpy(),
        "row_in_file": df["row_in_file"].to_numpy(),
        "split": split_col,
    }).sort_values(["file_id", "row_in_file"], kind="stable")
    man.to_csv(path, index=False, compression="gzip")
    meta = dict(meta)
    meta.update({
        "files": {i: f for i, (f, _) in enumerate(C.FILES)},
        "row_id": "row_in_file = 0-based data-row number inside the CSV (header excluded)",
        "counts": {k: int(len(v)) for k, v in splits.items()},
        "sha256_of_sorted_feature_hashes": {k: digest(v) for k, v in hashes.items()},
    })
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    return man


def load_manifest(path: Path = MANIFEST_PATH, meta_path: Path = MANIFEST_META):
    return pd.read_csv(path), json.loads(meta_path.read_text())


def rebuild_from_manifest(raw: pd.DataFrame, manifest: pd.DataFrame, meta: dict) -> dict:
    """Rebuild the three splits from the RAW data and the manifest only.

    Selects the listed raw rows, repairs labels and drops the columns recorded
    in the manifest metadata; then checks every split against its stored
    fingerprint. Returns {split: DataFrame}.
    """
    feats = meta["features"]
    sel = raw.merge(manifest, on=["file_id", "row_in_file"], how="inner", validate="one_to_one")
    sel[C.LABEL_ORIG] = repair_labels(sel[C.LABEL_COL])
    sel[C.TARGET] = (sel[C.LABEL_ORIG] != "BENIGN").astype(np.int8)
    out = {}
    for name in SPLITS:
        part = sel[sel["split"] == name].reset_index(drop=True)
        got = digest(row_hashes(part, feats))
        want = meta["sha256_of_sorted_feature_hashes"][name]
        assert got == want, f"{name}: rebuilt split does not match the manifest"
        out[name] = part[feats + [C.LABEL_ORIG, C.TARGET, *C.META_COLS]]
    return out


def split_label_counts(df: pd.DataFrame, splits: dict) -> pd.DataFrame:
    parts = {name: df[C.LABEL_ORIG].iloc[ix].value_counts() for name, ix in splits.items()}
    tab = pd.DataFrame(parts).fillna(0).astype(int)
    tab = tab.sort_values("train", ascending=False)
    tab.loc["TOTAL"] = tab.sum()
    tab.loc["  of which y=1 (attack)"] = [int(df[C.TARGET].iloc[ix].sum()) for ix in splits.values()]
    return tab
