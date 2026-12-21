"""Tests: leakage guarantees on the real outputs + small unit tests.

Data-dependent tests are skipped until notebook 02 has been run.
Run with:  .venv/bin/python -m pytest -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src.audit import row_hashes  # noqa: E402
from src.cleaning import repair_labels  # noqa: E402
from src.metrics import TestSetGuard, binary_metrics, choose_threshold  # noqa: E402
from src.preprocess import NegativeHandler, build_pipeline  # noqa: E402
from src.splits import MANIFEST_META, MANIFEST_PATH, SPLITS, load_manifest, overlap_table  # noqa: E402

HAVE_SPLITS = all((C.PROCESSED / f"clean_{s}.parquet").exists() for s in SPLITS) and MANIFEST_META.exists()
needs_data = pytest.mark.skipif(not HAVE_SPLITS, reason="run notebooks/02_cleaning_splits.ipynb first")


# --------------------------------------------------------------------------
# Leakage guarantees on the produced splits
# --------------------------------------------------------------------------
@needs_data
def test_zero_overlap_between_splits():
    _, meta = load_manifest()
    feats = meta["features"]
    hashes = {s: row_hashes(pd.read_parquet(C.PROCESSED / f"clean_{s}.parquet"), feats) for s in SPLITS}
    table = overlap_table(hashes)
    assert table["shared feature-vector hashes"].sum() == 0, table


@needs_data
def test_scaler_fitted_on_train_only():
    import joblib

    pipe = joblib.load(C.ARTIFACTS / "preprocess_pipeline.joblib")
    train = pd.read_parquet(C.PROCESSED / "clean_train.parquet")
    val = pd.read_parquet(C.PROCESSED / "clean_val.parquet")
    feats = list(pipe.feature_names_in_)
    mean_train = pipe[:-1].transform(train[feats]).to_numpy(dtype=np.float64).mean(axis=0)
    mean_val = pipe[:-1].transform(val[feats]).to_numpy(dtype=np.float64).mean(axis=0)
    scaler_mean = pipe.named_steps["scale"].mean_
    assert np.allclose(scaler_mean, mean_train, rtol=1e-4, atol=1e-6)
    assert not np.allclose(scaler_mean, mean_val, rtol=1e-4, atol=1e-6)
    # the imputer medians are the TRAIN medians as well
    imp = pipe.named_steps["impute_median"]
    before_imp = pipe[:2].transform(train[feats])
    assert np.allclose(imp.statistics_, np.nanmedian(before_imp.to_numpy(dtype=np.float64), axis=0))


@needs_data
def test_manifest_rebuild_matches():
    from src.data_io import load_raw
    from src.splits import rebuild_from_manifest

    raw, _ = load_raw()
    man, meta = load_manifest()
    rebuilt = rebuild_from_manifest(raw, man, meta)  # asserts the per-split fingerprints
    for s in SPLITS:
        assert len(rebuilt[s]) == meta["counts"][s]
        stored = pd.read_parquet(C.PROCESSED / f"meta_{s}.parquet")
        assert len(stored) == len(rebuilt[s])


@needs_data
def test_manifest_file_is_complete():
    man = pd.read_csv(MANIFEST_PATH)
    assert set(man["split"]) == set(SPLITS)
    assert not man.duplicated(["file_id", "row_in_file"]).any()


# --------------------------------------------------------------------------
# Unit tests (no data needed)
# --------------------------------------------------------------------------
def test_repair_labels():
    s = pd.Series(["BENIGN", "Web Attack \u00ef\u00bf\u00bd Brute Force", "Web Attack \x96 XSS"])
    out = repair_labels(s).tolist()
    assert out == ["BENIGN", "Web Attack - Brute Force", "Web Attack - XSS"]


def test_negative_handler_learns_flags_from_fit_data_only():
    fit = pd.DataFrame({"a": [1.0, -1.0, 2.0], "b": [0.0, 1.0, 2.0]})
    other = pd.DataFrame({"a": [3.0, 4.0], "b": [-5.0, 1.0]})
    h = NegativeHandler("flag_and_clip").fit(fit)
    assert h.flag_columns_ == ["a"]                    # 'b' had no negatives in the fit data
    out = h.transform(other)
    assert list(out.columns) == ["a", "b", "a__was_negative"]
    assert (out[["a", "b"]] >= 0).all().all()          # clipped everywhere


def test_pipeline_output_is_finite():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.exponential(5, size=(200, 4)).astype(np.float32), columns=list("abcd"))
    X.loc[0, "a"] = np.inf
    X.loc[1, "b"] = np.nan
    X.loc[2, "c"] = -1
    X["const"] = 1.0
    out = build_pipeline().fit_transform(X)
    assert np.isfinite(out.to_numpy()).all()
    assert "const" not in out.columns


def test_threshold_rules():
    y = np.array([0, 0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9])
    thr, st = choose_threshold(y, s, "max_f1")
    assert thr == pytest.approx(0.7) and st["val_f1"] == pytest.approx(1.0)
    thr2, st2 = choose_threshold(y, s, "recall_at_fpr", max_fpr=0.0)
    assert st2["val_fpr"] == 0.0 and st2["val_recall"] == 1.0
    m = binary_metrics(y, s, thr)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 0, 4, 0)


def test_test_set_guard_blocks_second_access(tmp_path):
    guard = TestSetGuard(np.zeros((3, 2)), log_path=tmp_path / "log.txt")
    guard.score("m", lambda X: X.sum(axis=1))
    with pytest.raises(RuntimeError):
        guard.score("m", lambda X: X.sum(axis=1))
    assert (tmp_path / "log.txt").read_text().count("model=m") == 1
