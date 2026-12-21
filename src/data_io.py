"""Loading the eight CIC-IDS2017 MachineLearningCSV files.

* Reads from data/raw/MachineLearningCSV.zip if present (official archive),
  otherwise from the extracted folder data/raw/MachineLearningCVE/.
* Strips spaces from column names; the duplicated header "Fwd Header Length"
  becomes "Fwd Header Length" and "Fwd Header Length.1".
* Reads every numeric column as float32 (about 1 GB in RAM instead of 2.5 GB).
* Adds `day` (capture session), `file_id` and `row_in_file`; the last two
  identify every raw row and are what the split manifest stores.
* Label strings are decoded as latin-1, a lossless byte-to-character mapping,
  so broken bytes survive and can be audited and repaired later.
"""
from __future__ import annotations

import csv
import hashlib
import io
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


@contextmanager
def _open_csv(fname: str):
    """Yield a binary file handle for one CSV, from the zip or the folder."""
    if C.RAW_ZIP.exists():
        with zipfile.ZipFile(C.RAW_ZIP) as zf:
            member = next((m for m in zf.namelist() if Path(m).name == fname), None)
            if member is None:
                raise FileNotFoundError(f"{fname} not found inside {C.RAW_ZIP}")
            with zf.open(member) as fh:
                yield fh
    else:
        path = C.RAW_DIR / fname
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Put MachineLearningCSV.zip in {C.DATA_RAW} "
                f"(or the extracted CSVs in {C.RAW_DIR}). See README.md."
            )
        with open(path, "rb") as fh:
            yield fh


def data_source() -> str:
    return str(C.RAW_ZIP) if C.RAW_ZIP.exists() else str(C.RAW_DIR)


def file_md5s() -> pd.DataFrame:
    """MD5 of every CSV's bytes (provenance, also comparable across machines)."""
    rows = []
    for fname, day in C.FILES:
        h = hashlib.md5()
        n = 0
        with _open_csv(fname) as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
                n += len(chunk)
        rows.append({"file": fname, "day": day, "bytes": n, "md5": h.hexdigest()})
    return pd.DataFrame(rows)


def clean_column_names(raw_names: list[str]) -> list[str]:
    """Strip spaces; make repeated names unique the way pandas does (".1")."""
    seen: dict[str, int] = {}
    out = []
    for name in raw_names:
        n = name.strip()
        if n in seen:
            seen[n] += 1
            n = f"{n}.{seen[n]}"
        else:
            seen[n] = 0
        out.append(n)
    return out


def _read_one(fname: str, dtype) -> tuple[pd.DataFrame, list[str]]:
    with _open_csv(fname) as fh:
        data = fh.read()
    header = next(csv.reader(io.StringIO(data[:20000].decode("latin-1").splitlines()[0])))
    names = clean_column_names(header)
    dtypes = {n: dtype for n in names if n != C.LABEL_COL}
    dtypes[C.LABEL_COL] = "str"
    df = pd.read_csv(
        io.BytesIO(data),
        header=0,
        names=names,
        dtype=dtypes,
        encoding="latin-1",
        low_memory=False,
    )
    return df, header


def load_raw(dtype=np.float32, use_cache: bool = True, sample_frac: float | None = None):
    """Load and concatenate all eight files.

    Returns (df, info). `info` holds the raw header of every file (with its
    original spaces) and the row count per file.
    """
    sample_frac = C.SAMPLE_FRAC if sample_frac is None else sample_frac
    tag = np.dtype(dtype).name
    cache = C.INTERIM / f"raw_{tag}_frac{sample_frac:g}.parquet"
    info_cache = cache.with_suffix(".info.json")
    if use_cache and cache.exists() and info_cache.exists():
        df = pd.read_parquet(cache)
        df["day"] = pd.Categorical(df["day"], categories=C.DAY_ORDER, ordered=True)
        info = pd.read_json(info_cache, typ="series").to_dict()
        return df, info

    frames, headers, rows = [], {}, {}
    for file_id, (fname, day) in enumerate(C.FILES):
        df, header = _read_one(fname, dtype)
        headers[fname] = header
        rows[fname] = len(df)
        df["day"] = day
        df["file_id"] = np.int8(file_id)
        df["row_in_file"] = np.arange(len(df), dtype=np.int32)
        if sample_frac < 1.0:
            df = (
                df.groupby(C.LABEL_COL, group_keys=False, dropna=False)
                .sample(frac=sample_frac, random_state=C.SEED)
                .sort_values("row_in_file")
            )
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["day"] = pd.Categorical(df["day"], categories=C.DAY_ORDER, ordered=True)
    info = {"source": data_source(), "headers": headers, "rows_per_file": rows,
            "sample_frac": sample_frac, "dtype": tag}
    if use_cache:
        df.to_parquet(cache, index=False)
        pd.Series(info).to_json(info_cache)
    return df, info


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Every column except the label and our own bookkeeping columns."""
    skip = {C.LABEL_COL, C.LABEL_ORIG, C.TARGET, *C.META_COLS}
    return [c for c in df.columns if c not in skip]
