"""Task 2 (part 3): preprocessing pipeline, fitted on the TRAINING split only.

Step             learns from data?   what it learns (from TRAIN only)
---------------  -----------------   -----------------------------------------
inf_to_nan       no                  -
negatives        yes (flag mode)     which columns had negative values in train
impute_median    yes                 median of every column
drop_constant    yes                 which columns have zero variance
log1p            no                  -
scale            yes                 mean and standard deviation of every column
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from . import config as C

FLAG_SUFFIX = "__was_negative"


def inf_to_nan(X: pd.DataFrame) -> pd.DataFrame:
    """Stateless: +Inf / -Inf -> NaN so that the imputer treats them as missing."""
    return X.replace([np.inf, -np.inf], np.nan)


class NegativeHandler(TransformerMixin, BaseEstimator):
    """Handle negative values in features that cannot be negative.

    policy="clip"           x -> max(x, 0)
    policy="flag_and_clip"  same, plus a 0/1 column "<col>__was_negative" for
                            every column that had a negative value in TRAIN
                            (e.g. Init_Win_bytes_* = -1 means "not observed").
    NaN values are left untouched for the imputer.
    """

    def __init__(self, policy: str = "flag_and_clip"):
        self.policy = policy

    def fit(self, X: pd.DataFrame, y=None):
        if self.policy not in ("clip", "flag_and_clip"):
            raise ValueError(self.policy)
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.negatives_in_train_ = (X < 0).sum()
        self.flag_columns_ = (
            [c for c in X.columns if self.negatives_in_train_[c] > 0]
            if self.policy == "flag_and_clip" else []
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(X, columns=self.feature_names_in_)
        flags = pd.DataFrame(
            {f"{c}{FLAG_SUFFIX}": (X[c] < 0).astype(np.float32) for c in self.flag_columns_},
            index=X.index,
        )
        return pd.concat([X.clip(lower=0), flags], axis=1)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(
            list(self.feature_names_in_) + [f"{c}{FLAG_SUFFIX}" for c in self.flag_columns_],
            dtype=object,
        )


def build_pipeline(negative_policy: str = C.NEGATIVE_POLICY) -> Pipeline:
    return Pipeline([
        ("inf_to_nan", FunctionTransformer(inf_to_nan, feature_names_out="one-to-one")),
        ("negatives", NegativeHandler(negative_policy)),
        ("impute_median", SimpleImputer(strategy="median")),
        ("drop_constant", VarianceThreshold(threshold=0.0)),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ]).set_output(transform="pandas")


def to_array(frame: pd.DataFrame) -> np.ndarray:
    return np.ascontiguousarray(frame.to_numpy(dtype=np.float32))


def describe_fitted(pipe: Pipeline) -> pd.DataFrame:
    """What every fitted step learned, as a small table."""
    neg = pipe.named_steps["negatives"]
    imp = pipe.named_steps["impute_median"]
    vt = pipe.named_steps["drop_constant"]
    sc = pipe.named_steps["scale"]
    in_vt = imp.get_feature_names_out()
    removed = [c for c, keep in zip(in_vt, vt.get_support()) if not keep]
    rows = [
        ("inf_to_nan", "no", "-"),
        ("negatives", "yes" if neg.policy == "flag_and_clip" else "no",
         f"{len(neg.flag_columns_)} flag columns: {', '.join(neg.flag_columns_) or '-'}"),
        ("impute_median", "yes", f"{len(imp.statistics_)} medians"),
        ("drop_constant", "yes", f"removed {len(removed)} zero-variance columns: {', '.join(removed)}"),
        ("log1p", "no", "-"),
        ("scale", "yes", f"{len(sc.mean_)} means and standard deviations"),
    ]
    return pd.DataFrame(rows, columns=["step", "learns from train", "what was learned"])
