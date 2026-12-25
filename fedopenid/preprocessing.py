"""Frozen median-imputation + standardisation fitted on designated training rows only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class Preprocessor:
    def __init__(self, features, imputer=None, mean=None, scale=None):
        self.features = list(features)
        self.imputer = None if imputer is None else np.asarray(imputer, dtype=float)
        self.mean = None if mean is None else np.asarray(mean, dtype=float)
        self.scale = None if scale is None else np.asarray(scale, dtype=float)
        self._sk = None

    def fit(self, frame: pd.DataFrame):
        x = frame[self.features]
        if len(x) == 0:
            raise ValueError("Cannot fit preprocessing on zero rows")
        empty = x.isna().all()
        if empty.any():
            raise ValueError(f"All-missing features in preprocessing rows: {list(empty[empty].index)}")
        imp = SimpleImputer(strategy="median"); sc = StandardScaler()
        sc.fit(imp.fit_transform(x))
        self.imputer, self.mean, self.scale = imp.statistics_.copy(), sc.mean_.copy(), sc.scale_.copy()
        self._sk = (imp, sc)
        if not (np.isfinite(self.imputer).all() and np.isfinite(self.mean).all() and np.isfinite(self.scale).all()):
            raise FloatingPointError("Non-finite preprocessing statistics")
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """Training-time transform (sklearn objects, identical to the historical code)."""
        if self._sk is None:
            return self.transform_numpy(frame)
        imp, sc = self._sk
        return sc.transform(imp.transform(frame[self.features]))

    def transform_numpy(self, frame: pd.DataFrame) -> np.ndarray:
        """Inference-time transform from stored statistics; never refits."""
        missing = [f for f in self.features if f not in frame.columns]
        if missing:
            raise ValueError(f"Missing features for inference: {missing}")
        raw = frame[self.features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        raw = np.where(np.isinf(raw), np.nan, raw)
        raw = np.where(np.isnan(raw), self.imputer, raw)
        out = raw - self.mean
        out /= self.scale
        return out

    def state(self):
        return dict(imputer=self.imputer, mean=self.mean, scale=self.scale)
