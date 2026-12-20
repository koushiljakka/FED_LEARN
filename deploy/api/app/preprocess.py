"""Input validation and feature transformation.

Follows predict.py: bad rows (missing, non-numeric or infinite) are kept in the
output as not_scored rather than failing the whole batch.

preproc.joblib can be any of these:
  * a fitted sklearn transformer / Pipeline (feature names from feature_names_in_)
  * a dict holding one under "scaler" / "preprocessor" / "pipeline" / "transformer",
    with feature names under "features" / "feature_names" / "columns"
The feature list in bundle.json wins if it is given.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

_TRANSFORMER_KEYS = ("scaler", "preprocessor", "pipeline", "transformer")
_FEATURE_KEYS = ("features", "feature_names", "feature_cols", "columns")


@dataclass
class Prepared:
    X: np.ndarray          # transformed rows that can be scored
    valid_mask: np.ndarray  # one bool per input row
    missing_columns: list[str]


class Preprocessor:
    def __init__(self, transformer, features: list[str], pre_transform: str = "none",
                 clip: float | None = None):
        self.transformer = transformer
        self.features = list(features)
        self.pre_transform = pre_transform
        self.clip = clip

    @classmethod
    def load(cls, path: str | Path, features: list[str] | None = None,
             pre_transform: str = "none", clip: float | None = None) -> "Preprocessor":
        obj = joblib.load(path)
        transformer, found = obj, None
        if isinstance(obj, dict):
            transformer = next((obj[k] for k in _TRANSFORMER_KEYS if k in obj), None)
            found = next((list(obj[k]) for k in _FEATURE_KEYS if k in obj), None)
            if transformer is None:
                raise ValueError(f"preproc.joblib dict has no transformer key; keys={list(obj)}")
        if found is None and hasattr(transformer, "feature_names_in_"):
            found = [str(c) for c in transformer.feature_names_in_]
        features = features or found
        if not features:
            raise ValueError("Feature list not found; set 'features' in bundle.json")
        return cls(transformer, features, pre_transform, clip)

    @staticmethod
    def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
        # CIC-IDS2017 CSV headers have leading spaces (" Flow Duration")
        return df.rename(columns=lambda c: str(c).strip())

    def prepare(self, df: pd.DataFrame) -> Prepared:
        df = self.normalise_columns(df)
        missing = [f for f in self.features if f not in df.columns]
        if missing:
            return Prepared(np.empty((0, len(self.features))), np.zeros(len(df), bool), missing)
        feats = df[self.features].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
        valid = np.isfinite(feats).all(axis=1)
        X = feats[valid]
        if self.pre_transform == "signed_log1p":
            X = np.sign(X) * np.log1p(np.abs(X))
        if len(X):
            if hasattr(self.transformer, "feature_names_in_"):
                X = self.transformer.transform(pd.DataFrame(X, columns=self.features))
            else:
                X = self.transformer.transform(X)
            if self.clip is not None:  # Preprocess.py clips scaled values to [-5, 5]
                X = np.clip(X, -self.clip, self.clip)
        return Prepared(np.asarray(X, dtype=np.float32), valid, [])
