"""Loads a frozen model bundle and scores DataFrames."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import drift
from .model import load_autoencoder
from .preprocess import Preprocessor
from .scoring import Calibrator, residuals, score_from_residuals



def default_artifacts_dir() -> Path:
    return Path(os.environ.get("FLNIDS_ARTIFACTS",
                               Path(__file__).resolve().parent.parent / "artifacts"))


class Detector:
    def __init__(self, artifacts_dir: str | Path | None = None):
        self.dir = Path(artifacts_dir) if artifacts_dir else default_artifacts_dir()
        bundle_path = self.dir / "bundle.json"
        if not bundle_path.exists():
            raise FileNotFoundError(f"{bundle_path} not found. Run tools/fit_artifacts.py first.")
        self.bundle = json.loads(bundle_path.read_text())
        b = self.bundle
        self.model = load_autoencoder(self.dir / b.get("model_file", "model.pt"), b.get("activations"))
        self.pre = Preprocessor.load(self.dir / b.get("preproc_file", "preproc.joblib"),
                                     b.get("features"), b.get("pre_transform", "none"),
                                     b.get("clip"))
        if self.model.sizes[0] != len(self.pre.features):
            raise ValueError(f"Model expects {self.model.sizes[0]} features, preprocessor has "
                             f"{len(self.pre.features)}")
        self.scorer = b.get("scorer", "mse")
        self.eps = float(b.get("eps", 0.01))
        rs = b.get("residual_scale_file")
        self.residual_scale = np.load(self.dir / rs) if rs else None
        cal = b.get("calibration_file")
        self.calibrator = Calibrator(np.load(self.dir / cal)) if cal else None
        self.threshold = float(b["threshold"])
        self.design_fpr = float(b.get("operating_point", {}).get("target_fpr", 0.05))
        ref = b.get("drift_reference_file")
        self.drift_ref = json.loads((self.dir / ref).read_text()) if ref else None

    # ------------------------------------------------------------------ info
    def info(self) -> dict:
        keep = ("name", "version", "scorer", "threshold", "operating_point", "metrics",
                "training", "notes")
        out = {k: self.bundle[k] for k in keep if k in self.bundle}
        out.update(n_features=len(self.pre.features), layer_sizes=self.model.sizes,
                   calibrated=self.calibrator is not None,
                   drift_monitoring=self.drift_ref is not None)
        return out

    # --------------------------------------------------------------- scoring
    def _scores(self, X: np.ndarray) -> np.ndarray:
        res = residuals(self.model, X)
        return score_from_residuals(res, self.scorer, self.residual_scale, self.eps)

    def score_frame(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        prep = self.pre.prepare(df)
        if prep.missing_columns:
            raise ValueError(f"Missing {len(prep.missing_columns)} required feature column(s): "
                             f"{prep.missing_columns[:10]}")
        n = len(df)
        scores = np.full(n, np.nan)
        scores[prep.valid_mask] = self._scores(prep.X) if len(prep.X) else []
        out = pd.DataFrame({"anomaly_score": scores})
        if self.calibrator is not None:
            pct = np.full(n, np.nan)
            pct[prep.valid_mask] = self.calibrator.percentile(scores[prep.valid_mask])
            out["benign_percentile"] = pct
        pred = np.where(scores >= self.threshold, "suspicious", "likely_benign").astype(object)
        pred[~prep.valid_mask] = "not_scored"
        out["prediction"] = pred
        n_scored = int(prep.valid_mask.sum())
        n_flag = int((pred == "suspicious").sum())
        summary = {"rows": n, "scored": n_scored, "not_scored": n - n_scored,
                   "suspicious": n_flag,
                   "flag_rate": round(n_flag / n_scored, 5) if n_scored else 0.0,
                   "threshold": self.threshold, "scorer": self.scorer}
        return out, summary

    def drift_frame(self, df: pd.DataFrame) -> dict:
        if self.drift_ref is None:
            raise ValueError("No drift reference in this bundle")
        prep = self.pre.prepare(df)
        if prep.missing_columns:
            raise ValueError(f"Missing feature columns: {prep.missing_columns[:10]}")
        if not len(prep.X):
            raise ValueError("No valid rows to check")
        flags = self._scores(prep.X) >= self.threshold
        return drift.drift_report(self.drift_ref, prep.X, self.pre.features,
                                  float(flags.mean()), self.design_fpr)
