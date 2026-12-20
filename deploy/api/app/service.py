"""Loads a frozen model bundle and scores DataFrames."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import drift
from .npnet import NumpyNet
from .preprocess import Preprocessor
from .scoring import Calibrator, classifier_probs, residuals, score_from_residuals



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
        self.model = self._load_net(b.get("model_npz"), b.get("model_file", "model.pt"),
                                    "autoencoder", b.get("activations"))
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
        clf = b.get("classifier")
        self.classifier = (self._load_net(clf.get("npz"), clf["file"], "classifier")
                           if clf else None)
        self.clf_calibrator = (Calibrator(np.load(self.dir / clf["calibration_file"]))
                               if clf else None)
        if self.classifier is not None and self.calibrator is None:
            raise ValueError("hybrid bundle needs the autoencoder calibration_file too")
        self.threshold = float(b["threshold"])
        self.design_fpr = float(b.get("operating_point", {}).get("target_fpr", 0.05))
        ref = b.get("drift_reference_file")
        self.drift_ref = json.loads((self.dir / ref).read_text()) if ref else None

    def _load_net(self, npz: str | None, pt: str, kind: str, activations: dict | None = None):
        """Prefer the torch-free .npz export; fall back to the .pt checkpoint (needs torch)."""
        if npz and (self.dir / npz).exists():
            return NumpyNet.load(self.dir / npz)
        from .model import load_autoencoder, load_classifier  # imports torch

        if kind == "autoencoder":
            return load_autoencoder(self.dir / pt, activations)
        return load_classifier(self.dir / pt)

    # ------------------------------------------------------------------ info
    def info(self) -> dict:
        keep = ("name", "version", "scorer", "threshold", "operating_point", "metrics",
                "training", "notes")
        out = {k: self.bundle[k] for k in keep if k in self.bundle}
        out.update(n_features=len(self.pre.features), layer_sizes=self.model.sizes,
                   calibrated=self.calibrator is not None,
                   mode="hybrid" if self.classifier is not None else "autoencoder",
                   drift_monitoring=self.drift_ref is not None)
        return out

    # --------------------------------------------------------------- scoring
    def _ae_scores(self, X: np.ndarray) -> np.ndarray:
        res = residuals(self.model, X)
        return score_from_residuals(res, self.scorer, self.residual_scale, self.eps)

    def decide(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """All per-row outputs for already-preprocessed rows; 'decision_score' is compared
        with the threshold (AE score in autoencoder mode, max-percentile in hybrid mode)."""
        out = {"anomaly_score": self._ae_scores(X)}
        if self.calibrator is not None:
            out["benign_percentile"] = self.calibrator.percentile(out["anomaly_score"])
        if self.classifier is None:
            out["decision_score"] = out["anomaly_score"]
            return out
        prob = classifier_probs(self.classifier, X)
        out["attack_probability"] = prob
        out["attack_percentile"] = self.clf_calibrator.percentile(prob)
        out["decision_score"] = np.maximum(out["benign_percentile"], out["attack_percentile"])
        return out

    def score_frame(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        prep = self.pre.prepare(df)
        if prep.missing_columns:
            raise ValueError(f"Missing {len(prep.missing_columns)} required feature column(s): "
                             f"{prep.missing_columns[:10]}")
        n, ok = len(df), prep.valid_mask
        parts = self.decide(prep.X) if len(prep.X) else {}
        out = pd.DataFrame(index=range(n))
        for col in ("anomaly_score", "benign_percentile", "attack_probability", "attack_percentile"):
            if col in parts or (len(prep.X) == 0 and col == "anomaly_score"):
                full = np.full(n, np.nan)
                if col in parts:
                    full[ok] = parts[col]
                out[col] = full
        flag = np.zeros(n, bool)
        if parts:
            flag[ok] = parts["decision_score"] >= self.threshold
        pred = np.where(flag, "suspicious", "likely_benign").astype(object)
        pred[~ok] = "not_scored"
        out["prediction"] = pred
        if self.classifier is not None and parts:
            ae_hit = np.zeros(n, bool)
            clf_hit = np.zeros(n, bool)
            ae_hit[ok] = parts["benign_percentile"] >= self.threshold
            clf_hit[ok] = parts["attack_percentile"] >= self.threshold
            by = np.full(n, "", dtype=object)
            by[flag & ae_hit & clf_hit] = "both"
            by[flag & ae_hit & ~clf_hit] = "autoencoder"
            by[flag & ~ae_hit & clf_hit] = "classifier"
            out["detected_by"] = by
        n_scored = int(ok.sum())
        n_flag = int(flag.sum())
        summary = {"rows": n, "scored": n_scored, "not_scored": n - n_scored,
                   "suspicious": n_flag,
                   "flag_rate": round(n_flag / n_scored, 5) if n_scored else 0.0,
                   "threshold": self.threshold, "scorer": self.scorer,
                   "mode": "hybrid" if self.classifier is not None else "autoencoder"}
        return out, summary

    def drift_frame(self, df: pd.DataFrame) -> dict:
        if self.drift_ref is None:
            raise ValueError("No drift reference in this bundle")
        prep = self.pre.prepare(df)
        if prep.missing_columns:
            raise ValueError(f"Missing feature columns: {prep.missing_columns[:10]}")
        if not len(prep.X):
            raise ValueError("No valid rows to check")
        flags = self.decide(prep.X)["decision_score"] >= self.threshold
        return drift.drift_report(self.drift_ref, prep.X, self.pre.features,
                                  float(flags.mean()), self.design_fpr)
