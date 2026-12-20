"""Anomaly scores, calibration and decisions.

Scorers
  mse                  mean squared reconstruction error (V1 / predict.py)
  log1p_norm_residual  Phase 2 scorer. Each feature's squared residual is divided
                       by that feature's mean benign training error, then log1p-
                       compressed and averaged:
                           score = mean_j log1p( r_j^2 / (s_j + eps) )
                       Uses no attack labels.

Hybrid (optional classifier in the bundle)
  A federated MLP gives an attack probability. Each component is mapped to its
  benign-validation percentile and the flow keeps the larger one:
      hybrid = max(pct_AE(score), pct_MLP(prob))
  The threshold on `hybrid` is its (1 - FPR) quantile on benign validation rows.

Calibration
  The score is mapped to its percentile among benign validation scores
  (empirical CDF). This is monotone, 1-D and label-free, which follows the Phase 2
  finding that supervised combiners fit on Thursday attacks failed on Friday.
  0.99 means "higher than 99% of normal validation traffic". It is not the
  probability of an attack.
"""
from __future__ import annotations

import numpy as np


def residuals(model, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    out = np.empty_like(X, dtype=np.float32)
    if hasattr(model, "forward_np"):  # numpy backend (deployment)
        for i in range(0, len(X), batch_size):
            xb = np.asarray(X[i:i + batch_size], np.float32)
            out[i:i + batch_size] = model.forward_np(xb) - xb
        return out
    import torch

    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.tensor(X[i:i + batch_size])  # copy: parquet arrays can be read-only
            out[i:i + batch_size] = (model(xb) - xb).numpy()
    return out


def classifier_probs(model, X: np.ndarray, batch_size: int = 65536) -> np.ndarray:
    out = np.empty(len(X), dtype=np.float64)
    if hasattr(model, "forward_np"):
        for i in range(0, len(X), batch_size):
            out[i:i + batch_size] = model.forward_np(X[i:i + batch_size]).reshape(-1)
        return out
    import torch

    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            out[i:i + batch_size] = model(torch.tensor(X[i:i + batch_size])).numpy()
    return out


def score_from_residuals(res: np.ndarray, scorer: str, residual_scale: np.ndarray | None = None,
                         eps: float = 0.01) -> np.ndarray:
    sq = res.astype(np.float64) ** 2
    if scorer == "mse":
        return sq.mean(axis=1)
    if scorer == "log1p_norm_residual":
        if residual_scale is None:
            raise ValueError("log1p_norm_residual needs residual_scale.npy")
        return np.log1p(sq / (residual_scale + eps)).mean(axis=1)
    raise ValueError(f"Unknown scorer {scorer!r}")


def fit_residual_scale(res_benign: np.ndarray) -> np.ndarray:
    """Per-feature mean squared residual on benign training rows."""
    return (res_benign.astype(np.float64) ** 2).mean(axis=0)


class Calibrator:
    def __init__(self, benign_scores: np.ndarray):
        self.ref = np.sort(np.asarray(benign_scores, dtype=np.float64))

    def percentile(self, scores: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.ref, scores, side="right") / len(self.ref)

    def threshold_at_fpr(self, fpr: float) -> float:
        return float(np.quantile(self.ref, 1.0 - fpr))
