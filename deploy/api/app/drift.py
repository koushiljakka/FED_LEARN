"""Feature drift and alert-rate monitoring.

PSI (population stability index) compares an incoming batch with the training
reference, per feature, using quantile bins fitted on benign training data:

    PSI = sum_b (p_b - q_b) * ln(p_b / q_b)

where q_b is the reference share and p_b the batch share in bin b.
Usual reading: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 major shift.

The alert-rate check compares the batch flag rate with the design FPR. A big
jump on traffic that should be mostly benign is the symptom seen on Friday.
"""
from __future__ import annotations

import numpy as np

N_BINS = 10
_EPS = 1e-4


def fit_reference(X: np.ndarray, features: list[str], n_bins: int = N_BINS) -> dict:
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    ref = {}
    for j, name in enumerate(features):
        edges = np.unique(np.quantile(X[:, j], qs))
        counts = np.bincount(np.searchsorted(edges, X[:, j], side="right"),
                             minlength=len(edges) + 1)
        ref[name] = {"edges": edges.tolist(), "shares": (counts / counts.sum()).tolist()}
    return ref


def psi(reference: dict, X: np.ndarray, features: list[str]) -> dict[str, float]:
    out = {}
    for j, name in enumerate(features):
        if name not in reference:
            continue
        edges = np.asarray(reference[name]["edges"])
        q = np.asarray(reference[name]["shares"]) + _EPS
        counts = np.bincount(np.searchsorted(edges, X[:, j], side="right"),
                             minlength=len(edges) + 1)
        p = counts / max(counts.sum(), 1) + _EPS
        out[name] = float(np.sum((p - q) * np.log(p / q)))
    return out


def drift_report(reference: dict, X: np.ndarray, features: list[str], flag_rate: float,
                 design_fpr: float, top_k: int = 10) -> dict:
    values = psi(reference, X, features)
    ranked = sorted(values.items(), key=lambda kv: kv[1], reverse=True)
    n_major = sum(v > 0.25 for v in values.values())
    n_moderate = sum(0.1 < v <= 0.25 for v in values.values())
    if n_major:
        status = "major_drift"
    elif n_moderate:
        status = "moderate_drift"
    else:
        status = "stable"
    return {
        "rows": int(len(X)),
        "status": status,
        "features_major": n_major,
        "features_moderate": n_moderate,
        "top_drifted": [{"feature": k, "psi": round(v, 4)} for k, v in ranked[:top_k]],
        "flag_rate": round(flag_rate, 5),
        "design_fpr": design_fpr,
        "alert_rate_ratio": round(flag_rate / design_fpr, 3) if design_fpr else None,
    }
