"""Freeze a trained model into a deployable bundle (artifacts/).

Uses BENIGN rows only to fit the scorer, calibration, threshold and drift
reference. If validation attack labels exist, they're used only to *report*
metrics in the model card, never to pick the threshold.

Example (PowerShell, from FED LEARN\\deploy\\api):

  python tools/fit_artifacts.py `
      --model ..\\..\\results_grouped\\ae_federated_iid.pt `
      --preproc ..\\..\\data\\processed_grouped\\preproc.joblib `
      --train ..\\..\\data\\processed_grouped\\train.parquet `
      --val ..\\..\\data\\processed_grouped\\val.parquet `
      --scorer log1p_norm_residual --target-fpr 0.01 --name fedavg-iid-v2

Outputs go in artifacts/: model.pt, preproc.joblib, residual_scale.npy,
calib_scores.npy, drift_ref.json and bundle.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import drift  # noqa: E402
from app.model import load_autoencoder, load_classifier  # noqa: E402
from app.npnet import from_torch  # noqa: E402
from app.preprocess import Preprocessor  # noqa: E402
from app.scoring import (Calibrator, classifier_probs, fit_residual_scale,  # noqa: E402
                         residuals, score_from_residuals)

LABEL_CANDIDATES = ("Label", "label", "y", "is_attack", "attack", "target")


def find_label(df: pd.DataFrame) -> str | None:
    cols = {c.strip(): c for c in df.columns}
    return next((cols[c] for c in LABEL_CANDIDATES if c in cols), None)


def attack_mask(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return series.to_numpy().astype(float) > 0.5
    return ~series.astype(str).str.strip().str.upper().eq("BENIGN").to_numpy()


def looks_scaled(X: np.ndarray) -> bool:
    mu, sd = np.abs(X.mean(axis=0)), X.std(axis=0)
    return bool(np.mean((mu < 0.5) & (sd > 0.2) & (sd < 3.0)) > 0.8)


def select_half(X: np.ndarray) -> np.ndarray:
    """Same row-hash split as hybrid/hybrid_fl.py: True = val_select (not used to train the MLP)."""
    h = pd.util.hash_pandas_object(pd.DataFrame(np.round(X, 5)), index=False).to_numpy()
    return h % 2 == 1


def load_split(path: Path, pre: Preprocessor, scaled: str, sample: int, seed: int,
               only_select_half: bool = False):
    df = pre.normalise_columns(pd.read_parquet(path))
    label = find_label(df)
    y = attack_mask(df[label]) if label else np.zeros(len(df), bool)
    missing = [f for f in pre.features if f not in df.columns]
    if missing:
        raise SystemExit(f"{path.name}: missing feature columns {missing[:5]}")
    X = df[pre.features].to_numpy(np.float64)
    if only_select_half:
        keep = select_half(df[pre.features].to_numpy(np.float32))
        X, y = X[keep], y[keep]
    if sample and len(X) > sample:
        idx = np.random.default_rng(seed).choice(len(X), sample, replace=False)
        X, y = X[idx], y[idx]
    is_scaled = looks_scaled(X[~y]) if scaled == "auto" else scaled == "yes"
    if not is_scaled:
        prep = pre.prepare(pd.DataFrame(X, columns=pre.features))
        X, y = prep.X, y[prep.valid_mask]
    ok = np.isfinite(X).all(axis=1)
    return X[ok].astype(np.float32), y[ok], is_scaled, label


def pr_auc(y: np.ndarray, s: np.ndarray) -> float:
    order = np.argsort(-s)
    y = y[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    return float(np.sum(precision * y) / max(y.sum(), 1))  # average precision


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--preproc", required=True, type=Path)
    ap.add_argument("--train", required=True, type=Path, help="parquet with benign training rows")
    ap.add_argument("--val", required=True, type=Path, help="validation parquet (benign rows used)")
    ap.add_argument("--scorer", choices=["mse", "log1p_norm_residual"], default="log1p_norm_residual")
    ap.add_argument("--eps", type=float, default=0.01)
    ap.add_argument("--target-fpr", type=float, default=0.01)
    ap.add_argument("--already-scaled", choices=["auto", "yes", "no"], default="auto")
    ap.add_argument("--hidden-act", default="relu")
    ap.add_argument("--bottleneck-act", default="relu")
    ap.add_argument("--output-act", default="none")
    ap.add_argument("--pre-transform", default="none", choices=["none", "signed_log1p"])
    ap.add_argument("--clip", type=float, default=None,
                    help="clip scaled features to [-c, c] (FED LEARN Preprocess.py uses 5)")
    ap.add_argument("--sample", type=int, default=300_000, help="max rows per split (0 = all)")
    ap.add_argument("--classifier", type=Path, default=None,
                    help="FedAvg MLP from hybrid/hybrid_fl.py -> hybrid bundle. Calibration then uses "
                         "only the val_select half, which the MLP never trained on.")
    ap.add_argument("--name", default="fedavg-iid")
    ap.add_argument("--version", default="v2.0")
    ap.add_argument("--training-note", default="")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    acts = {"hidden": a.hidden_act, "bottleneck": a.bottleneck_act, "output": a.output_act}
    model = load_autoencoder(a.model, acts)
    pre = Preprocessor.load(a.preproc, pre_transform=a.pre_transform, clip=a.clip)
    print(f"model layers {model.sizes}; {len(pre.features)} features")

    Xtr, ytr, tr_scaled, _ = load_split(a.train, pre, a.already_scaled, a.sample, a.seed)
    Xtr = Xtr[~ytr]
    Xva, yva, va_scaled, va_label = load_split(a.val, pre, a.already_scaled, a.sample, a.seed + 1,
                                               only_select_half=a.classifier is not None)
    print(f"train benign {len(Xtr):,} (pre-scaled={tr_scaled}); val {len(Xva):,} "
          f"(benign {int((~yva).sum()):,}, attack {int(yva.sum()):,}, label col={va_label})")

    a.out.mkdir(parents=True, exist_ok=True)
    scale = None
    if a.scorer == "log1p_norm_residual":
        scale = fit_residual_scale(residuals(model, Xtr))
        np.save(a.out / "residual_scale.npy", scale)

    s_val = score_from_residuals(residuals(model, Xva), a.scorer, scale, a.eps)
    benign_val = s_val[~yva]
    grid = np.linspace(0, 1, 20001)
    cal_ref = np.quantile(benign_val, grid)
    np.save(a.out / "calib_scores.npy", cal_ref)
    clf_block = None
    if a.classifier is None:
        threshold = Calibrator(benign_val).threshold_at_fpr(a.target_fpr)
    else:
        clf = load_classifier(a.classifier)
        prob = classifier_probs(clf, Xva)
        clf_ref = np.quantile(prob[~yva], grid)
        np.save(a.out / "clf_calib.npy", clf_ref)
        shutil.copy2(a.classifier, a.out / "classifier.pt")
        s_val = np.maximum(Calibrator(cal_ref).percentile(s_val), Calibrator(clf_ref).percentile(prob))
        benign_val = s_val[~yva]
        threshold = Calibrator(benign_val).threshold_at_fpr(a.target_fpr)
        from_torch(clf).save(a.out / "classifier.npz")
        clf_block = {"file": "classifier.pt", "npz": "classifier.npz", "calibration_file": "clf_calib.npy",
                     "layer_sizes": clf.sizes, "source": a.classifier.name,
                     "note": "FedAvg MLP trained on the val_fit half; calibrated on val_select benign"}

    metrics = {"val_benign_fpr": float((benign_val >= threshold).mean())}
    if yva.any():
        flag = s_val >= threshold
        tp, fp = int((flag & yva).sum()), int((flag & ~yva).sum())
        rec = tp / int(yva.sum())
        prec = tp / max(tp + fp, 1)
        metrics.update(val_recall=round(rec, 4), val_precision=round(prec, 4),
                       val_f1=round(2 * prec * rec / max(prec + rec, 1e-12), 4),
                       val_pr_auc=round(pr_auc(yva, s_val), 4))
    print("validation:", metrics)

    ref = drift.fit_reference(Xtr, pre.features)
    (a.out / "drift_ref.json").write_text(json.dumps(ref))
    shutil.copy2(a.model, a.out / "model.pt")
    from_torch(model).save(a.out / "model.npz")
    shutil.copy2(a.preproc, a.out / "preproc.joblib")

    bundle = {
        "name": a.name, "version": a.version,
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "model_file": "model.pt", "model_npz": "model.npz", "preproc_file": "preproc.joblib",
        "features": pre.features, "pre_transform": a.pre_transform, "clip": a.clip,
        "activations": acts,
        "scorer": a.scorer, "eps": a.eps,
        "residual_scale_file": "residual_scale.npy" if scale is not None else None,
        "calibration_file": "calib_scores.npy",
        "classifier": clf_block,
        "threshold": threshold,
        "operating_point": {"name": f"benign_val_fpr_{a.target_fpr:g}", "target_fpr": a.target_fpr},
        "drift_reference_file": "drift_ref.json",
        "metrics": metrics,
        "training": {"source_model": a.model.name, "note": a.training_note},
        "notes": ("anomaly_score: autoencoder score (not a probability). benign_percentile: share "
                  "of benign validation traffic with a lower autoencoder score. In hybrid mode, "
                  "attack_probability comes from the federated MLP and a flow is flagged when "
                  "max(benign_percentile, attack_percentile) >= threshold. Threshold picked from "
                  "benign validation rows only."),
    }
    (a.out / "bundle.json").write_text(json.dumps(bundle, indent=2))
    print(f"threshold {threshold:.6f} -> wrote {a.out}")


if __name__ == "__main__":
    main()
