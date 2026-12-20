"""Cross-day check for the hybrid detector (capture split: Mon-Wed -> Thu -> Fri).

Does the federated classifier generalise to a later day, or did it only memorise
attack families it had seen?

  classifier training : Mon-Wed benign (capture train split) + Mon-Wed attacks
                        (FTP/SSH-Patator, DoS Hulk/GoldenEye/slowloris/Slowhttptest, Heartbleed),
                        rebuilt from the raw Tue/Wed CSVs with the capture preprocessor
  autoencoder         : results_capture/ae_federated_iid.pt (Mon-Wed benign only)
  threshold           : 1% FPR on Thursday BENIGN rows (label-free)
  test (once)         : Friday = Bot, PortScan, DDoS. None of these families exist Mon-Thu.

Attack rows whose (scaled, rounded) feature vector also appears on Thu/Fri are dropped,
so no identical flow is in both training and evaluation.

  python hybrid\\cross_day.py            # validation (Thursday) only
  python hybrid\\cross_day.py --final    # also score Friday once
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from hybrid_fl import (EPS, clf_scores, fedavg, load_ae, pct, report, residuals)

ROOT = Path(__file__).resolve().parent.parent
CAP = ROOT / "data" / "processed_capture"
RAW = ROOT / "data" / "raw"
ATTACK_DAYS = ["Tuesday-WorkingHours.pcap_ISCX.csv", "Wednesday-workingHours.pcap_ISCX.csv"]
OUT = ROOT / "results_hybrid" / "cross_day"


def load_split(name, sample=None, seed=0):
    df = pd.read_parquet(CAP / f"{name}.parquet")
    if sample and len(df) > sample:
        df = df.sample(sample, random_state=seed)
    y = df.pop("is_attack").to_numpy().astype(bool)
    k = df.pop("attack_type").astype(str).to_numpy()
    for c in [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]:
        df.pop(c)  # capture-source column, if present
    return df.to_numpy(np.float32), y, k


def row_hash(X):
    return pd.util.hash_pandas_object(pd.DataFrame(np.round(X, 5)), index=False).to_numpy()


def training_day_attacks(prep):
    feats, scaler = list(prep["features"]), prep["scaler"]
    frames = []
    for name in ATTACK_DAYS:
        df = pd.read_csv(RAW / name, low_memory=False)
        df.columns = [str(c).strip() for c in df.columns]
        lab = df["Label"].astype(str).str.strip().str.replace(r"[^\x00-\x7F]+", "-", regex=True)
        df = df.loc[lab.str.upper() != "BENIGN", feats].apply(pd.to_numeric, errors="coerce")
        df["attack_type"] = lab[lab.str.upper() != "BENIGN"].to_numpy()
        frames.append(df)
    df = pd.concat(frames, ignore_index=True).replace([np.inf, -np.inf], np.nan).dropna()
    df = df.drop_duplicates(subset=feats, ignore_index=True)
    x = df[feats].to_numpy(np.float64)
    x = np.sign(x) * np.log1p(np.abs(x))
    X = np.clip(scaler.transform(pd.DataFrame(x, columns=feats)), -5, 5).astype(np.float32)
    return X, df["attack_type"].to_numpy()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benign-sample", type=int, default=400_000)
    ap.add_argument("--clients", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--local-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--mu", type=float, default=0.0)
    ap.add_argument("--target-fpr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    OUT.mkdir(parents=True, exist_ok=True)

    prep = joblib.load(CAP / "preproc.joblib")
    ae = load_ae(ROOT / "results_capture" / "ae_federated_iid.pt")
    Xb, _, _ = load_split("train", sample=a.benign_sample, seed=a.seed)
    s2 = (residuals(ae, Xb[:300_000]) ** 2).mean(0)
    ae_score = lambda X: np.log1p(residuals(ae, X) ** 2 / (s2 + EPS)).mean(1)

    Xv, yv, kv = load_split("val")
    Xt, yt, kt = load_split("test")
    Xa, ka = training_day_attacks(prep)
    seen_later = set(row_hash(Xv)) | set(row_hash(Xt))
    keep = ~np.isin(row_hash(Xa), list(seen_later))
    print(f"Mon-Wed attack rows: {len(Xa):,}, dropped {int((~keep).sum()):,} that also occur Thu/Fri")
    Xa, ka = Xa[keep], ka[keep]
    fam_counts = {f: int((ka == f).sum()) for f in sorted(set(ka))}
    print("training attack families:", fam_counts)

    X = np.vstack([Xb, Xa])
    y = np.r_[np.zeros(len(Xb), bool), np.ones(len(Xa), bool)]
    cid = rng.integers(0, a.clients, len(y))
    parts = [np.flatnonzero(cid == c) for c in range(a.clients)]
    clf, history = fedavg(X, y, parts, a.rounds, a.local_epochs, a.lr, a.batch, a.seed, a.mu)

    av, cv = ae_score(Xv), clf_scores(clf, Xv)
    ae_ref, clf_ref = av[~yv], cv[~yv]
    hv = np.maximum(pct(av, ae_ref), pct(cv, clf_ref))
    q = 1 - a.target_fpr
    thr = {"ae": float(np.quantile(ae_ref, q)), "clf": float(np.quantile(clf_ref, q)),
           "hybrid": float(np.quantile(hv[~yv], q))}
    res = {"protocol": "train Mon-Wed (benign + Tue/Wed attacks), threshold Thu benign @1% FPR, test Fri once",
           "config": vars(a), "training_attack_families": fam_counts, "history": history,
           "thresholds": thr,
           "validation_thursday": [report("autoencoder", av, yv, kv, thr["ae"]),
                                   report("fedavg_mlp", cv, yv, kv, thr["clf"]),
                                   report("hybrid", hv, yv, kv, thr["hybrid"])]}
    if a.final:
        at, ct = ae_score(Xt), clf_scores(clf, Xt)
        ht = np.maximum(pct(at, ae_ref), pct(ct, clf_ref))
        res["test_friday"] = [report("autoencoder", at, yt, kt, thr["ae"]),
                              report("fedavg_mlp", ct, yt, kt, thr["clf"]),
                              report("hybrid", ht, yt, kt, thr["hybrid"])]
    import torch
    torch.save(clf.state_dict(), OUT / "clf_fedavg.pt")
    (OUT / "results.json").write_text(json.dumps(res, indent=2))
    for split in ("validation_thursday", "test_friday"):
        for r in res.get(split, []):
            print(f"[{split}] {r['scorer']:<12} PR-AUC {r['pr_auc']:.4f} F1 {r['f1']:.4f} R {r['recall']:.4f} "
                  f"FPR {r['fpr']:.4f} | " + " ".join(f"{k}:{v:.3f}" for k, v in r["per_attack_recall"].items()))


if __name__ == "__main__":
    main()
