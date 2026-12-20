"""Build a small synthetic bundle so the API, tests and CI run without real data.

Not a real model. Swap it for the real bundle made by fit_artifacts.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.model import Autoencoder, Classifier  # noqa: E402

N_FEATURES = 68
FEATURES = [f"feat_{i:02d}" for i in range(N_FEATURES)]


def synthetic(n: int, rng, attack_frac: float = 0.0):
    latent = rng.normal(size=(n, 8))
    mix = np.random.default_rng(0).normal(size=(8, N_FEATURES))
    X = latent @ mix + 0.1 * rng.normal(size=(n, N_FEATURES)) + 5.0
    y = np.zeros(n, bool)
    k = int(n * attack_frac)
    if k:
        X[:k] += rng.normal(0, 3.0, size=(k, N_FEATURES))  # off-manifold rows
        y[:k] = True
    return X, y


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=ROOT / "build" / "demo")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts")
    ap.add_argument("--with-classifier", action="store_true", help="build a hybrid bundle")
    a = ap.parse_args(argv)
    a.work.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    torch.manual_seed(42)

    Xtr, _ = synthetic(6000, rng)
    Xva, yva = synthetic(3000, rng, attack_frac=0.2)
    scaler = StandardScaler().fit(pd.DataFrame(Xtr, columns=FEATURES))
    joblib.dump({"scaler": scaler, "features": FEATURES}, a.work / "preproc.joblib")

    Ztr = torch.tensor(scaler.transform(pd.DataFrame(Xtr, columns=FEATURES)), dtype=torch.float32)
    model = Autoencoder([68, 64, 32, 16, 32, 64, 68])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(300):
        idx = torch.randint(0, len(Ztr), (512,))
        loss = ((model(Ztr[idx]) - Ztr[idx]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(model.state_dict(), a.work / "model.pt")

    pd.DataFrame(Xtr, columns=FEATURES).assign(Label="BENIGN").to_parquet(a.work / "train.parquet")
    pd.DataFrame(Xva, columns=FEATURES).assign(
        Label=np.where(yva, "DDoS", "BENIGN")).to_parquet(a.work / "val.parquet")
    Xte, yte = synthetic(400, rng, attack_frac=0.25)
    pd.DataFrame(Xte, columns=FEATURES).assign(
        Label=np.where(yte, "DDoS", "BENIGN")).to_csv(a.work / "sample_flows.csv", index=False)

    extra = []
    if a.with_classifier:
        Zva = torch.tensor(scaler.transform(pd.DataFrame(Xva, columns=FEATURES)), dtype=torch.float32)
        yt = torch.tensor(yva.astype(np.float32))
        clf = Classifier([68, 64, 32, 1])
        opt = torch.optim.Adam(clf.net.parameters(), lr=1e-3)
        for _ in range(300):
            idx = torch.randint(0, len(Zva), (256,))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(clf.net(Zva[idx]).squeeze(1), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        torch.save(clf.net.state_dict(), a.work / "classifier.pt")
        extra = ["--classifier", str(a.work / "classifier.pt")]

    from tools.fit_artifacts import main as fit
    fit(extra + ["--model", str(a.work / "model.pt"), "--preproc", str(a.work / "preproc.joblib"),
         "--train", str(a.work / "train.parquet"), "--val", str(a.work / "val.parquet"),
         "--already-scaled", "no", "--target-fpr", "0.01", "--name", "synthetic-demo",
         "--version", "demo", "--training-note", "synthetic data, NOT a real model",
         "--out", str(a.out)])


if __name__ == "__main__":
    main()
