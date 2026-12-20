"""
Centralized baseline: autoencoder (benign-only training) + Isolation Forest.
Run from the project folder after preprocess.py:
    python baseline.py

Threshold rules (both chosen on VAL, never on test):
  - "f1":   threshold that maximizes F1 on val (uses attack labels; optimistic)
  - "p95":  95th percentile of benign val scores (needs no attack labels; deployment-realistic)
Results are saved to results/centralized.json for comparison with FL/DP runs later.
"""
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score)

SEED = 42
D = "data/processed"
EPOCHS, BS, LR = 15, 512, 1e-3
torch.manual_seed(SEED)
np.random.seed(SEED)


def load(name):
    df = pd.read_parquet(f"{D}/{name}.parquet")
    X = df.drop(columns=["attack_type", "is_attack"]).values.astype(np.float32)
    return X, df["is_attack"].values, df["attack_type"].values


class AE(nn.Module):
    def __init__(self, d, hidden=(64, 32, 16)):
        super().__init__()
        dims = [d, *hidden]
        enc, dec = [], []
        for i in range(len(dims) - 1):
            enc += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU()]
        rev = dims[::-1]
        for i in range(len(rev) - 1):
            dec.append(nn.Linear(rev[i], rev[i + 1]))
            if i < len(rev) - 2:
                dec.append(nn.ReLU())
        self.enc, self.dec = nn.Sequential(*enc), nn.Sequential(*dec)

    def forward(self, x):
        return self.dec(self.enc(x))


@torch.no_grad()
def score(model, X, bs=8192):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs])
        out.append(((model(xb) - xb) ** 2).mean(dim=1).numpy())
    return np.concatenate(out)


def train_ae(X_train):
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(X_train))
    n_hold = int(0.05 * len(X_train))
    hold, tr = X_train[idx[:n_hold]], X_train[idx[n_hold:]]
    model = AE(X_train.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best, best_state = float("inf"), None
    for ep in range(EPOCHS):
        model.train()
        perm = rng.permutation(len(tr))
        t0, total = time.time(), 0.0
        for i in range(0, len(tr), BS):
            xb = torch.from_numpy(tr[perm[i:i + BS]])
            loss = ((model(xb) - xb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        hold_loss = score(model, hold).mean()
        if hold_loss < best:
            best = hold_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        print(f"epoch {ep + 1:2d}  train {total / len(tr):.4f}  benign-holdout {hold_loss:.4f}  ({time.time() - t0:.0f}s)")
    model.load_state_dict(best_state)
    return model


def evaluate(name, s_val, y_val, s_test, y_test, types_test):
    p, r, thr = precision_recall_curve(y_val, s_val)
    f1 = 2 * p * r / (p + r + 1e-12)
    thr_f1 = thr[np.argmax(f1[:-1])]
    thr_p95 = np.percentile(s_val[y_val == 0], 95)

    res = {"pr_auc": float(average_precision_score(y_test, s_test)),
           "roc_auc": float(roc_auc_score(y_test, s_test)),
           "test_attack_prevalence": float(y_test.mean())}
    for tag, t in [("f1", thr_f1), ("p95", thr_p95)]:
        pred = (s_test >= t).astype(int)
        pr, rc, f, _ = precision_recall_fscore_support(y_test, pred, average="binary", zero_division=0)
        res[tag] = {"threshold": float(t), "precision": float(pr), "recall": float(rc), "f1": float(f),
                    "fpr": float(pred[y_test == 0].mean())}
    print(f"\n=== {name} (test) ===")
    print(f"PR-AUC {res['pr_auc']:.4f}  ROC-AUC {res['roc_auc']:.4f}  (attack prevalence {res['test_attack_prevalence']:.3f})")
    for tag in ("f1", "p95"):
        m = res[tag]
        print(f"[{tag}] P {m['precision']:.4f}  R {m['recall']:.4f}  F1 {m['f1']:.4f}  FPR {m['fpr']:.4f}")

    # Per-attack recall
    per = {}
    print(f"{'attack type':32s} {'n':>8s} {'recall@f1':>10s} {'recall@p95':>11s}")
    for t in sorted(set(types_test) - {"BENIGN"}):
        m = types_test == t
        per[t] = {"n": int(m.sum()),
                  "recall_f1": float((s_test[m] >= thr_f1).mean()),
                  "recall_p95": float((s_test[m] >= thr_p95).mean())}
        print(f"{t:32s} {per[t]['n']:8d} {per[t]['recall_f1']:10.3f} {per[t]['recall_p95']:11.3f}")
    res["per_attack"] = per
    return res


def main():
    Xtr, _, _ = load("train")
    Xva, yva, _ = load("val")
    Xte, yte, tte = load("test")
    print(f"train {Xtr.shape}, val {Xva.shape}, test {Xte.shape}")

    results = {}

    model = train_ae(Xtr)
    os.makedirs("results", exist_ok=True)
    torch.save(model.state_dict(), "results/ae_centralized.pt")
    results["autoencoder"] = evaluate("Autoencoder", score(model, Xva), yva, score(model, Xte), yte, tte)

    # Isolation Forest sanity check (fit on a benign subsample for speed)
    sub = Xtr[np.random.default_rng(SEED).choice(len(Xtr), 200_000, replace=False)]
    iso = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=-1).fit(sub)
    results["isolation_forest"] = evaluate("Isolation Forest", -iso.score_samples(Xva), yva,
                                           -iso.score_samples(Xte), yte, tte)

    with open("results/centralized.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nsaved results/centralized.json")


if __name__ == "__main__":
    main()