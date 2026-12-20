"""Hybrid federated detector: benign-only autoencoder + federated supervised classifier.

Why: at 1% FPR the autoencoder alone misses Bot, FTP/SSH-Patator and Web attacks
(their flows look benign to it). A small MLP trained with FedAvg on labelled flows
catches known attack families; the autoencoder still covers rare or unseen ones
(Infiltration, Heartbleed). The two are combined label-free: each score becomes its
benign percentile and the flow takes the larger of the two.

Protocol (grouped split, no test tuning):
  * The grouped train split is benign-only, so labelled data comes from the
    validation split. Validation is cut in two halves by feature-row hash, so
    identical rows never sit in both:
      val_fit    -> partitioned across clients and used to train the MLP (FedAvg)
      val_select -> model comparison and the 1%-FPR threshold
  * test is scored ONCE at the end, with --final.

Client partitions:
  iid          every client gets a random share of benign + all attack families
  attack-skew  benign is shared evenly, but each attack family lives on ONE client
               (e.g. only client 2 has ever seen Bot). Shows what FL buys: no single
               client could learn all families alone.

Usage (fl-env):
  python hybrid\\hybrid_fl.py                       # IID, 10 rounds x 2 epochs
  python hybrid\\hybrid_fl.py --partition attack-skew --rounds 30 --local-epochs 1 --lr 3e-3 --local-only
  python hybrid\\hybrid_fl.py --partition attack-skew --rounds 30 --local-epochs 3 --lr 3e-3 --mu 0.01 --seed 42 --tag fedprox_s42
  add --final to score the test split once; hybrid\\summarize.py aggregates seeds
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed_grouped"
AE_PATH = ROOT / "results_grouped" / "ae_federated_iid.pt"
OUT = ROOT / "results_hybrid"
EPS = 0.01


# ---------------------------------------------------------------- models
class AE(nn.Module):  # same layout as baseline.py / federated.py
    def __init__(self, d=68, hidden=(64, 32, 16)):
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


def make_clf(d=68):
    return nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))


def load_ae(path: Path) -> nn.Module:
    sd = torch.load(path, map_location="cpu", weights_only=True)
    model = AE()
    # federated.py may name the Sequentials encoder/decoder; map by position
    model.load_state_dict(dict(zip(model.state_dict().keys(), sd.values())))
    return model.eval()


@torch.no_grad()
def residuals(model, X, bs=65536):
    out = np.empty_like(X)
    for i in range(0, len(X), bs):
        xb = torch.tensor(X[i:i + bs])
        out[i:i + bs] = (model(xb) - xb).numpy()
    return out.astype(np.float64)


@torch.no_grad()
def clf_scores(model, X, bs=65536):
    model.eval()
    return np.concatenate([torch.sigmoid(model(torch.tensor(X[i:i + bs]))).squeeze(1).numpy()
                           for i in range(0, len(X), bs)]).astype(np.float64)


# ---------------------------------------------------------------- data
def load(name, sample=None, seed=0):
    df = pd.read_parquet(DATA / f"{name}.parquet")
    if sample and len(df) > sample:
        df = df.sample(sample, random_state=seed)
    y = df.pop("is_attack").to_numpy().astype(bool)
    k = df.pop("attack_type").astype(str).to_numpy()
    return df.to_numpy(np.float32), y, k


def split_val(X):
    """Half/half by hash of the rounded feature row, so duplicate rows stay together."""
    h = pd.util.hash_pandas_object(pd.DataFrame(np.round(X, 5)), index=False).to_numpy()
    fit = (h % 2 == 0)
    return fit, ~fit


def partition(y, k, n_clients, mode, rng):
    idx = np.arange(len(y))
    cid = rng.integers(0, n_clients, len(y))  # benign (and iid attacks) spread evenly
    if mode == "attack-skew":
        fams = sorted(set(k[y]))
        owner = {f: i % n_clients for i, f in enumerate(rng.permutation(fams))}
        for f, c in owner.items():
            cid[(k == f) & y] = c
    elif mode != "iid":
        raise ValueError(mode)
    return [idx[cid == c] for c in range(n_clients)], (owner if mode == "attack-skew" else None)


# ---------------------------------------------------------------- training
def local_train(model, X, y, epochs, lr, bs, seed, mu=0.0):
    """Local epochs of weighted BCE. mu > 0 adds the FedProx term
    (mu/2)*||w - w_global||^2, which stops a client drifting towards only its own attacks."""
    g = torch.Generator().manual_seed(seed)
    anchor = [p.detach().clone() for p in model.parameters()] if mu > 0 else None
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    pos = max(float(y.mean()), 1e-6)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos).clamp(max=20.0))
    Xt, yt = torch.tensor(X), torch.tensor(y.astype(np.float32))
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), bs):
            b = perm[i:i + bs]
            loss = loss_fn(model(Xt[b]).squeeze(1), yt[b])
            if anchor is not None:
                loss = loss + 0.5 * mu * sum(((p - a) ** 2).sum() for p, a in zip(model.parameters(), anchor))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def fedavg(X, y, parts, rounds, epochs, lr, bs, seed, mu=0.0):
    torch.manual_seed(seed)
    glob = make_clf(X.shape[1])
    sizes = np.array([len(p) for p in parts], float)
    history = []
    for r in range(rounds):
        t0 = time.time()
        states = []
        for c, p in enumerate(parts):
            local = make_clf(X.shape[1])
            local.load_state_dict(glob.state_dict())
            local_train(local, X[p], y[p], epochs, lr, bs, seed + 100 * r + c, mu)
            states.append(local.state_dict())
        w = sizes / sizes.sum()
        glob.load_state_dict({k: sum(wi * s[k] for wi, s in zip(w, states)) for k in states[0]})
        history.append({"round": r + 1, "seconds": round(time.time() - t0, 1)})
        print(f"  round {r + 1}/{rounds} ({history[-1]['seconds']}s)")
    return glob, history


# ---------------------------------------------------------------- evaluation
def pct(s, benign_ref):
    ref = np.sort(benign_ref)
    return np.searchsorted(ref, s, side="right") / len(ref)


def avg_precision(y, s):
    o = np.argsort(-s)
    yo = y[o]
    tp = np.cumsum(yo)
    return float(np.sum(tp / np.arange(1, len(yo) + 1) * yo) / max(yo.sum(), 1))


def report(name, s, y, k, thr):
    f = s >= thr
    tp, fp = int((f & y).sum()), int((f & ~y).sum())
    p, r = tp / max(tp + fp, 1), tp / max(int(y.sum()), 1)
    fams = sorted(set(k[y]))
    per = {a: round(float(f[k == a].mean()), 4) for a in fams}
    return {"scorer": name, "pr_auc": round(avg_precision(y, s), 4), "precision": round(p, 4),
            "recall": round(r, 4), "f1": round(2 * p * r / max(p + r, 1e-12), 4),
            "fpr": round(fp / max(int((~y).sum()), 1), 4),
            "macro_attack_recall": round(float(np.mean(list(per.values()))), 4),
            "per_attack_recall": per}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--partition", choices=["iid", "attack-skew"], default="iid")
    ap.add_argument("--clients", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--local-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--target-fpr", type=float, default=0.01)
    ap.add_argument("--mu", type=float, default=0.0, help="FedProx proximal weight (0 = plain FedAvg)")
    ap.add_argument("--tag", default="", help="suffix for the results folder, e.g. fedprox")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--local-only", action="store_true", help="also train each client alone (FL benefit baseline)")
    ap.add_argument("--final", action="store_true", help="score the held-out test split once")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    out = OUT / (a.partition + (f"_{a.tag}" if a.tag else ""))
    out.mkdir(parents=True, exist_ok=True)

    print("loading data + autoencoder")
    ae = load_ae(AE_PATH)
    Xtr, _, _ = load("train", sample=300_000, seed=a.seed)
    s2 = (residuals(ae, Xtr) ** 2).mean(0)
    ae_score = lambda X: np.log1p(residuals(ae, X) ** 2 / (s2 + EPS)).mean(1)

    Xv, yv, kv = load("val")
    fit, sel = split_val(Xv)
    Xf, yf, kf = Xv[fit], yv[fit], kv[fit]
    Xs, ys, ks = Xv[sel], yv[sel], kv[sel]
    parts, owner = partition(yf, kf, a.clients, a.partition, rng)
    print(f"val_fit {fit.sum():,} rows -> {a.clients} clients {[len(p) for p in parts]}; "
          f"val_select {sel.sum():,} rows")
    if owner:
        print("attack family -> client:", owner)

    algo = f"FedProx(mu={a.mu})" if a.mu > 0 else "FedAvg"
    print(f"{algo} MLP: {a.rounds} rounds x {a.local_epochs} local epochs")
    clf, history = fedavg(Xf, yf, parts, a.rounds, a.local_epochs, a.lr, a.batch, a.seed, a.mu)
    torch.save(clf.state_dict(), out / "clf_fedavg.pt")

    ae_s, clf_s = ae_score(Xs), clf_scores(clf, Xs)
    ae_ref, clf_ref = ae_s[~ys], clf_s[~ys]
    hyb_s = np.maximum(pct(ae_s, ae_ref), pct(clf_s, clf_ref))
    q = 1 - a.target_fpr
    thr = {"ae": float(np.quantile(ae_ref, q)), "clf": float(np.quantile(clf_ref, q)),
           "hybrid": float(np.quantile(hyb_s[~ys], q))}
    val_rows = [report("autoencoder", ae_s, ys, ks, thr["ae"]),
                report("fedavg_mlp", clf_s, ys, ks, thr["clf"]),
                report("hybrid", hyb_s, ys, ks, thr["hybrid"])]

    local_rows = []
    if a.local_only:
        print("local-only baselines (each client alone)")
        for c, p in enumerate(parts):
            torch.manual_seed(a.seed + c)
            m = local_train(make_clf(), Xf[p], yf[p], a.rounds * a.local_epochs, a.lr, a.batch, a.seed + c)
            cs = clf_scores(m, Xs)
            hs = np.maximum(pct(ae_s, ae_ref), pct(cs, cs[~ys]))
            row = report(f"client{c}_alone_hybrid", hs, ys, ks, float(np.quantile(hs[~ys], q)))
            local_rows.append(row)
            print(f"  client {c}: macro recall {row['macro_attack_recall']}")

    result = {"protocol": {"split": "grouped", "train_rows_for_classifier": "val_fit half",
                           "selection_and_threshold": "val_select half", "target_fpr": a.target_fpr,
                           "test_used": bool(a.final)},
              "config": vars(a), "client_sizes": [len(p) for p in parts],
              "attack_owner": owner, "history": history,
              "thresholds": thr, "ae_residual_scale_eps": EPS,
              "validation": val_rows, "local_only_validation": local_rows}

    if a.final:
        Xt, yt, kt = load("test")
        a_t, c_t = ae_score(Xt), clf_scores(clf, Xt)
        h_t = np.maximum(pct(a_t, ae_ref), pct(c_t, clf_ref))
        result["test"] = [report("autoencoder", a_t, yt, kt, thr["ae"]),
                          report("fedavg_mlp", c_t, yt, kt, thr["clf"]),
                          report("hybrid", h_t, yt, kt, thr["hybrid"])]
        np.save(out / "ae_benign_ref.npy", np.quantile(ae_ref, np.linspace(0, 1, 20001)))
        np.save(out / "clf_benign_ref.npy", np.quantile(clf_ref, np.linspace(0, 1, 20001)))
        np.save(out / "ae_residual_scale.npy", s2)

    (out / "results.json").write_text(json.dumps(result, indent=2))
    for split in ("validation", "test"):
        for row in result.get(split, []):
            print(f"[{split}] {row['scorer']:<12} PR-AUC {row['pr_auc']:.4f}  F1 {row['f1']:.4f}  "
                  f"R {row['recall']:.4f}  FPR {row['fpr']:.4f}  macroR {row['macro_attack_recall']:.4f}")
    print(f"saved {out / 'results.json'}")


if __name__ == "__main__":
    main()
