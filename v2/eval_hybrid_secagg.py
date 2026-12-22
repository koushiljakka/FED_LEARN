"""Evaluate the hybrid detector built ONLY from SecAgg+ models.

  autoencoder : v2/outputs/ae_fedavg_secagg.pt   (Flower + TLS + SecAgg+, 5 rounds)
  classifier  : v2/outputs/clf_fedavg_secagg.pt  (Flower + TLS + SecAgg+, 10 rounds x 2 epochs)

Protocol is identical to hybrid/hybrid_fl.py --final (IID):
  residual scale from a 300k train sample (seed 42), percentile fusion and the
  1%-FPR threshold on val_select, test scored once.

For comparison it also scores the simulated (no SecAgg+) models from
results_hybrid/iid and a mixed pair, and reports how far the SecAgg+ classifier
weights moved from the simulated FedAvg weights (quantisation + integer client
weights are the only intended differences).

Run from the v2 folder:
  .\\v2-env\\Scripts\\python.exe eval_hybrid_secagg.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

V2 = Path(__file__).resolve().parent
ROOT = V2.parent
sys.path.insert(0, str(ROOT / "hybrid"))
import hybrid_fl as H  # noqa: E402

OUT = V2 / "outputs"
SIM = ROOT / "results_hybrid" / "iid"
TARGET_FPR = 0.01
SEED = 42


def load_clf(path: Path) -> torch.nn.Module:
    model = H.make_clf()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def flat(model: torch.nn.Module) -> np.ndarray:
    return np.concatenate([p.detach().numpy().ravel() for p in model.state_dict().values()])


def evaluate_pair(name, ae, clf, data):
    (Xtr, Xs, ys, ks, Xt, yt, kt) = data
    s2 = (H.residuals(ae, Xtr) ** 2).mean(0)
    ae_score = lambda X: np.log1p(H.residuals(ae, X) ** 2 / (s2 + H.EPS)).mean(1)
    ae_s, clf_s = ae_score(Xs), H.clf_scores(clf, Xs)
    ae_ref, clf_ref = ae_s[~ys], clf_s[~ys]
    hyb_s = np.maximum(H.pct(ae_s, ae_ref), H.pct(clf_s, clf_ref))
    q = 1 - TARGET_FPR
    thr = {"ae": float(np.quantile(ae_ref, q)), "clf": float(np.quantile(clf_ref, q)),
           "hybrid": float(np.quantile(hyb_s[~ys], q))}
    a_t, c_t = ae_score(Xt), H.clf_scores(clf, Xt)
    h_t = np.maximum(H.pct(a_t, ae_ref), H.pct(c_t, clf_ref))
    rows = [H.report("autoencoder", a_t, yt, kt, thr["ae"]),
            H.report("classifier", c_t, yt, kt, thr["clf"]),
            H.report("hybrid", h_t, yt, kt, thr["hybrid"])]
    for r in rows:
        print(f"  [{name}] {r['scorer']:<11} PR-AUC {r['pr_auc']:.4f}  F1 {r['f1']:.4f}  "
              f"R {r['recall']:.4f}  FPR {r['fpr']:.4f}  macroR {r['macro_attack_recall']:.4f}")
    return {"thresholds": thr, "test": rows}


def main():
    ae_path, clf_path = OUT / "ae_fedavg_secagg.pt", OUT / "clf_fedavg_secagg.pt"
    for p in (ae_path, clf_path):
        if not p.exists():
            raise SystemExit(f"missing {p} - run the SecAgg+ Flower run first")

    print("loading data")
    Xtr, _, _ = H.load("train", sample=300_000, seed=SEED)
    Xv, yv, kv = H.load("val")
    _, sel = H.split_val(Xv)
    Xs, ys, ks = Xv[sel], yv[sel], kv[sel]
    Xt, yt, kt = H.load("test")
    data = (Xtr, Xs, ys, ks, Xt, yt, kt)
    print(f"val_select {sel.sum():,} rows, test {len(yt):,} rows")

    ae_sec, clf_sec = H.load_ae(ae_path), load_clf(clf_path)
    result = {
        "protocol": {"split": "grouped", "threshold": f"{TARGET_FPR:.0%} benign FPR on val_select",
                     "fusion": "max of benign percentiles", "test_used_once": True},
        "models": {"autoencoder": str(ae_path), "classifier": str(clf_path)},
    }
    print("SecAgg+ autoencoder + SecAgg+ classifier")
    result["secagg_hybrid"] = evaluate_pair("SecAgg+", ae_sec, clf_sec, data)

    sim_ae, sim_clf = ROOT / "results_grouped" / "ae_federated_iid.pt", SIM / "clf_fedavg.pt"
    if sim_ae.exists() and sim_clf.exists():
        ae_sim, clf_sim = H.load_ae(sim_ae), load_clf(sim_clf)
        print("simulated autoencoder + SecAgg+ classifier (classifier effect only)")
        result["sim_ae_secagg_clf"] = evaluate_pair("simAE+secCLF", ae_sim, clf_sec, data)
        print("simulated autoencoder + simulated classifier (paper's earlier numbers)")
        result["simulated_hybrid"] = evaluate_pair("simulated", ae_sim, clf_sim, data)
        a, b = flat(clf_sec), flat(clf_sim)
        result["classifier_weight_gap"] = {
            "relative_l2": float(np.linalg.norm(a - b) / np.linalg.norm(b)),
            "max_abs_diff": float(np.abs(a - b).max()),
            "max_abs_weight_secagg": float(np.abs(a).max()),
        }
        print("classifier weight gap (SecAgg+ vs simulated):", result["classifier_weight_gap"])

    out = OUT / "results_hybrid_secagg.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
