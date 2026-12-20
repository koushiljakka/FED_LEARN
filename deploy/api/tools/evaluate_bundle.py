"""Evaluate a frozen bundle ONCE on a labelled, already-preprocessed split (e.g. grouped test).

Reporting only. The threshold in bundle.json is never changed here.

  python tools/evaluate_bundle.py --parquet ..\\..\\data\\processed_grouped\\test.parquet --write-card
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.service import Detector  # noqa: E402
from tools.fit_artifacts import attack_mask, find_label, pr_auc  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True, type=Path)
    ap.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    ap.add_argument("--split-name", default="grouped_test")
    ap.add_argument("--write-card", action="store_true", help="store results in bundle.json")
    a = ap.parse_args(argv)

    det = Detector(a.artifacts)
    df = det.pre.normalise_columns(pd.read_parquet(a.parquet))
    y = attack_mask(df[find_label(df)])
    kind = df["attack_type"].astype(str).to_numpy() if "attack_type" in df else None
    s = det.decide(df[det.pre.features].to_numpy(np.float32))["decision_score"]
    flag = s >= det.threshold
    tp, fp = int((flag & y).sum()), int((flag & ~y).sum())
    rec, prec = tp / max(int(y.sum()), 1), tp / max(tp + fp, 1)
    out = {"rows": int(len(y)), "attacks": int(y.sum()),
           "pr_auc": round(pr_auc(y, s), 4), "precision": round(prec, 4), "recall": round(rec, 4),
           "f1": round(2 * prec * rec / max(prec + rec, 1e-12), 4),
           "fpr": round(fp / max(int((~y).sum()), 1), 4)}
    if kind is not None:
        out["per_attack_recall"] = {k: round(float(flag[kind == k].mean()), 4)
                                    for k in sorted(set(kind[y]))}
    print(json.dumps(out, indent=2))
    if a.write_card:
        path = a.artifacts / "bundle.json"
        bundle = json.loads(path.read_text())
        bundle.setdefault("metrics", {})[a.split_name] = out
        path.write_text(json.dumps(bundle, indent=2))
        print(f"written to {path}")


if __name__ == "__main__":
    main()
