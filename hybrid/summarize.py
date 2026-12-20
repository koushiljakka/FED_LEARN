"""Mean ± SD over seeds for the attack-skew hybrid runs -> results_hybrid/attack_skew_summary.json."""
import glob
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "results_hybrid"
summary = {}
for kind in ("fedavg_e3", "fedprox"):
    files = sorted(glob.glob(str(OUT / f"attack-skew_{kind}_s*" / "results.json")))
    if not files:
        continue
    runs = [json.loads(Path(f).read_text()) for f in files]
    summary[kind] = {"seeds": [r["config"]["seed"] for r in runs], "config": {
        k: runs[0]["config"][k] for k in ("rounds", "local_epochs", "lr", "mu", "clients")}}
    for split in ("validation", "test"):
        rows = [r[split][2] for r in runs if split in r]  # index 2 = hybrid
        if not rows:
            continue
        fams = rows[0]["per_attack_recall"].keys()
        stat = lambda xs: {"mean": round(float(np.mean(xs)), 4), "sd": round(float(np.std(xs)), 4)}
        summary[kind][split] = {
            **{m: stat([r[m] for r in rows]) for m in ("f1", "recall", "fpr", "pr_auc", "macro_attack_recall")},
            "per_attack_recall_mean": {a: round(float(np.mean([r["per_attack_recall"][a] for r in rows])), 4)
                                       for a in fams}}
(OUT / "attack_skew_summary.json").write_text(json.dumps(summary, indent=2))
for kind, s in summary.items():
    for split in ("validation", "test"):
        if split in s:
            m = s[split]
            print(f"{kind:10s} {split:10s} F1 {m['f1']['mean']:.4f}±{m['f1']['sd']:.4f}  "
                  f"macroR {m['macro_attack_recall']['mean']:.4f}±{m['macro_attack_recall']['sd']:.4f}")
