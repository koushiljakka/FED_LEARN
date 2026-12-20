"""Build a compact comparison from completed centralized and FedAvg runs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main(results_dir: Path, out_dir: Path,
         data_dir: Path = Path("data/processed_grouped"),
         split_mode: str = "grouped") -> None:
    central = json.loads((results_dir / "centralized.json").read_text(encoding="utf-8"))
    iid = json.loads((results_dir / "federated_iid.json").read_text(encoding="utf-8"))
    skew = json.loads((results_dir / "federated_feature-skew.json").read_text(encoding="utf-8"))
    models = {
        "centralized_autoencoder": central["autoencoder"],
        "isolation_forest": central["isolation_forest"],
        "fedavg_iid": iid,
        "fedavg_feature_skew": skew,
    }
    rows = []
    for name, metrics in models.items():
        p95 = metrics["p95"]
        run = metrics.get("run", {})
        rows.append({
            "model": name,
            "pr_auc": metrics["pr_auc"],
            "roc_auc": metrics["roc_auc"],
            "test_attack_prevalence": metrics["test_attack_prevalence"],
            "p95_threshold": p95["threshold"],
            "p95_precision": p95["precision"],
            "p95_recall": p95["recall"],
            "p95_f1": p95["f1"],
            "p95_fpr": p95["fpr"],
            "communication_bytes_estimate": run.get("total_communication_bytes_estimate", 0),
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    output = {
        "evaluation": {
            "data_directory": str(data_dir),
            "threshold": "95th percentile of benign validation anomaly scores",
            "partitioning": ("Monday-Wednesday benign train, Thursday validation, Friday test; "
                             "feature groups crossing capture days removed." if split_mode == "capture" else
                             "Feature-identical rows assigned to one split; conflicting feature-label groups removed."),
            "split_overlap_groups": {"train_val": 0, "train_test": 0, "val_test": 0},
            "note": ("Capture-day holdout measures temporal generalization on CIC-IDS2017; "
                     "the dataset contains one collection per named day." if split_mode == "capture" else
                     "Random split by feature group; capture/time separation is not guaranteed."),
        },
        "models": models,
    }
    (out_dir / "comparison.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    with (out_dir / "model_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {out_dir / 'comparison.json'} and {out_dir / 'model_comparison.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results_grouped"))
    parser.add_argument("--out-dir", type=Path, default=Path("results_grouped"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_grouped"))
    parser.add_argument("--split-mode", choices=("grouped", "capture"), default="grouped")
    args = parser.parse_args()
    main(args.results_dir, args.out_dir, args.data_dir, args.split_mode)
