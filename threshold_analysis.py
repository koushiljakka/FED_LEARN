"""Compare validation-selected anomaly thresholds on a labeled prediction CSV.

Validation thresholds are selected without reading test labels. Test metrics
are calculated only after those candidates have been fixed.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (f1_score, precision_recall_curve, precision_score,
                             recall_score)

from federated import Autoencoder, anomaly_scores, load_split


def metrics_at(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    predicted = scores >= threshold
    benign = labels == 0
    return {
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "fpr": float(predicted[benign].mean()) if benign.any() else None,
        "alerts": int(predicted.sum()),
    }


def main(data_dir: Path, results_dir: Path, prediction_file: Path,
         output_dir: Path) -> None:
    x_val, y_val, _ = load_split(data_dir / "val.parquet")
    val_frame = pd.read_parquet(data_dir / "val.parquet")
    if not np.any(y_val == 0) or not np.any(y_val == 1):
        raise ValueError("Validation data needs both benign and attack rows.")

    model = Autoencoder(x_val.shape[1])
    checkpoint = torch.load(results_dir / "ae_federated_iid.pt",
                            map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint)
    model.eval()
    scores_val = anomaly_scores(model, x_val, torch.device("cpu"), 8192)

    thresholds = {
        "benign_p80": float(np.percentile(scores_val[y_val == 0], 80)),
        "benign_p90": float(np.percentile(scores_val[y_val == 0], 90)),
        "benign_p95": float(np.percentile(scores_val[y_val == 0], 95)),
        "benign_p99": float(np.percentile(scores_val[y_val == 0], 99)),
    }
    precision, recall, pr_thresholds = precision_recall_curve(y_val, scores_val)
    val_f1_values = 2 * precision * recall / (precision + recall + 1e-12)
    best_index = int(np.argmax(val_f1_values[:-1]))
    thresholds["validation_f1"] = float(pr_thresholds[best_index])

    predictions = pd.read_csv(prediction_file, low_memory=False, encoding="latin1")
    columns = {str(name).strip().casefold(): name for name in predictions.columns}
    if not {"label", "anomaly_score"} <= set(columns):
        raise ValueError("Prediction file must include Label and anomaly_score columns.")
    label_names = predictions[columns["label"]].astype(str).str.strip()
    raw_scores = pd.to_numeric(predictions[columns["anomaly_score"]], errors="coerce")
    valid = raw_scores.notna() & np.isfinite(raw_scores.to_numpy(dtype=np.float64))
    test_scores = raw_scores[valid].to_numpy(dtype=np.float64)
    test_label_series = label_names[valid]
    test_labels_names = test_label_series.to_numpy()
    y_test = test_label_series.str.upper().ne("BENIGN").to_numpy(dtype=np.int8)
    attack_types = sorted(set(test_labels_names) - {"BENIGN"})

    output = {
        "protocol": {
            "threshold_candidates": "benign p95, benign p99, and F1-optimal threshold selected on Thursday validation only",
            "test_data": str(prediction_file.resolve()),
            "test_labels_used_for_threshold_selection": False,
            "validation_attack_types": sorted(set(val_frame.attack_type.astype(str)) - {"BENIGN"}),
            "bot_in_validation": bool((val_frame.attack_type.astype(str) == "Bot").any()),
            "not_scored_test_rows_excluded": int((~valid).sum()),
            "note": "F1-optimal threshold uses validation attack labels; test metrics are held-out assessment only. The validation split has no Bot rows, so Bot-specific threshold tuning is unavailable.",
        },
        "thresholds": {},
    }
    csv_rows = []
    for candidate, threshold in thresholds.items():
        val_metrics = metrics_at(scores_val, y_val, threshold)
        test_metrics = metrics_at(test_scores, y_test, threshold)
        per_attack = {}
        flagged = test_scores >= threshold
        for attack_type in attack_types:
            mask = test_labels_names == attack_type
            per_attack[attack_type] = {
                "rows": int(mask.sum()),
                "detected": int(flagged[mask].sum()),
                "recall": float(flagged[mask].mean()),
            }
        output["thresholds"][candidate] = {
            "threshold": threshold,
            "validation": val_metrics,
            "friday_morning_test": test_metrics,
            "friday_morning_per_attack": per_attack,
        }
        csv_rows.append({
            "candidate": candidate,
            "threshold": threshold,
            "validation_precision": val_metrics["precision"],
            "validation_recall": val_metrics["recall"],
            "validation_f1": val_metrics["f1"],
            "validation_fpr": val_metrics["fpr"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_f1": test_metrics["f1"],
            "test_fpr": test_metrics["fpr"],
            "test_bot_recall": per_attack.get("Bot", {}).get("recall"),
            "test_per_attack_json": json.dumps(per_attack, sort_keys=True),
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "threshold_analysis.json"
    csv_path = output_dir / "threshold_analysis.csv"
    json_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    for row in csv_rows:
        print(f"{row['candidate']}: threshold={row['threshold']:.8g} "
              f"val F1={row['validation_f1']:.4f}, val FPR={row['validation_fpr']:.4f}; "
              f"Friday Bot recall={row['test_bot_recall']:.4f}, "
              f"Friday FPR={row['test_fpr']:.4f}")
    print(f"Saved {json_path} and {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_capture"))
    parser.add_argument("--results-dir", type=Path, default=Path("results_capture"))
    parser.add_argument("--prediction-file", type=Path, required=True,
                        help="Labeled prediction CSV containing Label and anomaly_score")
    parser.add_argument("--out-dir", type=Path, default=Path("results_capture"))
    args = parser.parse_args()
    main(args.data_dir, args.results_dir, args.prediction_file, args.out_dir)
