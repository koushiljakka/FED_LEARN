"""Compare saved capture-day models on a labeled Friday CSV.

Each model's thresholds are calibrated on Thursday validation only. Friday
labels are used only for the held-out comparison, never for threshold choice.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)

from baseline import AE
from federated import Autoencoder, anomaly_scores, load_split
from predict import load_features


MODELS = {
    "centralized_autoencoder": ("ae_centralized.pt", AE),
    "fedavg_iid": ("ae_federated_iid.pt", Autoencoder),
    "fedavg_feature_skew": ("ae_federated_feature-skew.pt", Autoencoder),
}


def summarize(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    prediction = scores >= threshold
    benign = labels == 0
    return {
        "precision": float(precision_score(labels, prediction, zero_division=0)),
        "recall": float(recall_score(labels, prediction, zero_division=0)),
        "f1": float(f1_score(labels, prediction, zero_division=0)),
        "false_positive_rate": float(prediction[benign].mean()) if benign.any() else None,
        "flagged": int(prediction.sum()),
    }


def main(data_dir: Path, results_dir: Path, raw_test_file: Path,
         output_dir: Path) -> None:
    x_val, y_val, _ = load_split(data_dir / "val.parquet")
    prep = joblib.load(data_dir / "preproc.joblib")
    feature_names = list(prep["features"])
    scaler = prep["scaler"]
    raw_frame, transformed, valid_rows = load_features(raw_test_file, feature_names)
    scaled_test = np.clip(
        scaler.transform(pd.DataFrame(transformed, columns=feature_names)), -5, 5
    ).astype(np.float32)
    labels_col = next(column for column in raw_frame.columns
                      if str(column).strip().casefold() == "label")
    test_label_names = raw_frame.loc[valid_rows, labels_col].astype(str).str.strip().to_numpy()
    y_test = (pd.Series(test_label_names).str.upper().ne("BENIGN")
              .to_numpy(dtype=np.int8))
    x_val = np.asarray(x_val, dtype=np.float32)
    device = torch.device("cpu")

    output = {
        "protocol": {
            "validation_data": str((data_dir / "val.parquet").resolve()),
            "test_data": str(raw_test_file.resolve()),
            "thresholds_selected_using_test_labels": False,
            "candidate_thresholds": "model-specific benign p80/p90/p95/p99 and validation-label F1 optimum",
            "validation_attack_types": sorted(set(pd.read_parquet(data_dir / "val.parquet").attack_type.astype(str)) - {"BENIGN"}),
            "bot_in_validation": bool((pd.read_parquet(data_dir / "val.parquet").attack_type.astype(str) == "Bot").any()),
            "invalid_test_rows_not_scored": int((~valid_rows).sum()),
            "note": "Each model is evaluated with its own matching Thursday-trained scaler/model and thresholds. Friday metrics are a single held-out capture comparison.",
        },
        "models": {},
    }
    rows: list[dict] = []
    for model_name, (checkpoint_name, model_class) in MODELS.items():
        model = model_class(x_val.shape[1])
        state = torch.load(results_dir / checkpoint_name,
                           map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()
        val_scores = anomaly_scores(model, x_val, device, 8192)
        test_scores = anomaly_scores(model, scaled_test, device, 8192)
        candidate_values = {
            "benign_p80": float(np.percentile(val_scores[y_val == 0], 80)),
            "benign_p90": float(np.percentile(val_scores[y_val == 0], 90)),
            "benign_p95": float(np.percentile(val_scores[y_val == 0], 95)),
            "benign_p99": float(np.percentile(val_scores[y_val == 0], 99)),
        }
        p, r, thresholds = precision_recall_curve(y_val, val_scores)
        f1_values = 2 * p * r / (p + r + 1e-12)
        candidate_values["validation_f1"] = float(thresholds[int(np.argmax(f1_values[:-1]))])

        per_attack_pr_auc = float(average_precision_score(y_test, test_scores))
        per_attack_roc_auc = float(roc_auc_score(y_test, test_scores)) if len(np.unique(y_test)) > 1 else None
        model_result = {
            "friday_morning_pr_auc": per_attack_pr_auc,
            "friday_morning_roc_auc": per_attack_roc_auc,
            "thresholds": {},
        }
        for candidate, threshold in candidate_values.items():
            val_metrics = summarize(val_scores, y_val, threshold)
            test_metrics = summarize(test_scores, y_test, threshold)
            predicted = test_scores >= threshold
            per_label = {}
            for label in sorted(set(test_label_names), key=str.casefold):
                mask = test_label_names == label
                detected = int(predicted[mask].sum())
                per_label[label] = {
                    "rows": int(mask.sum()),
                    "flagged": detected,
                    "rate": float(detected / mask.sum()),
                    "meaning": "benign_false_alarm_rate" if label.upper() == "BENIGN" else "attack_recall",
                }
            model_result["thresholds"][candidate] = {
                "threshold": threshold,
                "validation": val_metrics,
                "friday_morning": test_metrics,
                "friday_morning_by_label": per_label,
            }
            rows.append({
                "model": model_name,
                "candidate": candidate,
                "threshold": threshold,
                "validation_f1": val_metrics["f1"],
                "validation_fpr": val_metrics["false_positive_rate"],
                "friday_pr_auc": per_attack_pr_auc,
                "friday_roc_auc": per_attack_roc_auc,
                "friday_precision": test_metrics["precision"],
                "friday_f1": test_metrics["f1"],
                "friday_benign_fpr": per_label.get("BENIGN", {}).get("rate"),
                "friday_bot_recall": per_label.get("Bot", {}).get("rate"),
                "friday_per_label_json": json.dumps(per_label, sort_keys=True),
            })
        output["models"][model_name] = model_result

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "capture_model_comparison.json"
    csv_path = output_dir / "capture_model_comparison.csv"
    json_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["candidate"] in {"benign_p90", "benign_p95", "benign_p80"}:
            print(f"{row['model']} {row['candidate']}: "
                  f"Thursday FPR={row['validation_fpr']:.3f}, "
                  f"Friday Bot recall={row['friday_bot_recall']:.3f}, "
                  f"Friday benign FPR={row['friday_benign_fpr']:.3f}")
    print(f"Saved {json_path} and {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_capture"))
    parser.add_argument("--results-dir", type=Path, default=Path("results_capture"))
    parser.add_argument("--raw-test-file", type=Path, required=True,
                        help="Labeled raw CIC flow CSV used for held-out assessment")
    parser.add_argument("--out-dir", type=Path, default=Path("results_capture"))
    args = parser.parse_args()
    main(args.data_dir, args.results_dir, args.raw_test_file, args.out_dir)
