"""Compare saved anomaly predictions with known labels in a benchmark CSV.

Example:
    python evaluate_predictions.py --input data/raw/Friday_predictions.csv

Only use this for datasets that already have ground-truth labels. It is an
evaluation utility, not part of unlabeled inference.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)


def main(input_path: Path, output_dir: Path | None = None) -> None:
    if not input_path.is_file():
        raise FileNotFoundError(f"Prediction CSV not found: {input_path}")
    frame = pd.read_csv(input_path, low_memory=False, encoding="latin1")
    normalized = {str(column).strip().casefold(): column for column in frame.columns}
    missing = {"label", "prediction"} - set(normalized)
    if missing:
        raise ValueError(f"Input must include these columns: {sorted(missing)}")

    label_col, pred_col = normalized["label"], normalized["prediction"]
    labels = frame[label_col].astype(str).str.strip()
    prediction = frame[pred_col].astype(str).str.strip().str.casefold()
    accepted = {"suspicious", "likely_benign", "not_scored"}
    unknown = sorted(set(prediction) - accepted)
    if unknown:
        raise ValueError(f"Unexpected prediction values: {unknown}")
    if labels.eq("").any() or labels.str.casefold().eq("nan").any():
        raise ValueError("Ground-truth Label column contains missing values.")

    scored = prediction.ne("not_scored")
    if not scored.any():
        raise ValueError("No scored rows found in the input.")
    actual_attack = labels.str.casefold().ne("benign")
    predicted_attack = prediction.eq("suspicious")
    y_true = actual_attack[scored].to_numpy(dtype=np.int8)
    y_pred = predicted_attack[scored].to_numpy(dtype=np.int8)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    benign_count = tn + fp
    attack_count = tp + fn

    overall = {
        "input_file": str(input_path.resolve()),
        "protocol": "Rows marked not_scored are excluded; attack means Label != BENIGN.",
        "rows_total": int(len(frame)),
        "rows_scored": int(scored.sum()),
        "rows_not_scored": int((~scored).sum()),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "benign_false_positive_rate": float(fp / benign_count) if benign_count else None,
        "attack_prevalence": float(attack_count / len(y_true)),
        "by_label": {},
    }
    per_label_rows = []
    labels_scored = labels[scored]
    pred_scored = predicted_attack[scored]
    for label in sorted(labels_scored.unique(), key=str.casefold):
        mask = labels_scored.eq(label).to_numpy()
        n = int(mask.sum())
        flagged = int(pred_scored.to_numpy()[mask].sum())
        is_benign = label.casefold() == "benign"
        result = {
            "rows": n,
            "flagged_suspicious": flagged,
            "flag_rate": float(flagged / n) if n else None,
            "kind": "benign_false_alarm_rate" if is_benign else "attack_recall",
        }
        overall["by_label"][label] = result
        per_label_rows.append({"label": label, **result})

    result_dir = output_dir or input_path.parent
    result_dir.mkdir(parents=True, exist_ok=True)
    prefix = input_path.stem.removesuffix("_predictions")
    json_path = result_dir / f"{prefix}_evaluation.json"
    csv_path = result_dir / f"{prefix}_per_label.csv"
    json_path.write_text(json.dumps(overall, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_label_rows[0]))
        writer.writeheader()
        writer.writerows(per_label_rows)

    print(f"Rows: {overall['rows_scored']:,} scored; {overall['rows_not_scored']:,} not scored")
    print(f"TP={tp:,} FP={fp:,} FN={fn:,} TN={tn:,}")
    print(f"Precision={overall['precision']:.4f} Recall={overall['recall']:.4f} "
          f"F1={overall['f1']:.4f} Benign FPR={overall['benign_false_positive_rate']:.4f}")
    for row in per_label_rows:
        print(f"{row['label']}: flagged {row['flagged_suspicious']:,}/"
              f"{row['rows']:,} ({row['flag_rate']:.2%})")
    print(f"Saved {json_path} and {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path,
                        help="Prediction CSV containing Label and prediction columns")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Output folder (default: beside the prediction CSV)")
    args = parser.parse_args()
    main(args.input, args.out_dir)
