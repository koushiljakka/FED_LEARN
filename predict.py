"""Score new CIC-IDS2017-style flow CSV rows with a saved project model.

Example from the project folder:
    python predict.py --input new_flows.csv --experiment capture --model fedavg-iid

The model returns an anomaly score and a threshold-based label, not an attack
family classification or a calibrated probability.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from baseline import AE
from federated import Autoencoder, anomaly_scores


EXPERIMENTS = {
    "capture": ("data/processed_capture", "results_capture"),
    "grouped": ("data/processed_grouped", "results_grouped"),
}
MODELS = {
    "centralized": ("centralized.json", "ae_centralized.pt", True),
    "fedavg-iid": ("federated_iid.json", "ae_federated_iid.pt", False),
    "fedavg-feature-skew": (
        "federated_feature-skew.json", "ae_federated_feature-skew.pt", False),
}
for _privacy_partition in ("iid", "feature-skew"):
    for _epsilon in (1, 3, 8):
        _model_key = f"dp-{_privacy_partition}-e{_epsilon}"
        MODELS[_model_key] = (None, None, False)
MODELS["dp-selected"] = (None, None, False)
def load_features(input_path: Path, feature_names: list[str]
                  ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    frame = pd.read_csv(input_path, low_memory=False, encoding="latin1")
    frame.columns = [str(column).strip() for column in frame.columns]
    if frame.empty:
        raise ValueError("The input CSV contains no flow rows.")
    normalized: dict[str, str] = {}
    for column in frame.columns:
        key = column.casefold()
        if key in normalized:
            raise ValueError(f"Duplicate input columns after trimming spaces: {column}")
        normalized[key] = column

    missing = [name for name in feature_names if name.casefold() not in normalized]
    if missing:
        preview = ", ".join(missing[:8])
        suffix = "..." if len(missing) > 8 else ""
        raise ValueError(
            f"Input is missing {len(missing)} required CIC flow feature(s): "
            f"{preview}{suffix}. Provide a CSV with the same 68 flow features used in training.")

    selected_columns = [normalized[name.casefold()] for name in feature_names]
    numeric = frame[selected_columns].apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=np.float64, copy=True)
    valid_rows = np.isfinite(values).all(axis=1)
    if not valid_rows.any():
        raise ValueError("No rows have complete, finite values for all required features.")

    # Keep the exact feature ordering and transform used by Preprocess.py.
    valid_values = values[valid_rows]
    transformed = np.sign(valid_values) * np.log1p(np.abs(valid_values))
    return frame, transformed, valid_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path,
                        help="CSV of new flow rows with the training feature columns")
    parser.add_argument("--output", type=Path,
                        help="Output CSV (default: <input>_predictions.csv)")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-root", type=Path,
                        help="Folder containing processed data and saved results (defaults to project folder)")
    parser.add_argument("--experiment", choices=tuple(EXPERIMENTS), default="capture",
                        help="Use the matching saved scaler and trained model")
    parser.add_argument("--model", choices=tuple(MODELS), default="fedavg-iid")
    parser.add_argument("--threshold", choices=("p95", "f1", "validation-budget"), default="p95",
                        help="validation-budget uses the threshold selected under the saved 10%% validation FPR constraint")
    parser.add_argument("--batch-size", type=int, default=8192)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    project_root = args.project_root.resolve()
    artifact_root = args.output_root.resolve() if args.output_root else project_root
    input_path = args.input.resolve()
    if not input_path.is_file():
        parser.error(f"Input CSV does not exist: {input_path}")
    data_rel, results_rel = EXPERIMENTS[args.experiment]
    is_dp = args.model.startswith("dp-")
    if is_dp and args.experiment != "grouped":
        parser.error("DP models use the grouped experiment; set --experiment grouped")
    if args.threshold == "validation-budget" and args.experiment != "grouped":
        parser.error("The validation-budget threshold is available for the grouped experiment only")
    if is_dp:
        data_rel, results_rel = "data/processed_grouped", "results_dp/grouped"
    data_dir = artifact_root / data_rel
    results_dir = artifact_root / results_rel
    prep_path = data_dir / "preproc.joblib"
    if not prep_path.is_file():
        parser.error(f"Preprocessing file not found: {prep_path}")

    model_json, checkpoint_name, centralized = MODELS[args.model]
    selection_path = artifact_root / "results_dp/grouped/privacy_analysis.json"
    selected_report = None
    if args.model == "dp-selected":
        if not selection_path.is_file():
            parser.error(f"Run privacy_analysis.py first to select a model: {selection_path}")
        selected_report = json.loads(selection_path.read_text(encoding="utf-8"))
        selected = selected_report["protocol"].get("selected_model")
        if not selected:
            parser.error("No DP model met the validation utility target; choose a specific DP model instead")
        selected_path = Path(selected["checkpoint"])
        checkpoint_path = selected_path if selected_path.is_absolute() else artifact_root / selected_path
        metrics_path = checkpoint_path.parent / "metrics.json"
        centralized = False
    elif is_dp:
        parts = args.model.split("-")
        partition, epsilon_part = "-".join(parts[1:-1]), parts[-1]
        epsilon = float(epsilon_part[1:])
        model_dir = results_dir / partition / f"epsilon_{epsilon:g}" / "seed_42"
        metrics_path, checkpoint_path = model_dir / "metrics.json", model_dir / "model.pt"
    else:
        metrics_path = results_dir / model_json
        checkpoint_path = results_dir / checkpoint_name
    if not metrics_path.is_file() or not checkpoint_path.is_file():
        parser.error(f"Saved {args.model} model/results are missing from {results_dir}")

    prep = joblib.load(prep_path)
    feature_names = list(prep["features"])
    scaler = prep["scaler"]
    frame, transformed, valid_rows = load_features(input_path, feature_names)
    # Preserve the fitted feature names so sklearn can validate ordering and
    # avoid warnings when the preprocessor was trained from a DataFrame.
    transformed_frame = pd.DataFrame(transformed, columns=feature_names)
    scaled = np.clip(scaler.transform(transformed_frame), -5, 5).astype(np.float32)

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if centralized:
        metrics = metrics["autoencoder"]
    hidden = tuple(metrics.get("run", {}).get("hidden_sizes", (64, 32, 16)))
    model = AE(len(feature_names)) if centralized else Autoencoder(len(feature_names), hidden=hidden)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    valid_scores = anomaly_scores(model, scaled, torch.device("cpu"), args.batch_size)

    if args.threshold == "validation-budget":
        if selected_report is None:
            if not selection_path.is_file():
                parser.error(f"Run privacy_analysis.py first: {selection_path}")
            selected_report = json.loads(selection_path.read_text(encoding="utf-8"))
        selected_name = (selected_report["protocol"].get("selected_model", {}).get("name")
                         if args.model == "dp-selected" else None)
        if selected_name is None:
            selected_name = ("dp-" + args.model[3:] + "-seed42" if is_dp else
                             ("fedavg-iid" if args.model == "fedavg-iid" else args.model))
        match = next((row for row in selected_report["runs"]
                      if row["model"] == selected_name), None)
        if match is None:
            parser.error(f"No validation-budget threshold recorded for {selected_name}")
        threshold = float(match["validation"]["threshold"])
    elif args.model == "dp-selected":
        threshold = float(metrics[args.threshold]["threshold"])
    else:
        threshold = float(metrics[args.threshold]["threshold"])
    scores = np.full(len(frame), np.nan, dtype=np.float64)
    scores[valid_rows] = valid_scores
    flagged = np.zeros(len(frame), dtype=bool)
    flagged[valid_rows] = valid_scores >= threshold
    output = frame.copy()
    output["anomaly_score"] = scores
    output["anomaly_threshold"] = threshold
    predictions = np.full(len(frame), "not_scored", dtype=object)
    predictions[valid_rows] = np.where(flagged[valid_rows], "suspicious", "likely_benign")
    output["prediction"] = predictions

    output_path = (args.output.resolve() if args.output else
                   input_path.with_name(f"{input_path.stem}_predictions.csv"))
    if output_path == input_path:
        parser.error("Output path must differ from the input CSV path")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(f"Model: {args.model} ({args.experiment} experiment)")
    print(f"Threshold: {args.threshold} = {threshold:.8g}")
    invalid_count = int((~valid_rows).sum())
    print(f"Scored {int(valid_rows.sum()):,} of {len(output):,} rows; "
          f"flagged {int(flagged.sum()):,} as suspicious; "
          f"marked {invalid_count:,} invalid rows not_scored.")
    print(f"Saved predictions: {output_path}")


if __name__ == "__main__":
    main()
