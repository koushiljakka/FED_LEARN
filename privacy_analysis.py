"""Select privacy/utility operating points using validation data only."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from baseline import AE
from federated import Autoencoder, anomaly_scores, load_split


def threshold_at_fpr(scores: np.ndarray, labels: np.ndarray,
                     attack_types: np.ndarray, max_fpr: float = 0.10
                     ) -> tuple[float, float]:
    benign = scores[labels == 0]
    if not len(benign):
        raise ValueError("Validation split has no benign rows")
    # Use a dense quantile grid, then choose maximum macro recall while
    # respecting the false-positive budget. All attack labels are validation-only.
    candidates = np.unique(np.quantile(scores, np.linspace(0, 1, 2001)))
    candidates = candidates[::-1]
    sorted_benign = np.sort(benign)
    fpr = (len(benign) - np.searchsorted(sorted_benign, candidates, side="left")) / len(benign)
    attack_names = sorted(set(attack_types[labels == 1]))
    attack_score_groups = [np.sort(scores[(labels == 1) & (attack_types == name)])
                           for name in attack_names]
    best = None
    for threshold, benign_fpr in zip(candidates, fpr):
        if benign_fpr > max_fpr:
            continue
        recalls = [(len(group) - np.searchsorted(group, threshold, side="left")) / len(group)
                   for group in attack_score_groups if len(group)]
        macro = float(np.mean(recalls)) if recalls else 0.0
        key = (macro, -float(benign_fpr), float(threshold))
        if best is None or key > best[0]:
            best = (key, float(threshold), float(benign_fpr))
    if best is None:
        raise RuntimeError("Could not find a validation threshold within FPR budget")
    return best[1], best[2]


def evaluate_threshold(scores: np.ndarray, labels: np.ndarray,
                       attack_types: np.ndarray, threshold: float) -> dict:
    pred = scores >= threshold
    benign = labels == 0
    attacks = labels == 1
    recalls = {name: float(pred[attack_types == name].mean())
               for name in sorted(set(attack_types[attacks]))
               if np.any(attack_types == name)}
    return {
        "threshold": float(threshold),
        "fpr": float(pred[benign].mean()) if benign.any() else None,
        "attack_recall": float(pred[attacks].mean()) if attacks.any() else None,
        "macro_attack_recall": float(np.mean(list(recalls.values()))) if recalls else None,
        "per_attack_recall": recalls,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_grouped"))
    parser.add_argument("--results-dir", type=Path, default=Path("results_grouped"))
    parser.add_argument("--dp-dir", type=Path, default=Path("results_dp/grouped"))
    parser.add_argument("--out-dir", type=Path, default=Path("results_dp/grouped"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--max-validation-fpr", type=float, default=0.10)
    parser.add_argument("--utility-tolerance", type=float, default=0.05)
    args = parser.parse_args()
    root = args.project_root.resolve()
    data_dir = (root / args.data_dir).resolve()
    results_dir = (root / args.results_dir).resolve()
    dp_dir = (root / args.dp_dir).resolve()
    out_dir = (root / args.out_dir).resolve()
    _, _, _ = load_split(data_dir / "train.parquet")
    x_val, y_val, types_val = load_split(data_dir / "val.parquet")
    x_test, y_test, types_test = load_split(data_dir / "test.parquet")
    device = torch.device("cpu")

    specs = [("centralized", results_dir / "ae_centralized.pt", AE),
             ("fedavg-iid", results_dir / "ae_federated_iid.pt", Autoencoder),
             ("fedavg-feature-skew", results_dir / "ae_federated_feature-skew.pt", Autoencoder)]
    for epsilon in (1, 3, 8):
        for seed in args.seeds:
            specs.append((f"dp-iid-e{epsilon}-seed{seed}",
                          dp_dir / "iid" / f"epsilon_{epsilon}" / f"seed_{seed}" / "model.pt",
                          Autoencoder))
    for seed in args.seeds:
        specs.append((f"dp-feature-skew-e3-seed{seed}",
                      dp_dir / "feature-skew" / "epsilon_3" / f"seed_{seed}" / "model.pt",
                      Autoencoder))

    rows = []
    dp_secure_states = []
    for name, model_path, model_type in specs:
        if not model_path.is_file():
            print(f"skip {name}: model not found at {model_path}")
            continue
        model = model_type(x_val.shape[1]).to(device)
        model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        val_scores = anomaly_scores(model, x_val, device, 8192)
        test_scores = anomaly_scores(model, x_test, device, 8192)
        threshold, val_fpr = threshold_at_fpr(val_scores, y_val, types_val,
                                               args.max_validation_fpr)
        row = {
            "model": name,
            "validation": evaluate_threshold(val_scores, y_val, types_val, threshold),
            "test": evaluate_threshold(test_scores, y_test, types_test, threshold),
        }
        row["validation"]["fpr"] = val_fpr
        if name.startswith("dp-"):
            row["epsilon"] = int(name.split("-e")[1].split("-")[0])
            row["seed"] = int(name.rsplit("seed", 1)[1])
            metrics_path = model_path.parent / "metrics.json"
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            privacy = metrics.get("privacy", {})
            secure = bool(privacy.get("cryptographic_rng_enabled", False))
            row["cryptographic_rng_enabled"] = secure
            row["record_level_dp_sgd_on_fixed_preprocessed_inputs"] = bool(
                privacy.get("record_level_dp_sgd_on_fixed_preprocessed_inputs", False))
            row["end_to_end_record_level_guarantee"] = bool(
                privacy.get("end_to_end_record_level_guarantee", False))
            row["preprocessing_included_in_accounting"] = bool(
                privacy.get("preprocessing_included_in_accounting", False))
            dp_secure_states.append(secure)
        rows.append(row)
        print(f"{name}: validation macro recall="
              f"{row['validation']['macro_attack_recall']:.4f}, "
              f"val FPR={val_fpr:.4f}; test macro recall="
              f"{row['test']['macro_attack_recall']:.4f}, "
              f"test FPR={row['test']['fpr']:.4f}", flush=True)

    by_name = {row["model"]: row for row in rows}
    baseline_names = ["centralized", "fedavg-iid", "fedavg-feature-skew"]
    baseline_values = [by_name[name]["validation"]["macro_attack_recall"]
                       for name in baseline_names if name in by_name]
    baseline_mean = float(np.mean(baseline_values)) if baseline_values else None
    epsilon_results = {}
    selected = None
    if baseline_mean is not None:
        for epsilon in (1, 3, 8):
            candidates = [row["validation"]["macro_attack_recall"] for row in rows
                          if row["model"].startswith(f"dp-iid-e{epsilon}-")]
            epsilon_results[str(epsilon)] = {
                "mean_validation_macro_attack_recall": float(np.mean(candidates)) if candidates else None,
                "runs": len(candidates),
                "within_tolerance": bool(candidates and
                    np.mean(candidates) >= baseline_mean - args.utility_tolerance),
            }
            if selected is None and epsilon_results[str(epsilon)]["within_tolerance"]:
                selected = epsilon

    selected_model = None
    if selected is not None:
        eligible = [row for row in rows
                    if row["model"].startswith(f"dp-iid-e{selected}-")]
        if eligible:
            # Use the predesignated seed 42 checkpoint rather than selecting
            # the luckiest run from the validation scores.
            best = next((row for row in eligible if row.get("seed") == 42),
                        min(eligible, key=lambda row: row.get("seed", 0)))
            selected_model = {
                "name": best["model"],
                "checkpoint": str((dp_dir / "iid" / f"epsilon_{selected}" /
                                    f"seed_{best['seed']}" / "model.pt").resolve()),
                "threshold": best["validation"]["threshold"],
                "seed": best["seed"],
                "validation_macro_attack_recall": best["validation"]["macro_attack_recall"],
                "validation_fpr": best["validation"]["fpr"],
            }

    all_dp_secure = bool(dp_secure_states) and all(dp_secure_states)
    report = {
        "protocol": {
            "validation_threshold": "maximize macro attack recall subject to validation benign FPR budget",
            "maximum_validation_fpr": args.max_validation_fpr,
            "utility_tolerance": args.utility_tolerance,
            "baseline_validation_macro_recall_mean": baseline_mean,
            "selection_rule": "lowest IID DP epsilon within utility tolerance of mean centralized and non-private FedAvg validation macro recall",
            "selected_epsilon": selected,
            "selected_model": selected_model,
            "test_set_used_for_selection": False,
            "cryptographic_rng_enabled": all_dp_secure,
            "end_to_end_record_level_guarantee": False,
            "preprocessing_included_in_accounting": False,
            "privacy_scope": ("The RDP accountant covers DP-SGD training conditional on the fixed "
                              "preprocessed tensors and IID routing only. It does not account for "
                              "data-dependent preprocessing or release of preprocessing artifacts."),
            "privacy_security_status": ("All included DP runs used Opacus secure mode for DP-SGD; "
                                        "end-to-end privacy is not established."
                                        if all_dp_secure else
                                        "At least one included DP run did not use Opacus secure mode; "
                                        "end-to-end privacy is not established."),
        },
        "runs": rows,
        "iid_epsilon_summary": epsilon_results,
        "caveat": ("One CIC-IDS2017 grouped split; DP runs share data and are not independent datasets. "
                   "The accountant excludes data-dependent preprocessing and preprocessing-artifact release; "
                   "secure aggregation is not implemented."),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "privacy_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    flat = []
    for row in rows:
        flat.append({"model": row["model"], "epsilon": row.get("epsilon"), "seed": row.get("seed"),
                     "cryptographic_rng_enabled": row.get("cryptographic_rng_enabled"),
                     "record_level_dp_sgd_on_fixed_preprocessed_inputs": row.get(
                         "record_level_dp_sgd_on_fixed_preprocessed_inputs"),
                     "end_to_end_record_level_guarantee": row.get("end_to_end_record_level_guarantee"),
                     "preprocessing_included_in_accounting": row.get(
                         "preprocessing_included_in_accounting"),
                     "validation_macro_attack_recall": row["validation"]["macro_attack_recall"],
                     "validation_fpr": row["validation"]["fpr"],
                     "test_macro_attack_recall": row["test"]["macro_attack_recall"],
                     "test_attack_recall": row["test"]["attack_recall"],
                     "test_fpr": row["test"]["fpr"], "threshold": row["validation"]["threshold"]})
    if flat:
        with (out_dir / "privacy_analysis.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
    print(f"selected epsilon: {selected if selected is not None else 'none met the utility target'}")
    print(f"saved {out_dir / 'privacy_analysis.json'}")


if __name__ == "__main__":
    main()
