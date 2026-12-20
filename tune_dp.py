"""Validation-only DP-SGD clipping and learning-rate screen at epsilon 8."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_grouped"))
    parser.add_argument("--baseline-results", type=Path, default=Path("results_dp/grouped"))
    parser.add_argument("--out-dir", type=Path, default=Path("results_dp/tuning_epsilon_8"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.seed != 42:
        parser.error("The screen reuses the completed seed-42 baseline; use --seed 42")
    root = args.project_root.resolve()
    data_dir = (root / args.data_dir).resolve()
    baseline_dir = (root / args.baseline_results).resolve()
    out_dir = (root / args.out_dir).resolve()
    if not (data_dir / "train.parquet").is_file() or not (data_dir / "val.parquet").is_file():
        parser.error(f"Training/validation splits not found under {data_dir}")

    baseline_report_path = baseline_dir / "privacy_analysis.json"
    baseline_metrics_path = baseline_dir / "iid/epsilon_8/seed_42/metrics.json"
    if not baseline_report_path.is_file() or not baseline_metrics_path.is_file():
        parser.error("Completed epsilon-8 baseline results are required")
    baseline_report = json.loads(baseline_report_path.read_text(encoding="utf-8"))
    baseline_row = next(row for row in baseline_report["runs"]
                        if row["model"] == f"dp-iid-e8-seed{args.seed}")
    baseline_metrics = json.loads(baseline_metrics_path.read_text(encoding="utf-8"))

    rows = [{
        "config": "clip_1_lr_0.001_existing_baseline",
        "max_grad_norm": 1.0,
        "learning_rate": 0.001,
        "seed": args.seed,
        "validation_macro_attack_recall": baseline_row["validation"]["macro_attack_recall"],
        "validation_attack_recall": baseline_row["validation"]["attack_recall"],
        "validation_fpr": baseline_row["validation"]["fpr"],
        "threshold": baseline_row["validation"]["threshold"],
        "epsilon_spent_max_client": baseline_metrics["privacy"]["epsilon_spent_max_client"],
        "checkpoint": str((baseline_dir / "iid/epsilon_8/seed_42/model.pt").resolve()),
        "source": "completed epsilon 8 baseline sweep",
    }]

    trainer = root / "federated_dp.py"
    configurations = [(clip, lr) for clip in (0.5, 1.0, 2.0)
                      for lr in (5e-4, 1e-3)
                      if not (clip == 1.0 and lr == 1e-3)]
    for clip, learning_rate in configurations:
        config = f"clip_{clip:g}_lr_{learning_rate:g}"
        config_dir = out_dir / config
        run_dir = config_dir / "iid" / "epsilon_8" / f"seed_{args.seed}"
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.is_file():
            command = [sys.executable, "-u", str(trainer),
                       "--data-dir", str(data_dir), "--out-dir", str(config_dir),
                       "--partition", "iid", "--epsilon", "8", "--seed", str(args.seed),
                       "--learning-rate", str(learning_rate), "--max-grad-norm", str(clip),
                       "--validation-only", "--device", args.device]
            print(f"Starting {config}; test split is not loaded", flush=True)
            subprocess.run(command, cwd=root, check=True)
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        validation = metrics["validation_tuning"]
        rows.append({
            "config": config,
            "max_grad_norm": clip,
            "learning_rate": learning_rate,
            "seed": args.seed,
            "validation_macro_attack_recall": validation["macro_attack_recall"],
            "validation_attack_recall": validation["attack_recall"],
            "validation_fpr": validation["fpr"],
            "threshold": validation["threshold"],
            "epsilon_spent_max_client": metrics["privacy"]["epsilon_spent_max_client"],
            "checkpoint": str((run_dir / "model.pt").resolve()),
            "source": "validation-only DP training",
        })
        print(f"{config}: validation macro recall="
              f"{validation['macro_attack_recall']:.4f}; "
              f"FPR={validation['fpr']:.4f}; "
              f"epsilon={metrics['privacy']['epsilon_spent_max_client']:.4f}", flush=True)

    # Select only from the validation FPR-constrained score; test metrics are
    # deliberately absent from this screen.
    best = max(rows, key=lambda row: (row["validation_macro_attack_recall"],
                                      -row["validation_fpr"], -row["max_grad_norm"]))
    result = {
        "protocol": {
            "epsilon": 8,
            "seed": args.seed,
            "validation_fpr_cap": 0.10,
            "selection_metric": "validation macro attack recall",
            "test_split_loaded_or_used": False,
            "status": "single-seed screening; repeat finalist with three seeds before final reporting",
            "existing_baseline_reused": True,
        },
        "runs": rows,
        "best_validation_config": best,
        "next_step": "Repeat the selected configuration across seeds 42, 43, and 44; only then report its locked test result.",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tuning_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (out_dir / "tuning_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Best validation configuration: {best['config']} "
          f"(macro recall={best['validation_macro_attack_recall']:.4f})", flush=True)
    print(f"Saved {out_dir / 'tuning_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
