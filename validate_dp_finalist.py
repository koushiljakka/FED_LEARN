"""Repeat the validation-selected DP-SGD finalist across three seeds."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_grouped"))
    parser.add_argument("--baseline-results", type=Path, default=Path("results_dp/grouped"))
    parser.add_argument("--screen-dir", type=Path, default=Path("results_dp/tuning_epsilon_8"))
    parser.add_argument("--out-dir", type=Path, default=Path("results_dp/tuning_epsilon_8/finalist"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if 42 not in args.seeds:
        parser.error("Seed 42 is the predesignated checkpoint from the validation screen")
    root = args.project_root.resolve()
    data_dir = (root / args.data_dir).resolve()
    baseline_dir = (root / args.baseline_results).resolve()
    screen_dir = (root / args.screen_dir).resolve()
    out_dir = (root / args.out_dir).resolve()
    screen_path = screen_dir / "tuning_summary.json"
    baseline_path = baseline_dir / "privacy_analysis.json"
    if not screen_path.is_file() or not baseline_path.is_file():
        parser.error("The completed validation screen and baseline privacy report are required")
    screen = json.loads(screen_path.read_text(encoding="utf-8"))
    chosen = screen["best_validation_config"]
    clip, learning_rate = float(chosen["max_grad_norm"]), float(chosen["learning_rate"])
    if chosen["config"] == "clip_1_lr_0.001_existing_baseline":
        seed42_dir = baseline_dir / "iid/epsilon_8/seed_42"
    else:
        seed42_dir = screen_dir / chosen["config"] / "iid/epsilon_8/seed_42"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    target = baseline["protocol"]["baseline_validation_macro_recall_mean"] - 0.05

    rows = []
    for seed in args.seeds:
        run_dir = (seed42_dir if seed == 42 else
                   out_dir / "iid" / "epsilon_8" / f"seed_{seed}")
        metrics_path = run_dir / "metrics.json"
        if seed != 42 and not metrics_path.is_file():
            command = [sys.executable, "-u", str(root / "federated_dp.py"),
                       "--data-dir", str(data_dir), "--out-dir", str(out_dir),
                       "--partition", "iid", "--epsilon", "8", "--seed", str(seed),
                       "--learning-rate", str(learning_rate), "--max-grad-norm", str(clip),
                       "--validation-only", "--device", args.device]
            print(f"Training finalist seed {seed}; test split is not loaded", flush=True)
            subprocess.run(command, cwd=root, check=True)
        if not metrics_path.is_file():
            raise FileNotFoundError(f"Missing validation metrics: {metrics_path}")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        val = (metrics.get("validation_tuning") or {}).copy()
        if not val:
            # Seed 42 came from the screen artifact and stores the same metric.
            raise ValueError(f"{metrics_path} does not contain validation-only metrics")
        row = {
            "seed": seed,
            "validation_macro_attack_recall": val["macro_attack_recall"],
            "validation_attack_recall": val["attack_recall"],
            "validation_fpr": val["fpr"],
            "threshold": val["threshold"],
            "epsilon_spent_max_client": metrics["privacy"]["epsilon_spent_max_client"],
            "checkpoint": str((run_dir / "model.pt").resolve()),
        }
        rows.append(row)
        print(f"seed {seed}: validation macro recall={row['validation_macro_attack_recall']:.4f}, "
              f"FPR={row['validation_fpr']:.4f}, "
              f"epsilon={row['epsilon_spent_max_client']:.4f}", flush=True)

    scores = [row["validation_macro_attack_recall"] for row in rows]
    mean_score = statistics.mean(scores)
    summary = {
        "protocol": {
            "epsilon": 8,
            "max_grad_norm": clip,
            "learning_rate": learning_rate,
            "validation_fpr_cap": 0.10,
            "baseline_validation_macro_attack_recall_mean": target + 0.05,
            "required_validation_macro_attack_recall": target,
            "validation_macro_attack_recall_mean": mean_score,
            "validation_macro_attack_recall_sd": statistics.stdev(scores) if len(scores) > 1 else 0.0,
            "meets_utility_target": mean_score >= target,
            "test_split_loaded_or_used": False,
            "seeds": args.seeds,
        },
        "runs": rows,
        "next_step": ("Evaluate the predesignated seed-42 checkpoint once on the held-out test split."
                      if mean_score >= target else
                      "No model selected: try another validation-only tuning round or report the measured privacy-utility gap."),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "finalist_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "finalist_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Mean validation macro recall={mean_score:.4f}; target={target:.4f}; "
          f"meets target={mean_score >= target}", flush=True)
    print(f"Saved {out_dir / 'finalist_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
