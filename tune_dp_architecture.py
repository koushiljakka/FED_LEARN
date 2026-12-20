"""Validation-only screen of three DP autoencoder widths."""
import json
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
base_path = (root / "results_dp/tuning_epsilon_8/clip_0.5_lr_0.0005/iid/epsilon_8/seed_42/metrics.json")
if not base_path.is_file():
    raise SystemExit(f"Baseline metrics not found: {base_path}")
base = json.loads(base_path.read_text(encoding="utf-8"))
out = root / "results_dp/tuning_architecture"
rows = []
configs = [
    ("baseline", [64, 32, 16], base,
     root / "results_dp/tuning_epsilon_8/clip_0.5_lr_0.0005/iid/epsilon_8/seed_42"),
    ("compact", [32, 16, 8], None,
     out / "compact/iid/epsilon_8/seed_42"),
    ("wide", [128, 64, 32], None,
     out / "wide/iid/epsilon_8/seed_42"),
]
for name, hidden, metrics, run_dir in configs:
    if metrics is None:
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.is_file():
            command = [
                sys.executable, "-u", str(root / "federated_dp.py"),
                "--data-dir", str(root / "data/processed_grouped"),
                "--out-dir", str(out / name),
                "--partition", "iid", "--epsilon", "8", "--seed", "42",
                "--architecture", name, "--rounds", "5", "--local-epochs", "3",
                "--batch-size", "512", "--learning-rate", "0.0005",
                "--max-grad-norm", "0.5", "--reconstruction-loss", "mse",
                "--validation-only", "--device", "auto",
            ]
            print(f"Training {name} architecture; test split is not loaded", flush=True)
            subprocess.run(command, cwd=root, check=True)
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    validation = metrics["validation_tuning"]
    rows.append({
        "architecture": name,
        "hidden_sizes": hidden,
        "seed": 42,
        "rounds": 5,
        "local_epochs": 3,
        "batch_size": 512,
        "learning_rate": 0.0005,
        "max_grad_norm": 0.5,
        "epsilon_spent_max_client": metrics["privacy"]["epsilon_spent_max_client"],
        "validation_macro_attack_recall": validation["macro_attack_recall"],
        "validation_attack_recall": validation["attack_recall"],
        "validation_fpr": validation["fpr"],
        "threshold": validation["threshold"],
        "held_out_test_loaded_or_used": False,
        "checkpoint": str((run_dir / "model.pt").resolve()),
    })
    print(f"{name}: macro recall={validation['macro_attack_recall']:.4f}, "
          f"FPR={validation['fpr']:.4f}", flush=True)
best = max(rows, key=lambda row: row["validation_macro_attack_recall"])
report = {
    "protocol": {
        "seed": 42,
        "epsilon": 8,
        "validation_fpr_cap": 0.10,
        "rounds": 5,
        "local_epochs": 3,
        "batch_size": 512,
        "learning_rate": 0.0005,
        "max_grad_norm": 0.5,
        "held_out_test_loaded_or_used": False,
    },
    "runs": rows,
    "best_validation_config": best,
    "status": "single-seed validation screen; repeat any finalist across seeds before test evaluation",
}
out.mkdir(parents=True, exist_ok=True)
(out / "architecture_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(f"Best validation architecture: {best['architecture']} {best['hidden_sizes']}; "
      f"macro recall={best['validation_macro_attack_recall']:.4f}", flush=True)
print(f"Saved {out / 'architecture_summary.json'}", flush=True)
