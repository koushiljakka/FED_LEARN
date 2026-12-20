"""Generate course-project detection and training-cost figures."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results_grouped"))
    parser.add_argument("--out-dir", type=Path, default=Path("results_grouped/plots"))
    args = parser.parse_args()
    results_dir = args.results_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    comparison = read_json(results_dir / "comparison.json")["models"]
    central = read_json(results_dir / "centralized.json")
    iid = read_json(results_dir / "federated_iid.json")
    skew = read_json(results_dir / "federated_feature-skew.json")

    main_models = [
        ("Centralized AE", comparison["centralized_autoencoder"]),
        ("FedAvg IID", comparison["fedavg_iid"]),
        ("FedAvg feature-skew", comparison["fedavg_feature_skew"]),
    ]
    metric_labels = ["Precision", "Recall", "F1", "FPR", "ROC-AUC"]
    metric_keys = ["precision", "recall", "f1", "fpr", "roc_auc"]
    x = np.arange(len(metric_labels))
    width = 0.24
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    for i, (name, report) in enumerate(main_models):
        p95 = report["p95"]
        values = [p95[key] for key in metric_keys[:4]] + [report["roc_auc"]]
        bars = ax.bar(x + (i - 1) * width, values, width, label=name)
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    ax.set_title("Detection performance on the grouped test split")
    ax.set_ylabel("Score (0 to 1)")
    ax.set_xticks(x, metric_labels)
    ax.set_ylim(0, 1.12)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(out_dir / "detection_metrics.png", dpi=180)
    plt.close(fig)

    fl_runs = [iid["run"], skew["run"]]
    train_seconds = [
        float(central["run"]["autoencoder_training_seconds"]),
        float(sum(row["round_seconds"] for row in iid["round_history"])),
        float(sum(row["round_seconds"] for row in skew["round_history"])),
    ]
    model_labels = ["Centralized AE", "FedAvg IID", "FedAvg feature-skew"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    bars = axes[0].bar(model_labels, train_seconds, color=["#4C78A8", "#F58518", "#54A24B"])
    axes[0].bar_label(bars, fmt="%.0f s", padding=3)
    axes[0].set_title("Model training time")
    axes[0].set_ylabel("Seconds, training only")
    axes[0].tick_params(axis="x", rotation=18)
    axes[0].grid(axis="y", alpha=0.25)
    comm_mb = [run["total_communication_bytes_estimate"] / 1_000_000 for run in fl_runs]
    bars = axes[1].bar(["FedAvg IID", "FedAvg feature-skew"], comm_mb,
                       color=["#F58518", "#54A24B"])
    axes[1].bar_label(bars, fmt="%.2f MB", padding=3)
    axes[1].set_title("Estimated model communication")
    axes[1].set_ylabel("Upload + download (MB)")
    axes[1].tick_params(axis="x", rotation=18)
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Training cost; communication excludes transport overhead")
    fig.savefig(out_dir / "training_communication.png", dpi=180)
    plt.close(fig)

    attack_names = list(comparison["fedavg_iid"]["per_attack"])
    attack_models = [
        ("Centralized AE", comparison["centralized_autoencoder"]),
        ("FedAvg IID", comparison["fedavg_iid"]),
        ("FedAvg feature-skew", comparison["fedavg_feature_skew"]),
    ]
    recall = np.array([[report["per_attack"][attack]["recall_p95"]
                        for attack in attack_names]
                       for _, report in attack_models])
    fig, ax = plt.subplots(figsize=(15, 4.8), layout="constrained")
    im = ax.imshow(recall, aspect="auto", vmin=0, vmax=1, cmap="viridis")
    ax.set_title("Per-attack recall at each model's validation-selected p95 threshold")
    ax.set_yticks(np.arange(len(attack_models)), [name for name, _ in attack_models])
    ax.set_xticks(np.arange(len(attack_names)), attack_names, rotation=45, ha="right")
    ax.set_xlabel("Attack family")
    ax.set_ylabel("Model")
    colorbar = fig.colorbar(im, ax=ax)
    colorbar.set_label("Recall")
    fig.savefig(out_dir / "per_attack_recall.png", dpi=180)
    plt.close(fig)

    summary = {
        "source_results": str(results_dir),
        "threshold": "benign validation p95",
        "test_split_used_for_final_metrics": True,
        "figures": ["detection_metrics.png", "training_communication.png", "per_attack_recall.png"],
        "training_time_scope": "sum of federated training rounds and centralized model-fit time; excludes evaluation",
        "communication_scope": "float32 model weights uploaded and downloaded; excludes transport overhead",
    }
    (out_dir / "plot_metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved project graphs and metadata to {out_dir}")


if __name__ == "__main__":
    main()
