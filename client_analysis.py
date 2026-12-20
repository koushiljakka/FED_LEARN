"""Evaluate saved models on synthetic client-level test partitions."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch import nn

from federated import (Autoencoder, anomaly_scores, partition_feature_skew,
                       partition_iid)


class CentralizedAutoencoder(nn.Module):
    """Autoencoder with the centralized baseline's checkpoint key names."""

    def __init__(self, n_features: int, hidden: tuple[int, ...] = (64, 32, 16)):
        super().__init__()
        dims = [n_features, *hidden]
        enc: list[nn.Module] = []
        for left, right in zip(dims, dims[1:]):
            enc.extend((nn.Linear(left, right), nn.ReLU()))
        reverse = dims[::-1]
        dec: list[nn.Module] = []
        for i, (left, right) in enumerate(zip(reverse, reverse[1:])):
            dec.append(nn.Linear(left, right))
            if i < len(reverse) - 2:
                dec.append(nn.ReLU())
        self.enc, self.dec = nn.Sequential(*enc), nn.Sequential(*dec)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dec(self.enc(x))


def load_split(path: Path):
    frame = pd.read_parquet(path)
    features = frame.drop(columns=["attack_type", "is_attack"]).to_numpy(
        dtype=np.float32, copy=True)
    return (features, frame["is_attack"].to_numpy(dtype=np.int8),
            frame["attack_type"].astype(str).to_numpy())


def local_metrics(scores: np.ndarray, labels: np.ndarray, attack_types: np.ndarray,
                  threshold: float) -> dict:
    prediction = (scores >= threshold).astype(np.int8)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, prediction, average="binary", zero_division=0)
    benign = labels == 0
    result = {
        "test_rows": int(len(labels)),
        "attack_prevalence": float(labels.mean()),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(prediction[benign].mean()) if benign.any() else None,
        "per_attack_recall": {},
    }
    for name in sorted(set(attack_types) - {"BENIGN"}):
        mask = attack_types == name
        result["per_attack_recall"][name] = {
            "n": int(mask.sum()),
            "recall": float(prediction[mask].mean()),
        }
    return result


def build_model(kind: str, n_features: int, checkpoint: Path) -> nn.Module:
    model: nn.Module = (CentralizedAutoencoder(n_features) if kind.startswith("centralized")
                        else Autoencoder(n_features))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def main(data_dir: Path, results_dir: Path, out_dir: Path,
         n_clients: int, alpha: float, seed: int) -> None:
    x_test, y_test, types_test = load_split(data_dir / "test.parquet")
    iid_indices = partition_iid(len(x_test), n_clients, seed)
    skew_indices = partition_feature_skew(x_test, n_clients, alpha, seed)
    test_partitions = {"iid": iid_indices, "feature_skew": skew_indices}

    central_results = json.loads((results_dir / "centralized.json").read_text(encoding="utf-8"))
    iid_results = json.loads((results_dir / "federated_iid.json").read_text(encoding="utf-8"))
    skew_results = json.loads((results_dir / "federated_feature-skew.json").read_text(encoding="utf-8"))
    models = {
        "centralized_autoencoder": {
            "checkpoint": results_dir / "ae_centralized.pt",
            "threshold": central_results["autoencoder"]["p95"]["threshold"],
        },
        "fedavg_iid": {
            "checkpoint": results_dir / "ae_federated_iid.pt",
            "threshold": iid_results["p95"]["threshold"],
        },
        "fedavg_feature_skew": {
            "checkpoint": results_dir / "ae_federated_feature-skew.pt",
            "threshold": skew_results["p95"]["threshold"],
        },
    }
    device = torch.device("cpu")
    output_models: dict[str, dict] = {}
    csv_rows: list[dict] = []
    for model_name, config in models.items():
        model = build_model(model_name, x_test.shape[1], config["checkpoint"])
        scores = anomaly_scores(model, x_test, device, 8192)
        model_result = {
            "threshold": float(config["threshold"]),
            "test_partitions": {},
        }
        for partition_name, index_parts in test_partitions.items():
            client_results = []
            for client_id, indices in enumerate(index_parts, start=1):
                metrics = local_metrics(scores[indices], y_test[indices],
                                        types_test[indices], config["threshold"])
                client_result = {"client": f"client_{client_id}", **metrics}
                client_results.append(client_result)
                csv_rows.append({
                    "model": model_name,
                    "test_partition": partition_name,
                    "client": f"client_{client_id}",
                    "test_rows": metrics["test_rows"],
                    "attack_prevalence": metrics["attack_prevalence"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "fpr": metrics["fpr"],
                    "per_attack_recall_json": json.dumps(metrics["per_attack_recall"],
                                                         sort_keys=True),
                })
            model_result["test_partitions"][partition_name] = client_results
        output_models[model_name] = model_result

    output = {
        "protocol": {
            "clients": n_clients,
            "threshold": "model-specific benign-validation p95 threshold",
            "iid_test_partition": "random balanced partition of the global test rows",
            "feature_skew_test_partition": (
                "synthetic random-projection bins allocated with a Dirichlet "
                f"distribution (alpha={alpha})"
            ),
            "seed": seed,
            "note": (
                "These are synthetic test partitions, not measurements from "
                "real organizations or separate client-owned capture data."
            ),
        },
        "models": output_models,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "client_metrics.json").write_text(json.dumps(output, indent=2),
                                                  encoding="utf-8")
    csv_path = out_dir / "client_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"saved {out_dir / 'client_metrics.json'} and {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_grouped"))
    parser.add_argument("--results-dir", type=Path, default=Path("results_grouped"))
    parser.add_argument("--out-dir", type=Path, default=Path("results_grouped"))
    parser.add_argument("--clients", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.data_dir, args.results_dir, args.out_dir,
         args.clients, args.alpha, args.seed)
