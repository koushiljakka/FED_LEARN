"""Federated autoencoder anomaly detection with weighted FedAvg.

This is a single-machine simulation: each client owns a disjoint partition of
the benign training rows, trains locally, and sends its model weights to a
server. It does not claim differential privacy or secure aggregation.

Example (run from this directory):
    python federated.py --data-dir data/processed_grouped --out-dir results_grouped
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
LABEL_COLUMNS = {"attack_type", "is_attack"}


class Autoencoder(nn.Module):
    """Architecture matched to the project's centralized baseline."""

    def __init__(self, n_features: int, hidden: tuple[int, ...] = (64, 32, 16)):
        super().__init__()
        dims = [n_features, *hidden]
        encoder: list[nn.Module] = []
        for left, right in zip(dims, dims[1:]):
            encoder.extend((nn.Linear(left, right), nn.ReLU()))
        reverse = dims[::-1]
        decoder: list[nn.Module] = []
        for i, (left, right) in enumerate(zip(reverse, reverse[1:])):
            decoder.append(nn.Linear(left, right))
            if i < len(reverse) - 2:
                decoder.append(nn.ReLU())
        self.encoder = nn.Sequential(*encoder)
        self.decoder = nn.Sequential(*decoder)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def load_split(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame = pd.read_parquet(path)
    missing = LABEL_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    # Copy because Arrow-backed parquet arrays can be read-only, while torch
    # expects a writable NumPy buffer when converting batches.
    features = frame.drop(columns=sorted(LABEL_COLUMNS)).to_numpy(
        dtype=np.float32, copy=True)
    labels = frame["is_attack"].to_numpy(dtype=np.int8)
    attack_types = frame["attack_type"].astype(str).to_numpy()
    if not np.isfinite(features).all():
        raise ValueError(f"Non-finite feature values found in {path}")
    return features, labels, attack_types


def partition_iid(n_rows: int, n_clients: int, seed: int) -> list[np.ndarray]:
    indices = np.random.default_rng(seed).permutation(n_rows)
    return [p.astype(np.int64) for p in np.array_split(indices, n_clients)]


def partition_feature_skew(x: np.ndarray, n_clients: int, alpha: float,
                           seed: int, n_bins: int = 20) -> list[np.ndarray]:
    """Dirichlet-allocate projection bins to simulate feature-shifted clients.

    Only benign training features are used. A fixed random projection produces
    bins, and each bin is divided among clients using a Dirichlet draw. Lower
    alpha creates more uneven feature distributions. This is a controlled
    simulation, not a reconstruction of real organizations' traffic.
    """
    if alpha <= 0:
        raise ValueError("--alpha must be positive")
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=x.shape[1]).astype(np.float32)
    direction /= np.linalg.norm(direction) + 1e-12
    projection = x @ direction
    edges = np.unique(np.quantile(projection, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return partition_iid(len(x), n_clients, seed)
    bin_ids = np.clip(np.digitize(projection, edges[1:-1]), 0, len(edges) - 2)
    buckets = [np.flatnonzero(bin_ids == b) for b in range(len(edges) - 1)]
    client_parts: list[list[np.ndarray]] = [[] for _ in range(n_clients)]
    for bucket in buckets:
        if len(bucket) == 0:
            continue
        proportions = rng.dirichlet(np.full(n_clients, alpha))
        counts = rng.multinomial(len(bucket), proportions)
        shuffled = rng.permutation(bucket)
        cuts = np.cumsum(counts)[:-1]
        for client_id, part in enumerate(np.split(shuffled, cuts)):
            if len(part):
                client_parts[client_id].append(part)
    result = [np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
              for parts in client_parts]
    # Extremely skewed draws can leave a client empty. Move one row from the
    # largest client so every simulated client participates in every round.
    for empty_id in [i for i, part in enumerate(result) if len(part) == 0]:
        donor_id = int(np.argmax([len(part) for part in result]))
        donor = result[donor_id]
        result[empty_id] = donor[-1:]
        result[donor_id] = donor[:-1]
    return result


def anomaly_scores(model: nn.Module, x: np.ndarray, device: torch.device,
                   batch_size: int) -> np.ndarray:
    model.eval()
    scores: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[start:start + batch_size]).to(device)
            scores.append(((model(batch) - batch) ** 2).mean(dim=1).cpu().numpy())
    return np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)


def local_train(global_state: dict[str, torch.Tensor], x_client: np.ndarray,
                n_features: int, epochs: int, batch_size: int, learning_rate: float,
                device: torch.device, seed: int) -> tuple[dict[str, torch.Tensor], float]:
    torch.manual_seed(seed)
    model = Autoencoder(n_features).to(device)
    model.load_state_dict(global_state)
    dataset = TensorDataset(torch.from_numpy(x_client))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    weighted_loss = 0.0
    for _ in range(epochs):
        model.train()
        for (batch,) in loader:
            batch = batch.to(device)
            loss = ((model(batch) - batch) ** 2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            weighted_loss += loss.item() * len(batch)
    return ({key: value.detach().cpu().clone()
             for key, value in model.state_dict().items()},
            weighted_loss / (len(x_client) * epochs))


def fedavg(states: Iterable[dict[str, torch.Tensor]],
           sizes: list[int]) -> dict[str, torch.Tensor]:
    state_list = list(states)
    total = sum(sizes)
    if len(state_list) != len(sizes) or total == 0:
        raise ValueError("FedAvg requires a non-empty state from every client")
    averaged: dict[str, torch.Tensor] = {}
    for key in state_list[0]:
        averaged[key] = sum((state[key] * (size / total)
                             for state, size in zip(state_list, sizes)),
                            torch.zeros_like(state_list[0][key]))
    return averaged


def evaluate(model: nn.Module, s_val: np.ndarray, y_val: np.ndarray,
             s_test: np.ndarray, y_test: np.ndarray, types_test: np.ndarray,
             device: torch.device, batch_size: int) -> dict:
    precision, recall, thresholds = precision_recall_curve(y_val, s_val)
    f1_values = 2 * precision * recall / (precision + recall + 1e-12)
    f1_index = int(np.argmax(f1_values[:-1]))
    threshold_f1 = float(thresholds[f1_index])
    benign_val_scores = s_val[y_val == 0]
    if len(benign_val_scores) == 0:
        raise ValueError("Validation split has no benign rows for p95 thresholding")
    threshold_p95 = float(np.percentile(benign_val_scores, 95))

    result = {
        "pr_auc": float(average_precision_score(y_test, s_test)),
        "roc_auc": float(roc_auc_score(y_test, s_test)),
        "test_attack_prevalence": float(y_test.mean()),
    }
    for name, threshold in (("f1", threshold_f1), ("p95", threshold_p95)):
        prediction = (s_test >= threshold).astype(np.int8)
        p, r, f1, _ = precision_recall_fscore_support(
            y_test, prediction, average="binary", zero_division=0)
        result[name] = {
            "threshold": threshold,
            "precision": float(p),
            "recall": float(r),
            "f1": float(f1),
            "fpr": float(prediction[y_test == 0].mean()),
        }
    per_attack: dict[str, dict] = {}
    for attack_type in sorted(set(types_test) - {"BENIGN"}):
        mask = types_test == attack_type
        per_attack[attack_type] = {
            "n": int(mask.sum()),
            "recall_f1": float((s_test[mask] >= threshold_f1).mean()),
            "recall_p95": float((s_test[mask] >= threshold_p95).mean()),
        }
    result["per_attack"] = per_attack
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_grouped"))
    parser.add_argument("--out-dir", type=Path, default=Path("results_grouped"))
    parser.add_argument("--partition", choices=("iid", "feature-skew"), default="iid")
    parser.add_argument("--clients", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=3,
                        help="Three local epochs x five rounds matches the centralized 15-epoch pass count")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=0.3,
                        help="Dirichlet concentration for feature-skew clients")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if min(args.clients, args.rounds, args.local_epochs, args.batch_size) < 1:
        parser.error("clients, rounds, local-epochs, and batch-size must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")
    device = torch.device("cuda" if args.device == "cuda" or
                          (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    data_dir = args.data_dir
    x_train, y_train, _ = load_split(data_dir / "train.parquet")
    x_val, y_val, _ = load_split(data_dir / "val.parquet")
    x_test, y_test, types_test = load_split(data_dir / "test.parquet")
    if np.any(y_train != 0):
        raise ValueError("Expected benign-only training rows, but attacks were found")
    print(f"train {x_train.shape}, val {x_val.shape}, test {x_test.shape}; device={device}", flush=True)

    if args.partition == "iid":
        client_indices = partition_iid(len(x_train), args.clients, args.seed)
    else:
        client_indices = partition_feature_skew(x_train, args.clients, args.alpha, args.seed)
    client_sizes = [len(indices) for indices in client_indices]
    print(f"partition={args.partition}, client rows={client_sizes}", flush=True)
    client_arrays = [x_train[indices] for indices in client_indices]

    global_model = Autoencoder(x_train.shape[1]).to(device)
    global_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
    n_parameters = sum(value.numel() for value in global_state.values())
    round_history: list[dict] = []
    started = time.perf_counter()
    for round_id in range(1, args.rounds + 1):
        round_started = time.perf_counter()
        local_states: list[dict[str, torch.Tensor]] = []
        local_losses: list[float] = []
        for client_id, client_x in enumerate(client_arrays):
            state, loss = local_train(
                global_state, client_x, x_train.shape[1], args.local_epochs,
                args.batch_size, args.learning_rate, device,
                args.seed + round_id * 1009 + client_id)
            local_states.append(state)
            local_losses.append(loss)
        global_state = fedavg(local_states, client_sizes)
        global_model.load_state_dict(global_state)
        row = {
            "round": round_id,
            "weighted_local_train_mse": float(np.average(local_losses, weights=client_sizes)),
            "round_seconds": float(time.perf_counter() - round_started),
        }
        round_history.append(row)
        print(f"round {round_id}/{args.rounds}: local MSE={row['weighted_local_train_mse']:.6f}, "
              f"{row['round_seconds']:.1f}s", flush=True)

    s_val = anomaly_scores(global_model, x_val, device, args.batch_size)
    s_test = anomaly_scores(global_model, x_test, device, args.batch_size)
    metrics = evaluate(global_model, s_val, y_val, s_test, y_test, types_test,
                       device, args.batch_size)
    elapsed = time.perf_counter() - started
    # Float32 download and upload estimates, excluding transport/protocol overhead.
    bytes_per_model = n_parameters * 4
    metrics["run"] = {
        "algorithm": "FedAvg",
        "architecture": "fully-connected autoencoder [64, 32, 16]",
        "partition": args.partition,
        "dirichlet_alpha": args.alpha if args.partition == "feature-skew" else None,
        "clients": args.clients,
        "client_train_rows": client_sizes,
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "device": str(device),
        "n_parameters": n_parameters,
        "download_bytes_estimate": int(bytes_per_model * args.clients * args.rounds),
        "upload_bytes_estimate": int(bytes_per_model * args.clients * args.rounds),
        "total_communication_bytes_estimate": int(2 * bytes_per_model * args.clients * args.rounds),
        "elapsed_seconds": float(elapsed),
        "threshold_selection": "validation labels for f1; benign validation 95th percentile for p95",
        "privacy_note": "Raw rows remain client-local in this simulation; updates are unprotected.",
        "partition_note": ("Random balanced partition of benign rows." if args.partition == "iid" else
                           "Synthetic feature heterogeneity from random-projection bins and Dirichlet allocation."),
    }
    metrics["round_history"] = round_history
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.out_dir / f"ae_federated_{args.partition}.pt"
    metrics_path = args.out_dir / f"federated_{args.partition}.json"
    torch.save(global_state, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"PR-AUC {metrics['pr_auc']:.4f} | ROC-AUC {metrics['roc_auc']:.4f}", flush=True)
    for threshold_name in ("f1", "p95"):
        item = metrics[threshold_name]
        print(f"{threshold_name}: P={item['precision']:.4f} R={item['recall']:.4f} "
              f"F1={item['f1']:.4f} FPR={item['fpr']:.4f}", flush=True)
    print(f"saved {model_path} and {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
