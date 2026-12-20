"""Model, data partitioning, local training, and evaluation helpers for V2 Flower FL."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

LABEL_COLUMNS = ("attack_type", "is_attack")


class Autoencoder(nn.Module):
    """Symmetric benign-only autoencoder (matches V1 federated.py state_dict keys)."""

    def __init__(self, n_features: int, hidden: tuple[int, ...] = (64, 32, 16)):
        super().__init__()
        dims = [n_features, *hidden]
        encoder: list[nn.Module] = []
        for left, right in zip(dims, dims[1:]):
            encoder.extend((nn.Linear(left, right), nn.ReLU()))
        reverse = dims[::-1]
        decoder: list[nn.Module] = []
        for idx, (left, right) in enumerate(zip(reverse, reverse[1:])):
            decoder.append(nn.Linear(left, right))
            if idx < len(reverse) - 2:
                decoder.append(nn.ReLU())
        self.encoder = nn.Sequential(*encoder)
        self.decoder = nn.Sequential(*decoder)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def get_weights(model: nn.Module) -> list[np.ndarray]:
    return [value.detach().cpu().numpy().copy() for value in model.state_dict().values()]


def set_weights(model: nn.Module, parameters: Iterable[np.ndarray]) -> None:
    keys = list(model.state_dict().keys())
    state_dict = OrderedDict(
        (key, torch.tensor(param, dtype=torch.float32))
        for key, param in zip(keys, parameters)
    )
    model.load_state_dict(state_dict, strict=True)


def load_split(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame = pd.read_parquet(path)
    missing = set(LABEL_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    features = frame.drop(columns=list(LABEL_COLUMNS)).to_numpy(
        dtype=np.float32, copy=True
    )
    labels = frame["is_attack"].to_numpy(dtype=np.int8)
    attack_types = frame["attack_type"].astype(str).to_numpy()
    if not np.isfinite(features).all():
        raise ValueError(f"Non-finite feature values found in {path}")
    return features, labels, attack_types


def _partition_indices(
    x: np.ndarray,
    n_clients: int,
    partition: str,
    alpha: float,
    seed: int,
    n_bins: int = 20,
) -> list[np.ndarray]:
    if partition == "iid":
        perm = np.random.default_rng(seed).permutation(len(x))
        return [part.astype(np.int64) for part in np.array_split(perm, n_clients)]

    if partition != "feature-skew":
        raise ValueError(f"Unsupported partition '{partition}'; choose 'iid' or 'feature-skew'.")

    rng = np.random.default_rng(seed)
    direction = rng.normal(size=x.shape[1]).astype(np.float32)
    direction /= np.linalg.norm(direction) + 1e-12
    projection = x @ direction
    edges = np.unique(np.quantile(projection, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return _partition_indices(x, n_clients, "iid", alpha, seed)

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

    result = [
        np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        for parts in client_parts
    ]
    for empty_id in [i for i, part in enumerate(result) if len(part) == 0]:
        donor_id = int(np.argmax([len(part) for part in result]))
        donor = result[donor_id]
        result[empty_id] = donor[-1:]
        result[donor_id] = donor[:-1]
    return result


_CLIENT_CACHE: dict[tuple, tuple[np.ndarray, int]] = {}


def load_client_data(
    data_dir: Path,
    partition_id: int,
    num_partitions: int,
    partition: str = "iid",
    alpha: float = 0.3,
    seed: int = 42,
) -> tuple[np.ndarray, int]:
    """Load only this client's benign training slice (read-only on V1 parquet)."""
    cache_key = (str(data_dir.resolve()), partition_id, num_partitions, partition, alpha, seed)
    if cache_key in _CLIENT_CACHE:
        return _CLIENT_CACHE[cache_key]
    x_train, y_train, _ = load_split(data_dir / "train.parquet")
    benign_x = x_train[y_train == 0]
    splits = _partition_indices(benign_x, num_partitions, partition, alpha, seed)
    if not (0 <= partition_id < num_partitions):
        raise ValueError(
            f"partition_id={partition_id} out of range for num_partitions={num_partitions}"
        )
    result = (benign_x[splits[partition_id]].copy(), int(benign_x.shape[1]))
    _CLIENT_CACHE[cache_key] = result
    return result


def train_local(
    model: nn.Module,
    x_client: np.ndarray,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
    seed: int,
) -> float:
    torch.manual_seed(seed)
    model.to(device)
    model.train()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_client)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    total_loss = 0.0
    total_rows = 0
    for _ in range(epochs):
        for (batch,) in loader:
            batch = batch.to(device)
            loss = ((model(batch) - batch) ** 2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch)
            total_rows += len(batch)
    return total_loss / max(total_rows, 1)


@torch.no_grad()
def anomaly_scores(
    model: nn.Module, x: np.ndarray, device: torch.device, batch_size: int = 8192
) -> np.ndarray:
    model.eval()
    model.to(device)
    chunks: list[np.ndarray] = []
    for start in range(0, len(x), batch_size):
        batch = torch.from_numpy(x[start:start + batch_size]).to(device)
        chunks.append(((model(batch) - batch) ** 2).mean(dim=1).cpu().numpy())
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)


def evaluate_on_splits(
    model: nn.Module,
    data_dir: Path,
    device: torch.device,
    batch_size: int = 8192,
) -> dict:
    """Calibrate thresholds on val.parquet and measure held-out metrics on test.parquet."""
    x_val, y_val, _ = load_split(data_dir / "val.parquet")
    x_test, y_test, types_test = load_split(data_dir / "test.parquet")
    s_val = anomaly_scores(model, x_val, device, batch_size)
    s_test = anomaly_scores(model, x_test, device, batch_size)

    precision, recall, thresholds = precision_recall_curve(y_val, s_val)
    f1_vals = 2 * precision * recall / (precision + recall + 1e-12)
    threshold_f1 = float(thresholds[int(np.argmax(f1_vals[:-1]))])
    threshold_p95 = float(np.percentile(s_val[y_val == 0], 95))

    result = {
        "pr_auc": float(average_precision_score(y_test, s_test)),
        "roc_auc": float(roc_auc_score(y_test, s_test)),
    }
    for name, thr in (("p95", threshold_p95), ("f1", threshold_f1)):
        preds = (s_test >= thr).astype(np.int8)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_test, preds, average="binary", zero_division=0
        )
        neg = y_test == 0
        fpr = float((preds[neg] == 1).mean()) if neg.any() else 0.0
        result[name] = {
            "threshold": thr,
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "fpr": fpr,
        }

    per_attack: dict[str, dict] = {}
    for label in sorted(set(types_test) - {"BENIGN", "Benign"}):
        mask = types_test == label
        per_attack[label] = {
            "n": int(mask.sum()),
            "recall_p95": float((s_test[mask] >= threshold_p95).mean()),
            "recall_f1": float((s_test[mask] >= threshold_f1).mean()),
        }
    result["per_attack"] = per_attack
    return result
