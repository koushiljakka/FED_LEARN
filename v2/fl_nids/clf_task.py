"""Supervised classifier for the hybrid detector, trained over Flower (+ SecAgg+).

Mirrors hybrid/hybrid_fl.py exactly so the networked run is comparable with the
in-process simulation:
  * model    : MLP 68-64-32-1 (nn.Sequential, keys 0.weight ... 4.bias)
  * data     : the val_fit half of val.parquet (row-hash split, h % 2 == 0)
  * partition: cid = default_rng(seed).integers(0, K, n)  -> client k keeps cid == k
  * training : weighted BCE, pos_weight = (1-pos)/pos capped at 20, Adam,
               shuffle generator seeded with seed + 100*(round-1) + client_id
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from fl_nids.task import load_split


def make_clf(n_features: int = 68) -> nn.Module:
    return nn.Sequential(
        nn.Linear(n_features, 64), nn.ReLU(),
        nn.Linear(64, 32), nn.ReLU(),
        nn.Linear(32, 1),
    )


def val_fit_mask(x: np.ndarray) -> np.ndarray:
    """Same row-hash split as hybrid_fl.split_val: True = val_fit half."""
    h = pd.util.hash_pandas_object(pd.DataFrame(np.round(x, 5)), index=False).to_numpy()
    return h % 2 == 0


_CLF_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


def load_clf_client_data(
    data_dir: Path, partition_id: int, num_partitions: int, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, y) for this client's IID share of the labelled val_fit half."""
    key = (str(Path(data_dir).resolve()), partition_id, num_partitions, seed)
    if key in _CLF_CACHE:
        return _CLF_CACHE[key]
    if not (0 <= partition_id < num_partitions):
        raise ValueError(f"partition_id={partition_id} out of range for {num_partitions}")
    x_val, y_val, _ = load_split(Path(data_dir) / "val.parquet")
    fit = val_fit_mask(x_val)
    xf, yf = x_val[fit], y_val[fit].astype(bool)
    cid = np.random.default_rng(seed).integers(0, num_partitions, len(yf))
    mine = cid == partition_id
    result = (np.ascontiguousarray(xf[mine]), yf[mine])
    _CLF_CACHE[key] = result
    return result


def train_clf_local(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    seed: int,
) -> float:
    """Weighted-BCE local training (identical to hybrid_fl.local_train with mu=0)."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=learning_rate)
    pos = max(float(y.mean()), 1e-6)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos).clamp(max=20.0))
    xt, yt = torch.tensor(x), torch.tensor(y.astype(np.float32))
    model.train()
    total, rows = 0.0, 0
    for _ in range(epochs):
        perm = torch.randperm(len(xt), generator=g)
        for i in range(0, len(xt), batch_size):
            b = perm[i:i + batch_size]
            loss = loss_fn(model(xt[b]).squeeze(1), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(b)
            rows += len(b)
    return total / max(rows, 1)


@torch.no_grad()
def clf_bce(model: nn.Module, x: np.ndarray, y: np.ndarray, batch_size: int = 65536) -> float:
    """Plain (unweighted) BCE of the current model on local data."""
    model.eval()
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    total = 0.0
    for i in range(0, len(x), batch_size):
        xb = torch.tensor(x[i:i + batch_size])
        yb = torch.tensor(y[i:i + batch_size].astype(np.float32))
        total += float(loss_fn(model(xb).squeeze(1), yb))
    return total / max(len(x), 1)
