"""Flower ClientApp for benign-only anomaly detection with SecAgg+ support."""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from flwr.client import ClientApp, NumPyClient
from flwr.client.mod import secaggplus_mod
from flwr.common import Context

from fl_nids.clf_task import clf_bce, load_clf_client_data, make_clf, train_clf_local
from fl_nids.task import (
    Autoencoder,
    anomaly_scores,
    get_weights,
    load_client_data,
    set_weights,
    train_local,
)


class NIDSClient(NumPyClient):
    def __init__(
        self,
        model: Autoencoder,
        x_client,
        partition_id: int,
        local_epochs: int,
        batch_size: int,
        learning_rate: float,
        weight_scale_divisor: int,
        seed: int,
    ):
        self.model = model
        self.x_client = x_client
        self.partition_id = partition_id
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_scale_divisor = max(1, int(weight_scale_divisor))
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def get_parameters(self, config):
        return get_weights(self.model)

    def fit(self, parameters, config):
        set_weights(self.model, parameters)
        server_round = int(config.get("server_round", 1))
        avg_mse = train_local(
            self.model,
            self.x_client,
            epochs=self.local_epochs,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            device=self.device,
            seed=self.seed + server_round * 100 + self.partition_id,
        )
        # Scale client weight so ~228k-row partitions stay safely below SecAgg+
        # max_weight=1000 while preserving FedAvg sample proportions (<0.2% error).
        scaled_weight = max(1, int(round(len(self.x_client) / self.weight_scale_divisor)))
        return (
            get_weights(self.model),
            scaled_weight,
            {
                "client_id": self.partition_id,
                "local_train_mse": float(avg_mse),
                "raw_num_rows": int(len(self.x_client)),
            },
        )

    def evaluate(self, parameters, config):
        set_weights(self.model, parameters)
        scores = anomaly_scores(self.model, self.x_client, self.device)
        mean_mse = float(scores.mean()) if len(scores) else 0.0
        scaled_weight = max(1, int(round(len(self.x_client) / self.weight_scale_divisor)))
        return mean_mse, scaled_weight, {"benign_recon_mse": mean_mse}


class ClfClient(NumPyClient):
    """Hybrid-detector classifier client (labelled val_fit share, weighted BCE)."""

    def __init__(self, x, y, partition_id, local_epochs, batch_size, learning_rate,
                 weight_scale_divisor, seed):
        self.model = make_clf(x.shape[1])
        self.x, self.y = x, y
        self.partition_id = partition_id
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_scale_divisor = max(1, int(weight_scale_divisor))
        self.seed = seed

    def _weight(self) -> int:
        # ~55k rows per client -> weight ~55, far below SecAgg+ max_weight=1000
        return max(1, int(round(len(self.x) / self.weight_scale_divisor)))

    def get_parameters(self, config):
        return get_weights(self.model)

    def fit(self, parameters, config):
        set_weights(self.model, parameters)
        server_round = int(config.get("server_round", 1))
        loss = train_clf_local(
            self.model, self.x, self.y,
            epochs=self.local_epochs,
            learning_rate=self.learning_rate,
            batch_size=self.batch_size,
            # same seed schedule as hybrid_fl.fedavg: seed + 100*r + c (r from 0)
            seed=self.seed + 100 * (server_round - 1) + self.partition_id,
        )
        return get_weights(self.model), self._weight(), {
            "client_id": self.partition_id,
            "local_train_bce": float(loss),
            "raw_num_rows": int(len(self.x)),
            "num_attacks": int(self.y.sum()),
        }

    def evaluate(self, parameters, config):
        set_weights(self.model, parameters)
        bce = clf_bce(self.model, self.x, self.y)
        return bce, self._weight(), {"bce": bce}


def client_fn(context: Context):
    run_cfg = dict(context.run_config)
    env_override = os.environ.get("FL_NIDS_V2_CONFIG")
    if env_override:
        run_cfg.update(json.loads(env_override))
    node_cfg = context.node_config
    project_root = Path(__file__).resolve().parent.parent
    data_dir_cfg = Path(str(run_cfg.get("data-dir", "../data/processed_grouped")))
    data_dir = data_dir_cfg if data_dir_cfg.is_absolute() else (project_root / data_dir_cfg).resolve()

    partition_id = int(node_cfg.get("partition-id", 0))
    num_partitions = int(node_cfg.get("num-partitions", 5))

    seed = int(run_cfg.get("seed", 42))
    if str(run_cfg.get("model", "ae")) == "clf":
        x, y = load_clf_client_data(data_dir, partition_id, num_partitions, seed)
        return ClfClient(
            x, y, partition_id,
            local_epochs=int(run_cfg.get("local-epochs", 2)),
            batch_size=int(run_cfg.get("batch-size", 1024)),
            learning_rate=float(run_cfg.get("learning-rate", 0.001)),
            weight_scale_divisor=int(run_cfg.get("weight-scale-divisor", 1000)),
            seed=seed,
        ).to_client()

    x_client, n_features = load_client_data(
        data_dir=data_dir,
        partition_id=partition_id,
        num_partitions=num_partitions,
        partition=str(run_cfg.get("partition", "iid")),
        alpha=float(run_cfg.get("dirichlet-alpha", 0.3)),
        seed=int(run_cfg.get("seed", 42)),
    )
    model = Autoencoder(n_features)
    return NIDSClient(
        model=model,
        x_client=x_client,
        partition_id=partition_id,
        local_epochs=int(run_cfg.get("local-epochs", 3)),
        batch_size=int(run_cfg.get("batch-size", 512)),
        learning_rate=float(run_cfg.get("learning-rate", 0.001)),
        weight_scale_divisor=int(run_cfg.get("weight-scale-divisor", 1000)),
        seed=int(run_cfg.get("seed", 42)),
    ).to_client()


# secaggplus_mod transparently masks updates when the server runs SecAggPlusWorkflow,
# and acts as a safe pass-through when use-secagg=false.
app = ClientApp(
    client_fn=client_fn,
    mods=[secaggplus_mod],
)
