"""Flower ServerApp using FedAvg + optional SecAggPlusWorkflow (Shamir masking)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
from flwr.common import Context, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import LegacyContext, ServerApp, ServerConfig
from flwr.server.strategy import FedAvg
from flwr.server.workflow import DefaultWorkflow, SecAggPlusWorkflow

from fl_nids.clf_task import make_clf
from fl_nids.task import Autoencoder, evaluate_on_splits, get_weights, load_split, set_weights


def _weighted_bce_average(metrics):
    total = sum(num for num, _ in metrics)
    if total == 0:
        return {}
    return {"weighted_bce": sum(num * float(m.get("bce", 0.0)) for num, m in metrics) / total}


def _weighted_mse_average(metrics):
    total = sum(num for num, _ in metrics)
    if total == 0:
        return {}
    return {
        "weighted_benign_mse": sum(
            num * float(m.get("benign_recon_mse", 0.0)) for num, m in metrics
        )
        / total
    }


class ArtifactFedAvg(FedAvg):
    """FedAvg wrapper that records round timings and saves the final global model."""

    def __init__(self, n_features: int, data_dir: Path, output_dir: Path, use_secagg: bool,
                 model_kind: str = "ae", **kwargs):
        super().__init__(**kwargs)
        self.model_kind = model_kind
        self.eval_history: list[dict] = []
        self.n_features = n_features
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.use_secagg = use_secagg
        self.latest_parameters = None
        self.round_history: list[dict] = []
        self._start_time = time.perf_counter()

    def aggregate_fit(self, server_round, results, failures):
        aggregated, metrics = super().aggregate_fit(server_round, results, failures)
        if aggregated is not None:
            self.latest_parameters = aggregated
            self.round_history.append(
                {
                    "round": int(server_round),
                    "num_results": len(results),
                    "num_failures": len(failures),
                    "elapsed_seconds": round(time.perf_counter() - self._start_time, 2),
                }
            )
        return aggregated, metrics

    def aggregate_evaluate(self, server_round, results, failures):
        loss, metrics = super().aggregate_evaluate(server_round, results, failures)
        if loss is not None:
            self.eval_history.append({"round": int(server_round), "loss": float(loss), **(metrics or {})})
        return loss, metrics

    def save_classifier(self, num_rounds: int, run_config: dict) -> dict:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        model = make_clf(self.n_features)
        if self.latest_parameters is not None:
            set_weights(model, parameters_to_ndarrays(self.latest_parameters))
        tag = "secagg" if self.use_secagg else "plain"
        checkpoint_path = self.output_dir / f"clf_fedavg_{tag}.pt"
        torch.save(model.state_dict(), checkpoint_path)
        summary = {
            "framework": "Flower (flwr)",
            "model": "hybrid classifier MLP 68-64-32-1 (weighted BCE)",
            "secure_aggregation": "SecAgg+ (Shamir secret sharing + masking)" if self.use_secagg else "disabled",
            "checkpoint": str(checkpoint_path),
            "num_rounds": int(num_rounds),
            "local_epochs": int(run_config.get("local-epochs", 2)),
            "batch_size": int(run_config.get("batch-size", 1024)),
            "learning_rate": float(run_config.get("learning-rate", 0.001)),
            "training_data": "val_fit half of val.parquet, IID over clients (same as hybrid_fl.py)",
            "total_elapsed_seconds": round(time.perf_counter() - self._start_time, 2),
            "round_history": self.round_history,
            "eval_history": self.eval_history,
        }
        (self.output_dir / f"results_clf_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    def save_and_evaluate(self, num_rounds: int, run_config: dict) -> dict:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        model = Autoencoder(self.n_features)
        if self.latest_parameters is not None:
            set_weights(model, parameters_to_ndarrays(self.latest_parameters))
        checkpoint_name = "ae_fedavg_secagg.pt" if self.use_secagg else "ae_fedavg_plain.pt"
        checkpoint_path = self.output_dir / checkpoint_name
        torch.save(model.state_dict(), checkpoint_path)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        eval_metrics = evaluate_on_splits(model, self.data_dir, device=device)
        summary = {
            "framework": "Flower (flwr)",
            "secure_aggregation": "SecAgg+ (Shamir secret sharing + masking)" if self.use_secagg else "disabled",
            "checkpoint": str(checkpoint_path),
            "num_rounds": int(num_rounds),
            "partition": str(run_config.get("partition", "iid")),
            "total_elapsed_seconds": round(time.perf_counter() - self._start_time, 2),
            "round_history": self.round_history,
            "eval_history": self.eval_history,
            "metrics": eval_metrics,
        }
        report_name = "results_secagg.json" if self.use_secagg else "results_plain.json"
        (self.output_dir / report_name).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary


app = ServerApp()


@app.main()
def main(grid, context: Context) -> None:
    run_cfg = dict(context.run_config)
    env_override = os.environ.get("FL_NIDS_V2_CONFIG")
    if env_override:
        run_cfg.update(json.loads(env_override))
    project_root = Path(__file__).resolve().parent.parent

    data_dir_cfg = Path(str(run_cfg.get("data-dir", "../data/processed_grouped")))
    data_dir = data_dir_cfg if data_dir_cfg.is_absolute() else (project_root / data_dir_cfg).resolve()
    out_dir_cfg = Path(str(run_cfg.get("output-dir", "outputs")))
    output_dir = out_dir_cfg if out_dir_cfg.is_absolute() else (project_root / out_dir_cfg).resolve()

    num_rounds = int(run_cfg.get("num-server-rounds", 5))
    min_clients = int(run_cfg.get("min-clients", 5))
    use_secagg = bool(run_cfg.get("use-secagg", True))
    seed = int(run_cfg.get("seed", 42))
    model_kind = str(run_cfg.get("model", "ae"))
    if model_kind not in ("ae", "clf"):
        raise ValueError(f"model must be 'ae' or 'clf', got {model_kind!r}")

    # Read feature dimension without modifying any V1 files.
    x_sample, _, _ = load_split(data_dir / "train.parquet")
    n_features = int(x_sample.shape[1])
    del x_sample

    torch.manual_seed(seed)
    init_model = make_clf(n_features) if model_kind == "clf" else Autoencoder(n_features)
    initial_parameters = ndarrays_to_parameters(get_weights(init_model))

    strategy = ArtifactFedAvg(
        n_features=n_features,
        data_dir=data_dir,
        output_dir=output_dir,
        use_secagg=use_secagg,
        model_kind=model_kind,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=min_clients,
        min_evaluate_clients=min_clients,
        min_available_clients=min_clients,
        initial_parameters=initial_parameters,
        on_fit_config_fn=lambda server_round: {"server_round": server_round},
        evaluate_metrics_aggregation_fn=(
            _weighted_bce_average if model_kind == "clf" else _weighted_mse_average
        ),
    )

    legacy_context = LegacyContext(
        context=context,
        config=ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )

    if use_secagg:
        fit_workflow = SecAggPlusWorkflow(
            num_shares=int(run_cfg.get("secagg-num-shares", 3)),
            reconstruction_threshold=int(run_cfg.get("secagg-reconstruction-threshold", 2)),
            max_weight=float(run_cfg.get("secagg-max-weight", 1000.0)),
            clipping_range=float(run_cfg.get("secagg-clipping-range", 8.0)),
            quantization_range=int(run_cfg.get("secagg-quantization-range", 4194304)),
            modulus_range=int(run_cfg.get("secagg-modulus-range", 4294967296)),
        )
        workflow = DefaultWorkflow(fit_workflow=fit_workflow)
    else:
        workflow = DefaultWorkflow()

    workflow(grid, legacy_context)
    if model_kind == "clf":
        summary = strategy.save_classifier(num_rounds=num_rounds, run_config=dict(run_cfg))
        last = summary["eval_history"][-1]["loss"] if summary["eval_history"] else float("nan")
        print(
            f"[V2 {'SecAgg+' if use_secagg else 'Plain'} FedAvg classifier] rounds={num_rounds} | "
            f"final weighted BCE={last:.5f} | {summary['total_elapsed_seconds']}s | "
            f"Saved -> {summary['checkpoint']}"
        )
        print("Next: .\\v2-env\\Scripts\\python.exe eval_hybrid_secagg.py")
        return
    summary = strategy.save_and_evaluate(num_rounds=num_rounds, run_config=dict(run_cfg))
    p95 = summary["metrics"]["p95"]
    print(
        f"[V2 {'SecAgg+' if use_secagg else 'Plain'} FedAvg] "
        f"PR-AUC={summary['metrics']['pr_auc']:.4f} | "
        f"ROC-AUC={summary['metrics']['roc_auc']:.4f} | "
        f"p95 F1={p95['f1']:.4f} | p95 Recall={p95['recall']:.4f} | "
        f"p95 FPR={p95['fpr']:.4f} | Saved -> {summary['checkpoint']}"
    )
