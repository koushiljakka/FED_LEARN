"""Record-level differentially private FedAvg simulation using Opacus.

Each simulated client keeps its rows local and applies DP-SGD to per-record
gradients. This is a single-machine simulation; it does not implement secure
aggregation or protect against all system-level leakage.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import warnings
from pathlib import Path

import numpy as np
import torch
from opacus import PrivacyEngine
from opacus.accountants.utils import get_noise_multiplier
from torch.utils.data import DataLoader, TensorDataset

from federated import (Autoencoder, anomaly_scores, evaluate, fedavg, load_split,
                       partition_feature_skew, partition_iid)


def entropy_seeded_generator(device="cpu") -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.seed()
    return generator


def make_privacy_engine(secure_mode: bool) -> PrivacyEngine:
    if not secure_mode:
        return PrivacyEngine(accountant="rdp", secure_mode=False)
    try:
        import torchcsprng
    except ImportError as error:
        raise RuntimeError(
            "Secure mode requires a torchcsprng build compatible with this "
            "Python and PyTorch version.") from error

    if os.name == "nt":
        # Opacus currently hardcodes /dev/urandom. torchcsprng documents
        # rand_s as the Windows random-device source for its CSPRNG.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Secure RNG turned off.*")
            engine = PrivacyEngine(accountant="rdp", secure_mode=False)
        engine.secure_mode = True
        engine.secure_rng = torchcsprng.create_random_device_generator("rand_s")
        return engine
    return PrivacyEngine(accountant="rdp", secure_mode=True)


ARCHITECTURES = {"baseline": (64, 32, 16), "compact": (32, 16, 8), "wide": (128, 64, 32)}


def build_model(n_features: int, architecture: str) -> Autoencoder:
    return Autoencoder(n_features, hidden=ARCHITECTURES[architecture])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_grouped"))
    parser.add_argument("--out-dir", type=Path, default=Path("results_dp/grouped"))
    parser.add_argument("--partition", choices=("iid", "feature-skew"), default="iid")
    parser.add_argument("--epsilon", type=float, choices=(1.0, 3.0, 8.0), required=True)
    parser.add_argument("--clients", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-grad-norm", type=float, default=1.0,
                        help="Per-record DP-SGD clipping norm")
    parser.add_argument("--architecture", choices=("baseline", "compact", "wide"), default="baseline")
    parser.add_argument("--reconstruction-loss", choices=("mse", "smooth_l1"), default="mse")
    parser.add_argument("--smooth-l1-beta", type=float, default=0.1,
                        help="Smooth L1 transition for the reconstruction loss")
    parser.add_argument("--validation-only", action="store_true",
                        help="Do not load or evaluate the test split; save validation tuning metrics only")
    parser.add_argument("--secure-mode", action="store_true",
                        help="Use Opacus CSPRNG for sampling and noise; requires compatible torchcsprng")
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.secure_mode:
        try:
            import torchcsprng  # noqa: F401 - checked before loading large datasets
        except ImportError:
            parser.error("--secure-mode requires a torchcsprng build compatible with this Python/PyTorch environment")
    if min(args.clients, args.rounds, args.local_epochs, args.batch_size) < 1:
        parser.error("clients, rounds, local-epochs, and batch-size must be positive")
    if args.epsilon <= 0:
        parser.error("epsilon must be positive")
    if args.max_grad_norm <= 0:
        parser.error("max-grad-norm must be positive")

    if args.smooth_l1_beta <= 0:
        parser.error("smooth-l1-beta must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")
    device = torch.device("cuda" if args.device == "cuda" or
                          (args.device == "auto" and torch.cuda.is_available()) else "cpu")

    x_train, y_train, _ = load_split(args.data_dir / "train.parquet")
    x_val, y_val, types_val = load_split(args.data_dir / "val.parquet")
    if not args.validation_only:
        x_test, y_test, types_test = load_split(args.data_dir / "test.parquet")
    if np.any(y_train != 0):
        raise ValueError("Expected benign-only training rows for DP training")
    indices = (partition_iid(len(x_train), args.clients, args.seed)
               if args.partition == "iid" else
               partition_feature_skew(x_train, args.clients, args.alpha, args.seed))
    client_rows = [x_train[index] for index in indices]
    sizes = [len(rows) for rows in client_rows]
    delta = 1.0 / len(x_train)
    global_model = build_model(x_train.shape[1], args.architecture).to(device)
    state = {key: value.detach().cpu().clone()
             for key, value in global_model.state_dict().items()}
    history = []
    # Persistent per-client accountants and iterative FedAvg rounds.
    engines = [make_privacy_engine(args.secure_mode) for _ in client_rows]
    client_datasets = [TensorDataset(torch.from_numpy(rows)) for rows in client_rows]
    # These entropy-seeded PyTorch generators support repeatable research
    # workflows, but are not cryptographically secure. Final privacy claims
    # require Opacus secure_mode with a compatible CSPRNG environment.
    sampling_generators = ([None for _ in client_rows] if args.secure_mode else
                           [entropy_seeded_generator() for _ in client_rows])
    noise_generators = ([None for _ in client_rows] if args.secure_mode else
                        [entropy_seeded_generator(device) for _ in client_rows])
    sample_rates = [min(args.batch_size / size, 1.0) for size in sizes]
    planned = [math.ceil(1.0 / q) * args.local_epochs * args.rounds
               for q in sample_rates]
    noises = [get_noise_multiplier(target_epsilon=args.epsilon,
                                   target_delta=delta, sample_rate=q,
                                   steps=steps, accountant="rdp")
              for q, steps in zip(sample_rates, planned)]
    for round_id in range(1, args.rounds + 1):
        local_states = []
        for client_id, rows in enumerate(client_rows):
            torch.manual_seed(args.seed + round_id * 1009 + client_id)
            model = build_model(x_train.shape[1], args.architecture).to(device)
            model.load_state_dict(state)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
            loader = DataLoader(client_datasets[client_id],
                                batch_size=args.batch_size, shuffle=True,
                                generator=sampling_generators[client_id])
            model, optimizer, private_loader = engines[client_id].make_private(
                module=model, optimizer=optimizer, data_loader=loader,
                noise_multiplier=noises[client_id], max_grad_norm=args.max_grad_norm,
                # Opacus forbids caller-supplied generators in secure mode;
                # its CSPRNG must supply both Poisson sampling and DP noise.
                noise_generator=(None if args.secure_mode else
                                 noise_generators[client_id]),
                poisson_sampling=True, loss_reduction="mean")
            model.train()
            for _ in range(args.local_epochs):
                for (batch,) in private_loader:
                    if len(batch) == 0:
                        # The sampling event still consumes privacy budget even
                        # though no gradient update is applied for an empty draw.
                        engines[client_id].accountant.step(
                            noise_multiplier=noises[client_id],
                            sample_rate=1.0 / len(private_loader))
                        continue
                    batch = batch.to(device)
                    reconstruction = model(batch)
                    if args.reconstruction_loss == "mse":
                        loss = ((reconstruction - batch) ** 2).mean()
                    else:
                        loss = torch.nn.functional.smooth_l1_loss(
                            reconstruction, batch, beta=args.smooth_l1_beta)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
            local_states.append({key: value.detach().cpu().clone()
                                 for key, value in model._module.state_dict().items()})
        state = fedavg(local_states, sizes)
        global_model.load_state_dict(state)
        round_report = {"round": round_id}
        history.append(round_report)
        print(f"completed private round {round_id}/{args.rounds}", flush=True)

    val_scores = anomaly_scores(global_model, x_val, device, args.batch_size)
    client_privacy = []
    for client_id, engine in enumerate(engines):
        client_privacy.append({"client_id": client_id,
                               "sample_rate": sample_rates[client_id],
                               "planned_steps": planned[client_id],
                               "accounted_steps": sum(int(event[2])
                                                      for event in engine.accountant.history),
                               "noise_multiplier": float(noises[client_id]),
                               "epsilon": float(engine.get_epsilon(delta)),
                               "delta": delta, "max_grad_norm": args.max_grad_norm})
    privacy_metrics = {
        "unit": "individual training flow record",
        "target_epsilon": args.epsilon,
        "delta": delta,
        "epsilon_spent_max_client": max(item["epsilon"] for item in client_privacy),
        # This accountant covers DP-SGD on the already-preprocessed tensors.
        # It does not cover data-dependent cleaning, feature selection, scaler
        # fitting, or any public release of those artifacts.
        "record_level_dp_sgd_on_fixed_preprocessed_inputs": (
            args.partition == "iid" and args.secure_mode),
        "record_level_accounting_under_ideal_randomness": args.partition == "iid",
        "end_to_end_record_level_guarantee": False,
        "preprocessing_included_in_accounting": False,
        "privacy_scope": (
            "DP-SGD model training conditional on fixed preprocessed inputs and IID routing; "
            "does not cover preprocessing, scaler fitting, feature selection, data cleaning, "
            "evaluation, logs, or release of preprocessing artifacts."),
        "cryptographic_rng_enabled": args.secure_mode,
        "privacy_security_status": ("Opacus secure mode enabled for DP-SGD only; end-to-end privacy is not established."
                                    if args.secure_mode else
                                    "Exploratory accounting only; Opacus secure_mode is disabled."),
        "clients": client_privacy,
        "mechanism": "Opacus DP-SGD with per-record clipping and Gaussian noise",
        "privacy_randomness": ("Opacus secure_mode CSPRNG for noise and Poisson sampling."
                               if args.secure_mode else
                               "Entropy-seeded PyTorch generators; not cryptographically secure; seeds are not saved."),
        "secure_aggregation": False,
        "note": ("Single-machine FedAvg simulation. IID partitions support record-level DP-SGD accounting "
                 "conditional on fixed preprocessed inputs; feature-skew routing depends on flow values. "
                 "Secure aggregation is not implemented."),
    }
    run_metrics = {
        "algorithm": "DP-FedAvg",
        "partition": args.partition,
        "dirichlet_alpha": args.alpha if args.partition == "feature-skew" else None,
        "clients": args.clients,
        "rounds": args.rounds, "local_epochs": args.local_epochs,
        "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        "max_grad_norm": args.max_grad_norm,
        "architecture": args.architecture,
        "hidden_sizes": list(ARCHITECTURES[args.architecture]),
        "reconstruction_loss": args.reconstruction_loss,
        "smooth_l1_beta": args.smooth_l1_beta,
        "seed": args.seed, "device": str(device),
        "secure_mode": args.secure_mode,
        "threshold_selection": ("max macro attack recall under 10% validation benign FPR cap"
                                if args.validation_only else
                                "validation labels for f1; benign validation p95 for p95"),
        "validation_only": args.validation_only,
    }
    if args.validation_only:
        from privacy_analysis import evaluate_threshold, threshold_at_fpr
        val_threshold, val_fpr = threshold_at_fpr(val_scores, y_val, types_val, max_fpr=0.10)
        validation_metrics = evaluate_threshold(val_scores, y_val, types_val, val_threshold)
        validation_metrics["fpr"] = val_fpr
        metrics = {"validation_tuning": validation_metrics}
    else:
        test_scores = anomaly_scores(global_model, x_test, device, args.batch_size)
        metrics = evaluate(global_model, val_scores, y_val, test_scores, y_test,
                           types_test, device, args.batch_size)
    metrics["privacy"] = privacy_metrics
    metrics["run"] = run_metrics
    metrics["round_history"] = history
    output = args.out_dir / args.partition / f"epsilon_{args.epsilon:g}" / f"seed_{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    torch.save(state, output / "model.pt")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if args.validation_only:
        print(f"max client epsilon={metrics['privacy']['epsilon_spent_max_client']:.4f}, "
              f"validation macro recall={metrics['validation_tuning']['macro_attack_recall']:.4f}, "
              f"FPR={metrics['validation_tuning']['fpr']:.4f}; saved {output}", flush=True)
    else:
        print(f"max client epsilon={metrics['privacy']['epsilon_spent_max_client']:.4f}, "
              f"delta={delta:.3g}; PR-AUC={metrics['pr_auc']:.4f}; "
              f"saved {output}", flush=True)


if __name__ == "__main__":
    main()
