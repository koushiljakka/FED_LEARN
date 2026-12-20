"""Direct Flower simulation runner for V2 (bypasses background SuperLink daemon).

Usage (from v2/ with v2-env active):
    python run_sim.py
    python run_sim.py --plain
    python run_sim.py --clients 5 --rounds 5 --partition feature-skew
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from flwr.simulation import run_simulation

from fl_nids.client_app import app as client_app
from fl_nids.server_app import app as server_app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clients", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--partition", choices=("iid", "feature-skew"), default="iid")
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plain", action="store_true", help="Disable SecAgg+ (ablation)")
    parser.add_argument("--num-shares", type=int, default=3)
    parser.add_argument("--reconstruction-threshold", type=int, default=2)
    args = parser.parse_args()

    v2_root = Path(__file__).resolve().parent
    data_dir = (v2_root.parent / "data" / "processed_grouped").resolve()
    output_dir = (v2_root / "outputs").resolve()
    if not (data_dir / "train.parquet").is_file():
        raise FileNotFoundError(f"Missing grouped data: {data_dir / 'train.parquet'}")

    use_secagg = not args.plain
    run_cfg = {
        "num-server-rounds": args.rounds,
        "local-epochs": args.local_epochs,
        "batch-size": args.batch_size,
        "learning-rate": args.learning_rate,
        "partition": args.partition,
        "dirichlet-alpha": args.alpha,
        "seed": args.seed,
        "data-dir": str(data_dir),
        "output-dir": str(output_dir),
        "use-secagg": use_secagg,
        "secagg-num-shares": args.num_shares,
        "secagg-reconstruction-threshold": args.reconstruction_threshold,
        "secagg-clipping-range": 8.0,
        "secagg-quantization-range": 4194304,
        "secagg-modulus-range": 4294967296,
        "secagg-max-weight": 1000.0,
        "weight-scale-divisor": 1000,
    }
    os.environ["FL_NIDS_V2_CONFIG"] = json.dumps(run_cfg)

    mode_label = "SecAgg+" if use_secagg else "Plain FedAvg"
    print(
        f"Starting Flower simulation ({mode_label}): "
        f"clients={args.clients}, rounds={args.rounds}, partition={args.partition}"
    )

    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=args.clients,
        backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0}},
    )


if __name__ == "__main__":
    main()
