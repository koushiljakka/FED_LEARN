"""Remove repeated feature signatures across splits and re-score saved models.

This is an evaluation audit of the supplied random split, not a temporal split.
Rows whose feature signature occurs more than once anywhere are excluded from
all audited partitions, so no identical feature signature can cross a boundary.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from federated import Autoencoder, anomaly_scores, evaluate, load_split


class CentralizedAutoencoder(nn.Module):
    """Centralized model using the original baseline's state-dict names."""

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--central-model", type=Path, required=True)
    parser.add_argument("--iid-model", type=Path, required=True)
    parser.add_argument("--feature-skew-model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    args = parser.parse_args()

    frames = {name: pd.read_parquet(args.data_dir / f"{name}.parquet")
              for name in ("train", "val", "test")}
    feature_columns = [column for column in frames["train"].columns
                       if column not in ("attack_type", "is_attack")]
    if any([column for column in frame.columns
            if column not in ("attack_type", "is_attack")] != feature_columns
           for frame in frames.values()):
        raise ValueError("Feature columns do not match across splits")

    hashes = {
        name: pd.util.hash_pandas_object(frame[feature_columns], index=False).to_numpy(dtype=np.uint64)
        for name, frame in frames.items()
    }
    counts = Counter(value for arr in hashes.values() for value in arr.tolist())
    keep_masks = {name: np.fromiter((counts[int(value)] == 1 for value in arr),
                                    dtype=bool, count=len(arr))
                  for name, arr in hashes.items()}
    removed = {name: int((~mask).sum()) for name, mask in keep_masks.items()}
    audited = {name: frame.loc[keep_masks[name]].reset_index(drop=True)
               for name, frame in frames.items()}
    audited_hashes = {
        name: set(pd.util.hash_pandas_object(frame[feature_columns], index=False).tolist())
        for name, frame in audited.items()
    }
    overlap = {
        "train_val": len(audited_hashes["train"] & audited_hashes["val"]),
        "train_test": len(audited_hashes["train"] & audited_hashes["test"]),
        "val_test": len(audited_hashes["val"] & audited_hashes["test"]),
    }
    if any(overlap.values()):
        raise RuntimeError(f"Repeated feature signatures remain after filtering: {overlap}")

    output_data = args.out_dir / "data" / "processed_audited"
    output_data.mkdir(parents=True, exist_ok=True)
    for name, frame in audited.items():
        frame.to_parquet(output_data / f"{name}.parquet", index=False)

    x_val, y_val, _ = load_split(output_data / "val.parquet")
    x_test, y_test, test_types = load_split(output_data / "test.parquet")
    device = torch.device("cpu")
    model_paths = {
        "centralized": (CentralizedAutoencoder(x_val.shape[1]), args.central_model),
        "fedavg_iid": (Autoencoder(x_val.shape[1]), args.iid_model),
        "fedavg_feature_skew": (Autoencoder(x_val.shape[1]), args.feature_skew_model),
    }
    results: dict[str, dict] = {}
    for name, (model, checkpoint) in model_paths.items():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.eval()
        scores_val = anomaly_scores(model, x_val, device, 8192)
        scores_test = anomaly_scores(model, x_test, device, 8192)
        results[name] = evaluate(model, scores_val, y_val, scores_test,
                                 y_test, test_types, device, 8192)

    summary = {
        "audit": {
            "method": "Drop every 64-bit pandas feature-row hash that occurs more than once in any split.",
            "removed_rows_by_split": removed,
            "rows_after_filtering": {name: len(frame) for name, frame in audited.items()},
            "remaining_cross_split_feature_hash_overlaps": overlap,
            "hash_collisions_are_theoretical_but_hash_identity_was_not_byte-compared": True,
            "split_limitation": "Original random split retained; temporal/capture leakage is not addressed.",
            "training_note": "Saved models were trained on the original training partition. Repeated-signature rows are excluded from audited validation and test scoring; the filtered train file is supplied for future retraining.",
        },
        "models": results,
    }
    results_dir = args.out_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "audited_comparison.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"audit": summary["audit"],
                      "metrics": {name: {"pr_auc": value["pr_auc"],
                                         "roc_auc": value["roc_auc"],
                                         "p95": value["p95"]}
                                  for name, value in results.items()}}, indent=2))


if __name__ == "__main__":
    main()
