"""Standalone model and preprocessing helpers for the Streamlit demo bundle."""
from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn


EXPERIMENTS = {
    "grouped": ("processed_grouped", "results_grouped"),
    "capture": ("processed_capture", "results_capture"),
}

MODELS = {
    "fedavg-iid": ("federated_iid.json", "ae_federated_iid.pt", False),
    "fedavg-feature-skew": (
        "federated_feature-skew.json", "ae_federated_feature-skew.pt", False
    ),
    "centralized": ("centralized.json", "ae_centralized.pt", True),
}


class AE(nn.Module):
    """Centralized baseline autoencoder (matches baseline.py state_dict keys)."""

    def __init__(self, d: int, hidden: tuple[int, ...] = (64, 32, 16)):
        super().__init__()
        dims = [d, *hidden]
        enc: list[nn.Module] = []
        dec: list[nn.Module] = []
        for i in range(len(dims) - 1):
            enc += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU()]
        rev = dims[::-1]
        for i in range(len(rev) - 1):
            dec.append(nn.Linear(rev[i], rev[i + 1]))
            if i < len(rev) - 2:
                dec.append(nn.ReLU())
        self.enc, self.dec = nn.Sequential(*enc), nn.Sequential(*dec)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dec(self.enc(x))


class Autoencoder(nn.Module):
    """Federated autoencoder (matches federated.py state_dict keys)."""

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


def anomaly_scores(model: nn.Module, x: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    model.eval()
    scores: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[start:start + batch_size])
            scores.append(((model(batch) - batch) ** 2).mean(dim=1).numpy())
    return np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)


def load_bundle(artifacts_root: Path, experiment: str, model_name: str):
    data_rel, results_rel = EXPERIMENTS[experiment]
    metrics_file, checkpoint_file, centralized = MODELS[model_name]

    prep_path = artifacts_root / data_rel / "preproc.joblib"
    metrics_path = artifacts_root / results_rel / metrics_file
    checkpoint_path = artifacts_root / results_rel / checkpoint_file
    for path in (prep_path, metrics_path, checkpoint_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing artifact: {path}. Run copy_artifacts.ps1 first."
            )

    prep = joblib.load(prep_path)
    feature_names = list(prep["features"])
    scaler = prep["scaler"]

    raw_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics = raw_metrics["autoencoder"] if centralized else raw_metrics
    hidden = tuple(metrics.get("run", {}).get("hidden_sizes", (64, 32, 16)))

    model: nn.Module = (
        AE(len(feature_names), hidden=hidden)
        if centralized
        else Autoencoder(len(feature_names), hidden=hidden)
    )
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, scaler, feature_names, metrics


def score_csv_bytes(
    csv_bytes: bytes,
    model: nn.Module,
    scaler,
    feature_names: list[str],
    threshold: float,
    batch_size: int = 8192,
) -> pd.DataFrame:
    frame = pd.read_csv(BytesIO(csv_bytes), low_memory=False, encoding="latin1")
    frame.columns = [str(column).strip() for column in frame.columns]
    if frame.empty:
        raise ValueError("The uploaded CSV contains no flow rows.")

    normalized: dict[str, str] = {}
    for column in frame.columns:
        key = column.casefold()
        if key in normalized:
            raise ValueError(f"Duplicate input columns after trimming spaces: {column}")
        normalized[key] = column

    missing = [name for name in feature_names if name.casefold() not in normalized]
    if missing:
        preview = ", ".join(missing[:8])
        suffix = "..." if len(missing) > 8 else ""
        raise ValueError(
            f"Input is missing {len(missing)} required CIC flow feature(s): "
            f"{preview}{suffix}. Provide a CSV with the same 68 flow features used in training."
        )

    selected_columns = [normalized[name.casefold()] for name in feature_names]
    numeric = frame[selected_columns].apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=np.float64, copy=True)
    valid_rows = np.isfinite(values).all(axis=1)
    if not valid_rows.any():
        raise ValueError("No rows have complete, finite values for all 68 required features.")

    # Exact preprocessing transform used in Preprocess.py and predict.py.
    valid_values = values[valid_rows]
    transformed = np.sign(valid_values) * np.log1p(np.abs(valid_values))
    transformed_frame = pd.DataFrame(transformed, columns=feature_names)
    scaled = np.clip(scaler.transform(transformed_frame), -5, 5).astype(np.float32)

    valid_scores = anomaly_scores(model, scaled, batch_size=batch_size)
    scores = np.full(len(frame), np.nan, dtype=np.float64)
    scores[valid_rows] = valid_scores
    flagged = np.zeros(len(frame), dtype=bool)
    flagged[valid_rows] = valid_scores >= threshold

    output = frame.copy()
    output["anomaly_score"] = scores
    output["anomaly_threshold"] = float(threshold)
    predictions = np.full(len(frame), "not_scored", dtype=object)
    predictions[valid_rows] = np.where(flagged[valid_rows], "suspicious", "likely_benign")
    output["prediction"] = predictions
    return output
