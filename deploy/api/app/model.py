"""Autoencoder loading that does not depend on the training code.

The checkpoint can be a plain state_dict, or a dict holding one under
"state_dict" / "model_state_dict" / "model". Layer sizes are read from the
weight shapes, so the 68-64-32-16-32-64-68 baseline and the compact / wide
variants all load without code changes.

Activations carry no weights, so they can't be read from the checkpoint.
They come from bundle.json ("activations") and must match baseline.py.
tests/test_parity.py checks this against predict.py output.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

_ACTS = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid, "none": nn.Identity}


def _extract_state_dict(obj) -> dict:
    if isinstance(obj, nn.Module):
        return obj.state_dict()
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
        return obj
    raise TypeError(f"Unsupported checkpoint type: {type(obj)!r}")


def linear_weights(state_dict: dict) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Return (weight, bias) pairs for every Linear layer, in file order."""
    pairs = []
    for key, value in state_dict.items():
        if key.endswith(".weight") and value.ndim == 2:
            bias_key = key[: -len("weight")] + "bias"
            bias = state_dict.get(bias_key, torch.zeros(value.shape[0]))
            pairs.append((value.float(), bias.float()))
    if len(pairs) < 2:
        raise ValueError("Checkpoint has fewer than 2 Linear layers; is this an autoencoder?")
    return pairs


class Autoencoder(nn.Module):
    def __init__(self, sizes: list[int], hidden: str = "relu", bottleneck: str = "relu",
                 output: str = "none"):
        super().__init__()
        n_layers = len(sizes) - 1
        bottleneck_idx = n_layers // 2 - 1  # layer whose output is the latent code
        layers: list[nn.Module] = []
        for i in range(n_layers):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i == n_layers - 1:
                act = output
            elif i == bottleneck_idx:
                act = bottleneck
            else:
                act = hidden
            layers.append(_ACTS[act]())
        self.net = nn.Sequential(*layers)
        self.sizes = sizes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_autoencoder(path: str | Path, activations: dict | None = None) -> Autoencoder:
    activations = activations or {}
    raw = torch.load(path, map_location="cpu", weights_only=False)
    pairs = linear_weights(_extract_state_dict(raw))
    sizes = [pairs[0][0].shape[1]] + [w.shape[0] for w, _ in pairs]
    if sizes[0] != sizes[-1]:
        raise ValueError(f"Input/output sizes differ ({sizes[0]} vs {sizes[-1]}); not an autoencoder")
    model = Autoencoder(sizes, activations.get("hidden", "relu"),
                        activations.get("bottleneck", "relu"), activations.get("output", "none"))
    linears = [m for m in model.net if isinstance(m, nn.Linear)]
    with torch.no_grad():
        for lin, (w, b) in zip(linears, pairs):
            lin.weight.copy_(w)
            lin.bias.copy_(b)
    model.eval()
    return model


class Classifier(nn.Module):
    """MLP attack classifier (hybrid/hybrid_fl.py: 68-64-32-1, ReLU, sigmoid output)."""

    def __init__(self, sizes: list[int]):
        super().__init__()
        layers: list[nn.Module] = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)
        self.sizes = sizes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x)).squeeze(-1)


def load_classifier(path: str | Path) -> Classifier:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    pairs = linear_weights(_extract_state_dict(raw))
    sizes = [pairs[0][0].shape[1]] + [w.shape[0] for w, _ in pairs]
    if sizes[-1] != 1:
        raise ValueError(f"Classifier must end in 1 output, got {sizes}")
    model = Classifier(sizes)
    linears = [m for m in model.net if isinstance(m, nn.Linear)]
    with torch.no_grad():
        for lin, (w, b) in zip(linears, pairs):
            lin.weight.copy_(w)
            lin.bias.copy_(b)
    model.eval()
    return model
