"""Torch-free inference for the two small networks (autoencoder + classifier).

Both models are plain stacks of Linear layers, so serving needs only numpy. This keeps
torch out of the deployment image: a much smaller image and roughly a third of the RAM,
which matters on small hosting plans. tools/fit_artifacts.py exports the weights to .npz.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_ACTS = {
    "relu": lambda x: np.maximum(x, 0, out=x),
    "none": lambda x: x,
    "tanh": np.tanh,
    "sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x)),
}


class NumpyNet:
    def __init__(self, weights: list[np.ndarray], biases: list[np.ndarray], acts: list[str]):
        if not (len(weights) == len(biases) == len(acts)):
            raise ValueError("weights, biases and activations must have the same length")
        self.weights = [np.asarray(w, np.float32) for w in weights]
        self.biases = [np.asarray(b, np.float32) for b in biases]
        self.acts = list(acts)
        self.sizes = [self.weights[0].shape[1]] + [w.shape[0] for w in self.weights]

    def forward_np(self, X: np.ndarray) -> np.ndarray:
        h = np.asarray(X, np.float32)
        for w, b, act in zip(self.weights, self.biases, self.acts):
            h = _ACTS[act](h @ w.T + b)
        return h

    def save(self, path: str | Path) -> None:
        arrays = {f"w{i}": w for i, w in enumerate(self.weights)}
        arrays.update({f"b{i}": b for i, b in enumerate(self.biases)})
        np.savez(path, acts=np.array(self.acts), **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "NumpyNet":
        z = np.load(path, allow_pickle=False)
        n = len(z["acts"])
        return cls([z[f"w{i}"] for i in range(n)], [z[f"b{i}"] for i in range(n)],
                   [str(a) for a in z["acts"]])


def from_torch(model) -> NumpyNet:
    """Convert app.model.Autoencoder / Classifier (torch) into a NumpyNet."""
    import torch.nn as nn

    names = {nn.ReLU: "relu", nn.Identity: "none", nn.Tanh: "tanh", nn.Sigmoid: "sigmoid"}
    weights, biases, acts = [], [], []
    for mod in model.net:
        if isinstance(mod, nn.Linear):
            weights.append(mod.weight.detach().numpy())
            biases.append(mod.bias.detach().numpy())
            acts.append("none")
        else:
            acts[-1] = names[type(mod)]
    if type(model).__name__ == "Classifier":  # sigmoid applied in Classifier.forward
        acts[-1] = "sigmoid"
    return NumpyNet(weights, biases, acts)
