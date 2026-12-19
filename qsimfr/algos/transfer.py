"""Classical-to-quantum transfer learning.

A frozen, pre-trained classical feature extractor feeds a "dressed" quantum
circuit: ``Linear -> tanh * pi/2 -> AngleEncoding + trainable ansatz ->
<Z_i> -> Linear``.  Only the dressed circuit is trained.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from ..ir.measurements import expval
from ..ir.observables import Z
from ..nn.templates import AngleEncoding, StronglyEntanglingLayers, Template
from ..nn.torch_layer import HybridQNNLayer

__all__ = ["QuantumTransferLearning", "DressedQuantumCircuit"]


class DressedQuantumCircuit(torch.nn.Module):
    """``in_features -> num_qubits`` linear map, quantum layer, ``num_qubits -> out_features``."""

    def __init__(self, in_features: int, out_features: int, num_qubits: int = 4, *,
                 ansatz: Template | None = None, device: Any = "sim.statevector", diff_method: str = "best",
                 shots: int | None = None, seed: int | None = None):
        super().__init__()
        self.num_qubits = num_qubits
        self.ansatz = ansatz or StronglyEntanglingLayers(layers=2)
        anz = self.ansatz
        enc = AngleEncoding("Y", hadamard=True)

        def circuit(qc, x, w):
            enc(qc, x)
            anz(qc, w)
            return [expval(Z(q)) for q in range(num_qubits)]

        with torch.random.fork_rng():
            if seed is not None:
                torch.manual_seed(seed)
            self.pre = torch.nn.Linear(in_features, num_qubits)
            self.post = torch.nn.Linear(num_qubits, out_features)
        self.quantum = HybridQNNLayer(circuit, {"w": self.ansatz.shape(num_qubits)}, num_qubits=num_qubits,
                                      device=device, diff_method=diff_method, shots=shots, seed=seed,
                                      init="normal", init_scale=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.pre(x)) * (math.pi / 2)
        return self.post(self.quantum(h))


class QuantumTransferLearning(torch.nn.Module):
    """Frozen ``feature_extractor`` followed by a trainable :class:`DressedQuantumCircuit`."""

    def __init__(self, feature_extractor: torch.nn.Module, feature_dim: int, num_classes: int = 2, *,
                 num_qubits: int = 4, ansatz: Template | None = None, freeze: bool = True,
                 device: Any = "sim.statevector", diff_method: str = "best", shots: int | None = None,
                 seed: int | None = None):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.freeze = freeze
        if freeze:
            for p in self.feature_extractor.parameters():
                p.requires_grad_(False)
        self.head = DressedQuantumCircuit(feature_dim, num_classes, num_qubits, ansatz=ansatz, device=device,
                                          diff_method=diff_method, shots=shots, seed=seed)
        self.seed = seed
        self.history: list[dict] = []

    def features(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze:
            self.feature_extractor.eval()
            with torch.no_grad():
                return self.feature_extractor(x)
        return self.feature_extractor(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))

    def fit(self, X, y, *, epochs: int = 20, lr: float = 0.05, batch_size: int = 16,
            weight_decay: float = 0.0) -> list[dict]:
        X = torch.as_tensor(np.asarray(X), dtype=torch.float32) if not torch.is_tensor(X) else X
        y = torch.as_tensor(np.asarray(y), dtype=torch.long) if not torch.is_tensor(y) else y.long()
        params = [p for p in self.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
        gen = torch.Generator().manual_seed(self.seed) if self.seed is not None else None
        feats = self.features(X) if self.freeze else None
        for ep in range(epochs):
            perm = torch.randperm(len(X), generator=gen)
            total = 0.0
            for i in range(0, len(X), batch_size):
                idx = perm[i:i + batch_size]
                logits = self.head(feats[idx]) if feats is not None else self(X[idx])
                loss = torch.nn.functional.cross_entropy(logits, y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(idx)
            self.history.append({"epoch": ep, "loss": total / len(X), "accuracy": self.score(X, y)})
        return self.history

    @torch.no_grad()
    def predict(self, X) -> np.ndarray:
        X = torch.as_tensor(np.asarray(X), dtype=torch.float32) if not torch.is_tensor(X) else X
        return self(X).argmax(dim=1).cpu().numpy()

    def score(self, X, y) -> float:
        y = np.asarray(y.cpu() if torch.is_tensor(y) else y)
        return float(np.mean(self.predict(X) == y))
