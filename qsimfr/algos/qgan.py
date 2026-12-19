"""Hybrid quantum generative adversarial network for discrete distributions.

The generator is a Born machine: a parameterised circuit whose measurement
distribution over ``2^n`` bins models the data.  A classical discriminator
scores bin values.  Because the generator's distribution is available
exactly on a simulator, its loss is the exact expectation
``-sum_x p_theta(x) log D(x)``, differentiated by backprop (or by a quantum
gradient engine on other targets).

With ``mode="exact"`` the discriminator is also trained on exact
expectations (the empirical data histogram against the generator's
distribution), which removes minibatch noise from the adversarial game;
``mode="sampled"`` uses minibatches of data and generator samples instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import torch

from ..ir.measurements import probs
from ..nn.templates import HardwareEfficientAnsatz, Template
from ..runtime.kernel import HybridExecutor, QKernel

__all__ = ["BornMachine", "HybridQGAN", "QGANHistory", "relative_entropy"]


def relative_entropy(p, q, eps: float = 1e-12) -> float:
    """``KL(p || q)`` for discrete distributions."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    mask = p > 0
    return float(np.sum(p[mask] * np.log(p[mask] / np.maximum(q[mask], eps))))


class BornMachine(torch.nn.Module):
    """``forward() -> probabilities`` of a parameterised circuit (a ``2^n`` vector)."""

    def __init__(self, num_qubits: int, ansatz: Template | None = None, *, device: Any = "sim.statevector",
                 diff_method: str = "best", seed: int | None = None, hadamard_start: bool = True):
        super().__init__()
        self.num_qubits = num_qubits
        self.ansatz = ansatz or HardwareEfficientAnsatz(layers=2, rotations=("ry",), entangler="cz",
                                                        final_rotation=True)
        shape = self.ansatz.shape(num_qubits)
        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        self.weights = torch.nn.Parameter(torch.randn(shape, generator=gen, dtype=torch.float64) * 0.1)
        anz = self.ansatz
        h0 = hadamard_start

        def born(qc, w):
            if h0:
                for q in range(num_qubits):
                    qc.h(q)
            anz(qc, w)
            return probs()

        self.kernel = QKernel(born, num_qubits=num_qubits,
                              executor=HybridExecutor(device, diff_method=diff_method, seed=seed))

    def forward(self) -> torch.Tensor:
        return self.kernel(self.weights)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        with torch.no_grad():
            p = self.forward().detach().cpu().numpy().astype(float)
        p = np.clip(p, 0, None)
        return rng.choice(len(p), size=n, p=p / p.sum())


@dataclass
class QGANHistory:
    generator_loss: list[float] = field(default_factory=list)
    discriminator_loss: list[float] = field(default_factory=list)
    relative_entropy: list[float] = field(default_factory=list)


class HybridQGAN:
    """Adversarial training of a :class:`BornMachine` against a small MLP discriminator.

    ``data`` are integer samples in ``[0, 2^num_qubits)``.  Each training step
    makes ``disc_steps`` discriminator updates followed by one generator update.
    """

    def __init__(self, data: Sequence[int], num_qubits: int, *, generator: BornMachine | None = None,
                 discriminator: torch.nn.Module | None = None, hidden: int = 16, gen_lr: float = 0.03,
                 disc_lr: float = 0.05, disc_steps: int = 5, batch_size: int = 64, mode: str = "exact",
                 seed: int | None = None, device: Any = "sim.statevector"):
        if mode not in ("exact", "sampled"):
            raise ValueError("mode must be 'exact' or 'sampled'")
        self.num_qubits = num_qubits
        self.bins = 2**num_qubits
        self.data = np.asarray(data, dtype=int)
        if self.data.min() < 0 or self.data.max() >= self.bins:
            raise ValueError(f"data must lie in [0, {self.bins})")
        self.target = np.bincount(self.data, minlength=self.bins) / len(self.data)
        self.rng = np.random.default_rng(seed)
        with torch.random.fork_rng():
            if seed is not None:
                torch.manual_seed(seed)
            self.generator = generator or BornMachine(num_qubits, device=device, seed=seed)
            self.discriminator = discriminator or torch.nn.Sequential(
                torch.nn.Linear(1, hidden), torch.nn.LeakyReLU(0.2),
                torch.nn.Linear(hidden, hidden), torch.nn.LeakyReLU(0.2),
                torch.nn.Linear(hidden, 1)).double()
        self.g_opt = torch.optim.Adam(self.generator.parameters(), lr=gen_lr, betas=(0.7, 0.99))
        self.d_opt = torch.optim.Adam(self.discriminator.parameters(), lr=disc_lr, betas=(0.7, 0.99))
        self.disc_steps = disc_steps
        self.batch_size = batch_size
        self.mode = mode
        self.history = QGANHistory()

    def _scale(self, x) -> torch.Tensor:
        x = torch.as_tensor(np.asarray(x, dtype=float), dtype=torch.float64).reshape(-1, 1)
        return x / max(self.bins - 1, 1)

    def generator_distribution(self) -> np.ndarray:
        with torch.no_grad():
            return self.generator().detach().cpu().numpy().astype(float)

    def _disc_loss(self, grid: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logsig = torch.nn.functional.logsigmoid
        if self.mode == "exact":
            logits = self.discriminator(grid).reshape(-1)
            with torch.no_grad():
                pg = self.generator()
            return -(target * logsig(logits)).sum() - (pg * logsig(-logits)).sum()
        real = self.rng.choice(self.data, self.batch_size)
        fake = self.generator.sample(self.batch_size, self.rng)
        return -logsig(self.discriminator(self._scale(real))).mean() - \
            logsig(-self.discriminator(self._scale(fake))).mean()

    def train(self, steps: int = 200) -> QGANHistory:
        grid = self._scale(np.arange(self.bins))
        target = torch.as_tensor(self.target, dtype=torch.float64)
        for _ in range(steps):
            for _ in range(self.disc_steps):
                d_loss = self._disc_loss(grid, target)
                self.d_opt.zero_grad()
                d_loss.backward()
                self.d_opt.step()
            p = self.generator()
            with torch.no_grad():
                logits = self.discriminator(grid).reshape(-1)
            g_loss = -(p * torch.nn.functional.logsigmoid(logits)).sum()
            self.g_opt.zero_grad()
            g_loss.backward()
            self.g_opt.step()
            self.history.generator_loss.append(float(g_loss.detach()))
            self.history.discriminator_loss.append(float(d_loss.detach()))
            self.history.relative_entropy.append(relative_entropy(self.target, self.generator_distribution()))
        return self.history
