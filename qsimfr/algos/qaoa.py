"""Quantum approximate optimisation (QAOA) for diagonal cost Hamiltonians."""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from ..ir.circuit import QCircuit
from ..ir.measurements import expval, probs
from ..ir.observables import Observable, PauliString
from ..nn.templates import apply_pauli_rotation
from ..runtime.kernel import HybridExecutor, QKernel
from .optimizers import minimize

__all__ = ["QAOA", "QAOAResult", "maxcut_hamiltonian", "cut_value", "brute_force_minimum", "bitstring_cost"]


def maxcut_hamiltonian(edges: Sequence[tuple[int, int]], num_nodes: int | None = None,
                       weights: Sequence[float] | None = None) -> Observable:
    """``H = sum_(ij) w_ij (Z_i Z_j - 1) / 2``, whose eigenvalue on a bitstring is ``-cut``."""
    weights = [1.0] * len(edges) if weights is None else list(weights)
    H = Observable()
    for (i, j), w in zip(edges, weights):
        H = H + Observable({PauliString.from_dict({i: "Z", j: "Z"}): w / 2, PauliString(): -w / 2})
    if num_nodes is not None and H.min_qubits() > num_nodes:
        raise ValueError("an edge references a node outside num_nodes")
    return H.simplify()


def cut_value(bits: str | Sequence[int], edges: Sequence[tuple[int, int]],
              weights: Sequence[float] | None = None) -> float:
    b = [int(c) for c in bits]
    weights = [1.0] * len(edges) if weights is None else list(weights)
    return float(sum(w for (i, j), w in zip(edges, weights) if b[i] != b[j]))


def bitstring_cost(H: Observable, bits: str | Sequence[int]) -> float:
    """Eigenvalue of a diagonal ``H`` on the computational basis state ``bits`` (bit 0 = qubit 0)."""
    b = [int(c) for c in bits]
    total = 0.0
    for ps, c in H.terms.items():
        if not ps.is_diagonal:
            raise ValueError("bitstring_cost needs a diagonal Hamiltonian")
        sign = 1
        for q, p in ps.ops:
            if p == "Z" and b[q]:
                sign = -sign
        total += float(np.real(c)) * sign
    return total


def brute_force_minimum(H: Observable, num_qubits: int | None = None) -> tuple[float, list[str]]:
    """Exhaustive minimum of a diagonal Hamiltonian: ``(value, optimal bitstrings)``."""
    n = num_qubits or H.min_qubits()
    best, arg = np.inf, []
    for bits in itertools.product("01", repeat=n):
        v = bitstring_cost(H, bits)
        if v < best - 1e-12:
            best, arg = v, ["".join(bits)]
        elif abs(v - best) <= 1e-12:
            arg.append("".join(bits))
    return float(best), arg


@dataclass
class QAOAResult:
    energy: float
    gammas: np.ndarray
    betas: np.ndarray
    probabilities: dict[str, float]
    best_bitstring: str
    best_cost: float
    optimal_cost: float | None
    history: list[float]
    circuit: QCircuit
    seconds: float = 0.0

    @property
    def approximation_ratio(self) -> float | None:
        """``<H> / min H`` (1 is optimal) for cost functions with a negative minimum."""
        if self.optimal_cost is None or abs(self.optimal_cost) < 1e-15:
            return None
        return float(self.energy / self.optimal_cost)

    def success_probability(self, optimal: Sequence[str]) -> float:
        return float(sum(self.probabilities.get(b, 0.0) for b in optimal))

    def __repr__(self) -> str:
        return (f"QAOAResult(energy={self.energy:.6f}, best={self.best_bitstring!r}, cost={self.best_cost:.6f}, "
                f"reps={len(self.gammas)})")


class QAOA:
    """Alternate ``exp(-i gamma_l C)`` and ``exp(-i beta_l B)`` from ``|+>^n``.

    ``cost`` must be diagonal (a sum of Z strings).  The default mixer is
    ``B = sum_i X_i``; a custom mixer observable is applied term by term (a
    first-order product if its terms do not commute).  ``initial_state`` may
    be a function ``f(qc)`` replacing the uniform superposition.
    """

    def __init__(self, cost: Observable, reps: int = 1, *, mixer: Observable | None = None,
                 initial_state: Callable[[QCircuit], Any] | None = None, num_qubits: int | None = None,
                 optimizer: str = "L-BFGS-B", maxiter: int = 300, initial_point: Sequence[float] | None = None,
                 device: Any = "sim.statevector", shots: int | None = None, diff_method: str = "best",
                 seed: int | None = None, **device_options):
        if not cost.is_diagonal:
            raise ValueError("QAOA expects a diagonal cost Hamiltonian")
        self.cost = cost
        self.reps = reps
        self.num_qubits = num_qubits or cost.min_qubits()
        self.mixer = mixer
        self.initial_state = initial_state
        self.optimizer = optimizer
        self.maxiter = maxiter
        self.initial_point = initial_point
        self.seed = seed
        self.executor = HybridExecutor(device, shots=shots, diff_method=diff_method, seed=seed, **device_options)
        self.kernel = QKernel(self._build(lambda: expval(cost)), num_qubits=self.num_qubits, executor=self.executor)
        self.prob_kernel = QKernel(self._build(lambda: probs()), num_qubits=self.num_qubits, executor=self.executor)

    def _build(self, measure):
        n, cost, mixer, init, reps = self.num_qubits, self.cost, self.mixer, self.initial_state, self.reps

        def k(qc, params):
            if init is None:
                for q in range(n):
                    qc.h(q)
            else:
                init(qc)
            for layer in range(reps):
                gamma, beta = params[layer], params[reps + layer]
                apply_pauli_rotation(qc, cost, gamma)
                if mixer is None:
                    for q in range(n):
                        qc.rx(2 * beta, q)
                else:
                    apply_pauli_rotation(qc, mixer, beta)
            return measure()

        return k

    def _x0(self) -> np.ndarray:
        if self.initial_point is not None:
            x0 = np.asarray(self.initial_point, dtype=float).ravel()
            if x0.size != 2 * self.reps:
                raise ValueError(f"initial_point needs {2 * self.reps} values (gammas then betas)")
            return x0
        # linear ramp: gamma grows, beta shrinks (an adiabatic-like schedule)
        p = self.reps
        t = (np.arange(p) + 0.5) / p
        dt = 0.75
        return np.concatenate([t * dt, (1 - t) * dt])

    def energy(self, params) -> float:
        return float(self.kernel(np.asarray(params, dtype=float)))

    def gradient(self, params) -> np.ndarray:
        return self.kernel.jacobian(np.asarray(params, dtype=float))["params"][0]

    def probabilities(self, params) -> dict[str, float]:
        p = np.asarray(self.prob_kernel(np.asarray(params, dtype=float)), dtype=float)
        n = self.num_qubits
        return {format(i, f"0{n}b"): float(v) for i, v in enumerate(p) if v > 1e-12}

    def run(self) -> QAOAResult:
        t0 = time.perf_counter()
        res = minimize(self.energy, self._x0(), jac=self.gradient, method=self.optimizer, maxiter=self.maxiter,
                       seed=self.seed)
        x = np.asarray(res.x, dtype=float)
        e = self.energy(x)
        pr = self.probabilities(x)
        best = max(pr, key=pr.get)
        try:
            opt = brute_force_minimum(self.cost, self.num_qubits)[0] if self.num_qubits <= 16 else None
        except ValueError:
            opt = None
        return QAOAResult(e, x[: self.reps], x[self.reps:], pr, best, bitstring_cost(self.cost, best), opt,
                          res.history, self.kernel.circuit(x), time.perf_counter() - t0)
