"""Readout-error mitigation with calibrated confusion matrices.

``tensored`` calibration prepares ``|0...0>`` and ``|1...1>`` and assumes
independent qubit errors (2 circuits); ``full`` prepares every basis state of
the measured qubits (``2^k`` circuits) and captures correlated errors.
Correction solves ``M p_true = p_measured`` and projects the solution back onto
the probability simplex (closest point in Euclidean norm).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from ..ir.circuit import QCircuit

__all__ = ["ReadoutMitigator", "project_to_simplex"]


def project_to_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection of each row of ``v`` onto the probability simplex."""
    v = np.atleast_2d(np.asarray(v, dtype=float))
    n = v.shape[1]
    u = -np.sort(-v, axis=1)
    css = np.cumsum(u, axis=1) - 1
    idx = np.arange(1, n + 1)
    cond = u - css / idx > 0
    rho = n - 1 - np.argmax(cond[:, ::-1], axis=1)
    tau = css[np.arange(len(v)), rho] / (rho + 1)
    return np.maximum(v - tau[:, None], 0)


def _bits(i: int, k: int) -> list[int]:
    return [(i >> (k - 1 - j)) & 1 for j in range(k)]


@dataclass
class ReadoutMitigator:
    method: str = "tensored"
    qubit_matrices: dict[int, np.ndarray] = field(default_factory=dict)  # M[read, prepared]
    full_matrix: np.ndarray | None = None
    full_qubits: tuple[int, ...] = ()

    # ---- calibration ---------------------------------------------------------------
    def calibration_circuits(self, qubits: Sequence[int], num_qubits: int) -> list[tuple[list[int], QCircuit]]:
        qubits = list(qubits)
        k = len(qubits)
        states = [[0] * k, [1] * k] if self.method == "tensored" else [_bits(i, k) for i in range(2**k)]
        out = []
        for st in states:
            qc = QCircuit(num_qubits, k, name="readout_cal")
            for q, b in zip(qubits, st):
                if b:
                    qc.x(q)
            for i, q in enumerate(qubits):
                qc.measure(q, i)
            out.append((st, qc))
        return out

    def calibrate(self, run: Callable[[list[QCircuit], int], list[dict[str, int]]], qubits: Sequence[int],
                  num_qubits: int, shots: int = 4000) -> "ReadoutMitigator":
        """``run(circuits, shots)`` must return one counts dict (bit 0 first) per circuit."""
        qubits = list(qubits)
        k = len(qubits)
        cal = self.calibration_circuits(qubits, num_qubits)
        results = run([c for _, c in cal], shots)
        if self.method == "tensored":
            for j, q in enumerate(qubits):
                m = np.zeros((2, 2))
                for (st, _), counts in zip(cal, results):
                    tot = sum(counts.values())
                    ones = sum(v for key, v in counts.items() if key[j] == "1")
                    m[1, st[j]] = ones / tot
                    m[0, st[j]] = 1 - ones / tot
                self.qubit_matrices[q] = m
        else:
            M = np.zeros((2**k, 2**k))
            for col, ((st, _), counts) in enumerate(zip(cal, results)):
                tot = sum(counts.values())
                for key, v in counts.items():
                    M[int(key[:k], 2), col] += v / tot
            self.full_matrix = M
            self.full_qubits = tuple(qubits)
        return self

    def set_qubit_errors(self, errors: dict[int, tuple[float, float]]) -> "ReadoutMitigator":
        """Use known ``(p01, p10)`` per qubit instead of calibrating."""
        for q, (p01, p10) in errors.items():
            self.qubit_matrices[q] = np.array([[1 - p01, p10], [p01, 1 - p10]])
        return self

    # ---- correction -----------------------------------------------------------------
    def assignment_matrix(self, qubits: Sequence[int]) -> np.ndarray:
        qubits = tuple(qubits)
        if self.method == "full" and self.full_matrix is not None:
            if qubits != self.full_qubits:
                raise ValueError("full calibration was taken on different qubits")
            return self.full_matrix
        M = np.ones((1, 1))
        for q in qubits:
            M = np.kron(M, self.qubit_matrices.get(q, np.eye(2)))
        return M

    def apply(self, probs: np.ndarray, qubits: Sequence[int]) -> np.ndarray:
        """Correct measured probabilities ``(..., 2^k)`` over ``qubits`` (qubit order as given)."""
        p = np.asarray(probs, dtype=float)
        lead = p.shape[:-1]
        flat = p.reshape(-1, p.shape[-1])
        if self.method == "tensored" and self.full_matrix is None:
            k = len(qubits)
            t = flat.reshape((-1,) + (2,) * k)
            for i, q in enumerate(qubits):
                inv = np.linalg.inv(self.qubit_matrices.get(q, np.eye(2)))
                t = np.moveaxis(np.tensordot(inv, t, axes=([1], [i + 1])), 0, i + 1)
            sol = t.reshape(flat.shape)
        else:
            sol = np.linalg.solve(self.assignment_matrix(qubits), flat.T).T
        return project_to_simplex(sol).reshape(lead + (p.shape[-1],))

    def apply_counts(self, counts: dict[str, int], qubits: Sequence[int]) -> dict[str, float]:
        k = len(qubits)
        tot = sum(counts.values())
        vec = np.zeros(2**k)
        for key, v in counts.items():
            vec[int(key, 2)] += v / tot
        fixed = self.apply(vec, qubits)
        return {format(i, f"0{k}b"): float(x) for i, x in enumerate(fixed) if x > 1e-12}
