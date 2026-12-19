"""Density-matrix simulation, Kraus noise and a Lindblad master-equation solver.

``rho`` for a batch of ``b`` parameter sets is stored as a tensor of shape
``(b, 2,...,2, 2,...,2)`` (row qubits, then column qubits).  A gate ``U``
acts as ``U rho U^dag`` by applying ``U`` to the row axes and ``conj(U)`` to
the column axes; a channel sums that over its Kraus operators.  Noise models
are applied exactly (no sampling).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import scipy.linalg as sla

from ._engine import DMRep
from .statevector import BaseSimulator

__all__ = [
    "DensityMatrixSimulator",
    "partial_trace",
    "purity",
    "state_fidelity",
    "von_neumann_entropy",
    "LindbladSolver",
    "LindbladResult",
    "lindblad_rhs",
]


class DensityMatrixSimulator(BaseSimulator):
    representation = DMRep

    def _trajectories(self, noise, shots):
        return None

    def _prepare_initial(self, B, rho, n, b):
        r = B.asarray(rho, complex_=True)
        d = 2**n
        if r.ndim == 1:  # a pure state vector
            r = r.reshape(d, 1) * r.conj().reshape(1, d)
        if r.ndim == 2:
            r = r.reshape((1,) + (2,) * (2 * n))
            return B.expand_batch(r, b) if b > 1 else r
        return r.reshape((r.shape[0],) + (2,) * (2 * n))

    def density_matrix(self, circuit, bindings=None, wires=None):
        from ..ir.measurements import density_matrix

        return self.run(circuit, density_matrix(wires), bindings)


# ---------------------------------------------------------------------------
# state utilities (dense NumPy matrices)
# ---------------------------------------------------------------------------
def partial_trace(rho: np.ndarray, keep: Sequence[int], num_qubits: int) -> np.ndarray:
    """Reduce a ``2^n x 2^n`` density matrix to the qubits ``keep`` (in that order)."""
    keep = list(keep)
    n = num_qubits
    t = np.asarray(rho).reshape((2,) * (2 * n))
    others = [q for q in range(n) if q not in keep]
    order = keep + others + [q + n for q in keep] + [q + n for q in others]
    k, r = 2 ** len(keep), 2 ** len(others)
    t = np.transpose(t, order).reshape(k, r, k, r)
    return np.einsum("arbr->ab", t)


def purity(rho: np.ndarray) -> float:
    rho = np.asarray(rho)
    return float(np.real(np.trace(rho @ rho)))


def _sqrtm_psd(m: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh((m + m.conj().T) / 2)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.conj().T


def state_fidelity(a: np.ndarray, b: np.ndarray) -> float:
    """Uhlmann fidelity ``(Tr sqrt(sqrt(a) b sqrt(a)))^2``; vectors are treated as pure states."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.ndim == 1 and b.ndim == 1:
        return float(abs(np.vdot(a, b)) ** 2)
    if a.ndim == 1:
        return float(np.real(a.conj() @ b @ a))
    if b.ndim == 1:
        return float(np.real(b.conj() @ a @ b))
    s = _sqrtm_psd(a)
    w = np.linalg.eigvalsh(s @ b @ s)
    return float(np.sum(np.sqrt(np.clip(w, 0, None))) ** 2)


def von_neumann_entropy(rho: np.ndarray, base: float = 2.0) -> float:
    w = np.linalg.eigvalsh(np.asarray(rho))
    w = w[w > 1e-15]
    return float(-np.sum(w * np.log(w)) / np.log(base))


# ---------------------------------------------------------------------------
# Lindblad master equation
# ---------------------------------------------------------------------------
def lindblad_rhs(H: np.ndarray, c_ops: Sequence[np.ndarray], rho: np.ndarray) -> np.ndarray:
    """``-i[H, rho] + sum_k (L rho L^dag - {L^dag L, rho}/2)``."""
    out = -1j * (H @ rho - rho @ H)
    for L in c_ops:
        LdL = L.conj().T @ L
        out += L @ rho @ L.conj().T - 0.5 * (LdL @ rho + rho @ LdL)
    return out


@dataclass
class LindbladResult:
    times: np.ndarray
    states: list[np.ndarray]
    expect: np.ndarray  # (len(e_ops), len(times))
    steps: int


# Dormand-Prince 5(4) tableau
_C = np.array([0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1])
_A = [
    [],
    [1 / 5],
    [3 / 40, 9 / 40],
    [44 / 45, -56 / 15, 32 / 9],
    [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
    [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
    [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],
]
_B5 = np.array([35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0])
_B4 = np.array([5179 / 57600, 0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40])


class LindbladSolver:
    """Integrate ``d rho / dt = -i[H(t), rho] + sum_k D[L_k] rho``.

    ``H`` is a matrix (or an :class:`~qsimfr.ir.Observable`) or a callable
    ``t -> matrix`` for time-dependent problems.  Collapse operators are given
    with their rates folded in (``L = sqrt(gamma) * A``) or with ``rates``.
    """

    def __init__(self, H: Any, c_ops: Sequence[Any] = (), rates: Sequence[float] | None = None,
                 num_qubits: int | None = None):
        self.num_qubits = num_qubits
        self._H = H if callable(H) and not hasattr(H, "to_matrix") else self._mat(H)
        ops = [self._mat(L) for L in c_ops]
        if rates is not None:
            ops = [np.sqrt(g) * L for g, L in zip(rates, ops)]
        self.c_ops = ops

    def _mat(self, x):
        if hasattr(x, "to_matrix"):
            return np.asarray(x.to_matrix(self.num_qubits), dtype=complex)
        return np.asarray(x, dtype=complex)

    def H(self, t: float) -> np.ndarray:
        return np.asarray(self._H(t), dtype=complex) if callable(self._H) else self._H

    @property
    def time_dependent(self) -> bool:
        return callable(self._H)

    def liouvillian(self) -> np.ndarray:
        """Superoperator acting on row-stacked ``vec(rho)`` (time-independent ``H`` only)."""
        if self.time_dependent:
            raise ValueError("the Liouvillian is defined for a time-independent Hamiltonian")
        H = self._H
        d = H.shape[0]
        Id = np.eye(d)
        L = -1j * (np.kron(H, Id) - np.kron(Id, H.T))
        for c in self.c_ops:
            cdc = c.conj().T @ c
            L += np.kron(c, c.conj()) - 0.5 * (np.kron(cdc, Id) + np.kron(Id, cdc.T))
        return L

    def steady_state(self) -> np.ndarray:
        L = self.liouvillian()
        d = int(round(np.sqrt(L.shape[0])))
        A = np.vstack([L, np.eye(d).reshape(1, -1)])
        rhs = np.zeros(L.shape[0] + 1, dtype=complex)
        rhs[-1] = 1
        v, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        rho = v.reshape(d, d)
        return (rho + rho.conj().T) / 2

    def evolve(self, rho0: np.ndarray, times: Sequence[float], e_ops: Sequence[Any] = (), *,
               method: str = "rk45", rtol: float = 1e-8, atol: float = 1e-10,
               max_step: float | None = None) -> LindbladResult:
        """Return ``rho`` at each requested time (``times[0]`` is the start).

        ``method="rk45"`` uses adaptive Dormand-Prince steps; ``"expm"`` exponentiates
        the Liouvillian (time-independent problems only).
        """
        times = np.asarray(times, dtype=float)
        rho = np.asarray(rho0, dtype=complex)
        if rho.ndim == 1:
            rho = np.outer(rho, rho.conj())
        e_mats = [self._mat(e) for e in e_ops]
        states = [rho.copy()]
        steps = 0
        if method == "expm":
            Lv = self.liouvillian()
            for t0, t1 in zip(times[:-1], times[1:]):
                rho = (sla.expm(Lv * (t1 - t0)) @ rho.reshape(-1)).reshape(rho.shape)
                states.append(rho)
                steps += 1
        elif method == "rk45":
            def f(t: float, r: np.ndarray) -> np.ndarray:
                return lindblad_rhs(self.H(t), self.c_ops, r)

            span = times[-1] - times[0] if len(times) > 1 else 0.0
            h = span / 100 if span > 0 else 0.0
            t = times[0]
            for t_next in times[1:]:
                while t < t_next - 1e-15:
                    h = min(h, t_next - t)
                    if max_step is not None:
                        h = min(h, max_step)
                    k = []
                    for i in range(7):
                        acc = rho + h * sum(a * kk for a, kk in zip(_A[i], k)) if i else rho
                        k.append(f(t + _C[i] * h, acc))
                    y5 = rho + h * sum(b * kk for b, kk in zip(_B5, k))
                    y4 = rho + h * sum(b * kk for b, kk in zip(_B4, k))
                    scale = atol + rtol * np.maximum(np.abs(rho), np.abs(y5))
                    err = float(np.sqrt(np.mean(np.abs((y5 - y4) / scale) ** 2)))
                    steps += 1
                    if err <= 1.0:
                        t += h
                        rho = y5
                    fac = 0.9 * err ** (-1 / 5) if err > 0 else 5.0
                    h = h * min(5.0, max(0.2, fac))
                states.append(rho.copy())
        else:
            raise ValueError(f"unknown method {method!r}")
        expect = np.array([[np.real(np.trace(e @ s)) for s in states] for e in e_mats]) if e_mats else \
            np.zeros((0, len(states)))
        return LindbladResult(times, states, expect, steps)
