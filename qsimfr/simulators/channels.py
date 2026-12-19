"""Quantum channels in Kraus form, and classical readout errors.

Every constructor returns a :class:`KrausChannel` whose operators satisfy
``sum_k K_k^dag K_k = I`` (checked on construction).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

__all__ = [
    "KrausChannel",
    "ReadoutError",
    "depolarizing",
    "amplitude_damping",
    "generalized_amplitude_damping",
    "phase_damping",
    "thermal_relaxation",
    "bit_flip",
    "phase_flip",
    "pauli_channel",
    "reset_channel",
    "compose_channels",
    "pauli_matrices",
    "apply_readout",
]

_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_PAULI = {"I": _I, "X": _X, "Y": _Y, "Z": _Z}


def pauli_matrices(num_qubits: int) -> dict[str, np.ndarray]:
    """All ``4^n`` Pauli words on ``num_qubits`` qubits (qubit 0 leftmost)."""
    out = {}
    for word in itertools.product("IXYZ", repeat=num_qubits):
        m = np.ones((1, 1), dtype=complex)
        for c in word:
            m = np.kron(m, _PAULI[c])
        out["".join(word)] = m
    return out


@dataclass
class KrausChannel:
    """A CPTP map ``rho -> sum_k K_k rho K_k^dag`` on ``num_qubits`` qubits."""

    operators: list[np.ndarray]
    name: str = "channel"

    def __post_init__(self):
        ops = [np.asarray(k, dtype=complex) for k in self.operators]
        ops = [k for k in ops if np.linalg.norm(k) > 1e-15]
        if not ops:
            raise ValueError("a channel needs at least one non-zero Kraus operator")
        d = ops[0].shape[0]
        if any(k.shape != (d, d) for k in ops):
            raise ValueError("Kraus operators must be square and of equal size")
        total = sum(k.conj().T @ k for k in ops)
        if not np.allclose(total, np.eye(d), atol=1e-9):
            raise ValueError(f"channel '{self.name}' is not trace preserving")
        self.operators = ops

    @property
    def num_qubits(self) -> int:
        return int(round(math.log2(self.operators[0].shape[0])))

    @property
    def is_unitary_mixture(self) -> bool:
        """True if every Kraus operator is proportional to a unitary."""
        for k in self.operators:
            g = k.conj().T @ k
            if not np.allclose(g, g[0, 0] * np.eye(len(g)), atol=1e-12):
                return False
        return True

    def apply(self, rho: np.ndarray) -> np.ndarray:
        return sum(k @ rho @ k.conj().T for k in self.operators)

    def superoperator(self) -> np.ndarray:
        """Row-stacking superoperator ``S`` with ``vec(E(rho)) = S vec(rho)``."""
        return sum(np.kron(k, k.conj()) for k in self.operators)

    def ptm(self) -> np.ndarray:
        """Pauli transfer matrix ``R_ij = Tr(P_i E(P_j)) / d``."""
        paulis = list(pauli_matrices(self.num_qubits).values())
        d = 2**self.num_qubits
        return np.array([[np.trace(pi @ self.apply(pj)).real / d for pj in paulis] for pi in paulis])

    def compose(self, other: "KrausChannel") -> "KrausChannel":
        """The channel ``other`` followed by ``self``."""
        return KrausChannel([a @ b for a in self.operators for b in other.operators], f"{self.name}*{other.name}")

    def tensor(self, other: "KrausChannel") -> "KrausChannel":
        return KrausChannel([np.kron(a, b) for a in self.operators for b in other.operators],
                            f"{self.name}x{other.name}")


def compose_channels(*channels: KrausChannel) -> KrausChannel:
    """Sequential composition, first argument applied first."""
    out = channels[0]
    for c in channels[1:]:
        out = c.compose(out)
    return out


# ---------------------------------------------------------------------------
# standard channels
# ---------------------------------------------------------------------------
def depolarizing(p: float, num_qubits: int = 1) -> KrausChannel:
    """``rho -> (1 - p) rho + p / (4^n - 1) * sum_{P != I} P rho P``.

    ``p`` is the total Pauli-error probability.  ``p = 1 - 1/4^n`` (``3/4`` for
    one qubit) gives the completely depolarizing channel.
    """
    if not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1]")
    words = pauli_matrices(num_qubits)
    m = len(words) - 1
    ops = [math.sqrt(1 - p) * words["I" * num_qubits]]
    ops += [math.sqrt(p / m) * mat for w, mat in words.items() if set(w) != {"I"}]
    return KrausChannel(ops, f"depolarizing({p:g})")


def pauli_channel(probs: dict[str, float]) -> KrausChannel:
    """Mixture of Pauli words, e.g. ``{"X": 0.01, "Z": 0.02}``; identity gets the rest."""
    n = len(next(iter(probs)))
    words = pauli_matrices(n)
    rest = 1 - sum(probs.values())
    if rest < -1e-12:
        raise ValueError("Pauli probabilities exceed 1")
    ops = [math.sqrt(max(rest, 0.0)) * words["I" * n]]
    ops += [math.sqrt(q) * words[w] for w, q in probs.items() if q > 0 and set(w) != {"I"}]
    return KrausChannel(ops, "pauli")


def bit_flip(p: float) -> KrausChannel:
    return pauli_channel({"X": p})


def phase_flip(p: float) -> KrausChannel:
    return pauli_channel({"Z": p})


def amplitude_damping(gamma: float) -> KrausChannel:
    """Energy relaxation ``|1> -> |0>`` with probability ``gamma``."""
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be in [0, 1]")
    k0 = np.array([[1, 0], [0, math.sqrt(1 - gamma)]], dtype=complex)
    k1 = np.array([[0, math.sqrt(gamma)], [0, 0]], dtype=complex)
    return KrausChannel([k0, k1], f"amplitude_damping({gamma:g})")


def generalized_amplitude_damping(gamma: float, excited_population: float) -> KrausChannel:
    """Relaxation towards a thermal state with excited-state population ``excited_population``."""
    p = 1 - excited_population
    s = math.sqrt(1 - gamma)
    g = math.sqrt(gamma)
    ops = [
        math.sqrt(p) * np.array([[1, 0], [0, s]]),
        math.sqrt(p) * np.array([[0, g], [0, 0]]),
        math.sqrt(1 - p) * np.array([[s, 0], [0, 1]]),
        math.sqrt(1 - p) * np.array([[0, 0], [g, 0]]),
    ]
    return KrausChannel(ops, "generalized_amplitude_damping")


def phase_damping(lam: float) -> KrausChannel:
    """Pure dephasing: off-diagonal elements shrink by ``sqrt(1 - lam)``."""
    if not 0 <= lam <= 1:
        raise ValueError("lambda must be in [0, 1]")
    k0 = np.array([[1, 0], [0, math.sqrt(1 - lam)]], dtype=complex)
    k1 = np.array([[0, 0], [0, math.sqrt(lam)]], dtype=complex)
    return KrausChannel([k0, k1], f"phase_damping({lam:g})")


def thermal_relaxation(t1: float, t2: float, time: float, excited_population: float = 0.0) -> KrausChannel:
    """Relaxation (``T1``) and dephasing (``T2 <= 2 T1``) acting for ``time``.

    Populations relax as ``exp(-t/T1)`` and coherences decay as ``exp(-t/T2)``.
    """
    if t1 <= 0 or t2 <= 0:
        raise ValueError("T1 and T2 must be positive")
    if t2 > 2 * t1 + 1e-15:
        raise ValueError("physical relaxation requires T2 <= 2*T1")
    if time <= 0:
        return KrausChannel([np.eye(2)], "identity")
    gamma = 1 - math.exp(-time / t1)
    amp = (generalized_amplitude_damping(gamma, excited_population) if excited_population > 0
           else amplitude_damping(gamma))
    # amplitude damping alone shrinks coherences by sqrt(1-gamma) = exp(-t/2T1);
    # add pure dephasing for the remaining exp(-t/T2 + t/2T1)
    rest = math.exp(-time / t2 + time / (2 * t1))
    lam = min(max(1 - rest**2, 0.0), 1.0)
    ch = phase_damping(lam).compose(amp) if lam > 1e-15 else amp
    ch.name = f"thermal_relaxation(t={time:g})"
    return ch


def reset_channel(p0: float = 1.0) -> KrausChannel:
    """Reset to ``|0>`` with probability ``p0`` (and to ``|1>`` otherwise)."""
    ops = [
        math.sqrt(p0) * np.array([[1, 0], [0, 0]]),
        math.sqrt(p0) * np.array([[0, 1], [0, 0]]),
        math.sqrt(1 - p0) * np.array([[0, 0], [1, 0]]),
        math.sqrt(1 - p0) * np.array([[0, 0], [0, 1]]),
    ]
    return KrausChannel(ops, "reset")


# ---------------------------------------------------------------------------
# readout
# ---------------------------------------------------------------------------
@dataclass
class ReadoutError:
    """Classical assignment error of one qubit.

    ``p01`` = P(read 1 | prepared 0), ``p10`` = P(read 0 | prepared 1).
    """

    p01: float = 0.0
    p10: float = 0.0

    @property
    def matrix(self) -> np.ndarray:
        """Column-stochastic ``M[read, prepared]``."""
        return np.array([[1 - self.p01, self.p10], [self.p01, 1 - self.p10]])


def apply_readout(probs: np.ndarray, errors: Sequence[ReadoutError | None]) -> np.ndarray:
    """Apply per-qubit readout errors to ``probs`` of shape ``(..., 2^k)``."""
    k = len(errors)
    lead = probs.shape[:-1]
    t = np.asarray(probs, dtype=float).reshape(lead + (2,) * k)
    off = len(lead)
    for i, e in enumerate(errors):
        if e is None or (e.p01 == 0 and e.p10 == 0):
            continue
        t = np.moveaxis(np.tensordot(e.matrix, t, axes=([1], [off + i])), 0, off + i)
    return t.reshape(lead + (2**k,))

