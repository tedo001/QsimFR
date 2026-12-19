"""Error mitigation: zero-noise extrapolation and probabilistic error cancellation.

Zero-noise extrapolation (ZNE)
    The noise is amplified by unitary folding, ``G -> G (G^dag G)^k``, which
    leaves the ideal circuit unchanged while multiplying its error by roughly
    the *scale factor* ``lambda = 1 + 2k``.  Expectation values measured at
    several scale factors are extrapolated back to ``lambda = 0``.

Probabilistic error cancellation (PEC)
    For Pauli/depolarizing gate noise the inverse noise channel is a
    quasi-probability mixture of Pauli operations.  Sampling a Pauli after every
    noisy gate from ``|q|/gamma`` and reweighting by ``gamma * sign(q)`` gives an
    unbiased estimator of the noiseless expectation value; the variance grows
    with ``gamma^2``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import curve_fit

from ..ir.circuit import Barrier, GateOp, Measurement, QCircuit
from ..ir.gates import get_gate

__all__ = [
    "fold_global",
    "fold_gates_at_random",
    "fold_gates_from_left",
    "richardson_extrapolate",
    "linear_extrapolate",
    "polynomial_extrapolate",
    "exponential_extrapolate",
    "zne",
    "ZNEResult",
    "depolarizing_quasi_probabilities",
    "pec_sample",
    "pec",
    "PECResult",
]


# ---------------------------------------------------------------------------
# folding
# ---------------------------------------------------------------------------
def _split_body(circuit: QCircuit) -> tuple[list[GateOp], list]:
    body: list[GateOp] = []
    tail: list = []
    for ins in circuit.data:
        if isinstance(ins, Measurement):
            tail.append(ins)
        elif tail and not isinstance(ins, Barrier):
            raise ValueError("folding requires all measurements at the end of the circuit")
        elif isinstance(ins, GateOp):
            body.append(ins)
        elif isinstance(ins, Barrier):
            continue
        else:
            raise ValueError(f"cannot fold instruction {ins!r}")
    return body, tail


def _rebuild(circuit: QCircuit, ops: list) -> QCircuit:
    new = circuit.copy_empty()
    new.data = list(ops)
    new.global_phase = circuit.global_phase
    return new


def fold_global(circuit: QCircuit, scale: float) -> QCircuit:
    """``U -> U (U^dag U)^k`` followed by a partial fold of the last gates.

    The achieved scale is ``1 + 2k + 2 m / d`` for ``d`` gates, the closest
    value not larger than ``scale`` that this construction allows.
    """
    if scale < 1:
        raise ValueError("scale factors must be >= 1")
    body, tail = _split_body(circuit)
    d = len(body)
    k = int((scale - 1) // 2)
    m = int(round(((scale - 1) / 2 - k) * d))
    inv = [op.inverse() for op in reversed(body)]
    ops = list(body)
    for _ in range(k):
        ops += inv + body
    if m:
        last = body[d - m:]
        ops += [op.inverse() for op in reversed(last)] + last
    return _rebuild(circuit, ops + tail)


def _fold_selected(circuit: QCircuit, counts: Sequence[int]) -> QCircuit:
    body, tail = _split_body(circuit)
    ops = []
    for op, c in zip(body, counts):
        ops.append(op)
        for _ in range(c):
            ops += [op.inverse(), op]
    return _rebuild(circuit, ops + tail)


def _local_counts(d: int, scale: float, order: Sequence[int]) -> list[int]:
    k = int((scale - 1) // 2)
    m = int(round(((scale - 1) / 2 - k) * d))
    counts = [k] * d
    for i in order[:m]:
        counts[i] += 1
    return counts


def fold_gates_at_random(circuit: QCircuit, scale: float, seed: int | None = None) -> QCircuit:
    """Fold individual gates ``G -> G G^dag G``, choosing the partial set at random."""
    body, _ = _split_body(circuit)
    order = list(np.random.default_rng(seed).permutation(len(body)))
    return _fold_selected(circuit, _local_counts(len(body), scale, order))


def fold_gates_from_left(circuit: QCircuit, scale: float) -> QCircuit:
    body, _ = _split_body(circuit)
    return _fold_selected(circuit, _local_counts(len(body), scale, list(range(len(body)))))


def achieved_scale(original: QCircuit, folded: QCircuit) -> float:
    a = sum(isinstance(i, GateOp) for i in original.data)
    b = sum(isinstance(i, GateOp) for i in folded.data)
    return b / a if a else 1.0


# ---------------------------------------------------------------------------
# extrapolation
# ---------------------------------------------------------------------------
def richardson_extrapolate(scales: Sequence[float], values: Sequence[float]) -> float:
    """Lagrange-polynomial (Richardson) extrapolation to zero noise."""
    s = np.asarray(scales, dtype=float)
    v = np.asarray(values, dtype=float)
    if len(set(s.tolist())) != len(s):
        raise ValueError("scale factors must be distinct")
    total = 0.0
    for i in range(len(s)):
        w = 1.0
        for j in range(len(s)):
            if i != j:
                w *= s[j] / (s[j] - s[i])
        total += w * v[i]
    return float(total)


def polynomial_extrapolate(scales: Sequence[float], values: Sequence[float], order: int = 2) -> float:
    if order >= len(scales):
        raise ValueError("polynomial order must be smaller than the number of points")
    coeffs = np.polyfit(np.asarray(scales, float), np.asarray(values, float), order)
    return float(np.polyval(coeffs, 0.0))


def linear_extrapolate(scales: Sequence[float], values: Sequence[float]) -> float:
    return polynomial_extrapolate(scales, values, 1)


def exponential_extrapolate(scales: Sequence[float], values: Sequence[float],
                            asymptote: float | None = None) -> float:
    """Fit ``a + b * exp(-c * lambda)`` and return ``a + b``.

    With a known ``asymptote`` (e.g. 0 for a traceless observable under
    depolarizing noise) the fit is linear in ``log|value - asymptote|``.
    """
    s = np.asarray(scales, dtype=float)
    v = np.asarray(values, dtype=float)
    if asymptote is not None:
        shifted = v - asymptote
        sign = np.sign(shifted.mean()) or 1.0
        mag = np.clip(np.abs(shifted), 1e-300, None)
        slope, intercept = np.polyfit(s, np.log(mag), 1)
        return float(asymptote + sign * math.exp(intercept))
    if len(s) < 3:
        raise ValueError("exponential extrapolation without an asymptote needs >= 3 points")

    def model(x, a, b, c):
        return a + b * np.exp(-c * x)

    slope, intercept = np.polyfit(s, v, 1)
    p0 = (v[-1], v[0] - v[-1] if v[0] != v[-1] else 1e-3, 0.5)
    try:
        (a, b, c), _ = curve_fit(model, s, v, p0=p0, maxfev=20000)
    except RuntimeError:
        return float(intercept)
    return float(a + b)


_EXTRAPOLATORS: dict[str, Callable] = {
    "richardson": richardson_extrapolate,
    "linear": linear_extrapolate,
    "polynomial": polynomial_extrapolate,
    "exponential": exponential_extrapolate,
}
_FOLDERS: dict[str, Callable] = {
    "global": fold_global,
    "random": fold_gates_at_random,
    "left": fold_gates_from_left,
}


@dataclass
class ZNEResult:
    value: float
    scales: list[float]
    values: list[float]
    method: str


def zne(executor: Callable[[QCircuit], float], circuit: QCircuit, scales: Sequence[float] = (1, 3, 5), *,
        folding: str = "global", extrapolation: str = "richardson", seed: int | None = None,
        **extrapolation_options) -> ZNEResult:
    """Zero-noise extrapolation of ``executor(circuit)`` (a noisy expectation value)."""
    fold = _FOLDERS[folding]
    achieved, values = [], []
    for s in scales:
        folded = fold(circuit, s, seed) if folding == "random" else fold(circuit, s)
        achieved.append(achieved_scale(circuit, folded))
        values.append(float(executor(folded)))
    value = _EXTRAPOLATORS[extrapolation](achieved, values, **extrapolation_options)
    return ZNEResult(value, achieved, values, f"{folding}/{extrapolation}")


# ---------------------------------------------------------------------------
# probabilistic error cancellation
# ---------------------------------------------------------------------------
def depolarizing_quasi_probabilities(p: float, num_qubits: int) -> dict[str, float]:
    """Quasi-probabilities of the inverse of :func:`~qsimfr.simulators.channels.depolarizing`.

    The channel ``(1-p) rho + p/(4^n-1) sum_{P != I} P rho P`` scales every
    non-identity Pauli by ``f = 1 - p 4^n / (4^n - 1)``; its inverse is
    ``a rho + b sum_{P != I} P rho P`` with ``b = (1 - 1/f) / 4^n`` and
    ``a = 1/f + b``.
    """
    import itertools

    d2 = 4**num_qubits
    f = 1 - p * d2 / (d2 - 1)
    if f <= 0:
        raise ValueError("depolarizing noise too strong to invert")
    b = (1 - 1 / f) / d2
    a = 1 / f + b
    words = ["".join(w) for w in itertools.product("IXYZ", repeat=num_qubits)]
    return {w: (a if set(w) == {"I"} else b) for w in words}


@dataclass
class PECResult:
    value: float
    std_error: float
    gamma: float
    num_samples: int
    samples: list[float] = field(default_factory=list, repr=False)


def _pauli_ops(word: str, qubits: Sequence[int]) -> list[GateOp]:
    return [GateOp(get_gate(c.lower()), (q,), (), ("noiseless",)) for c, q in zip(word, qubits) if c != "I"]


def pec_sample(circuit: QCircuit, p1: float, p2: float = 0.0, *, rng: np.random.Generator | None = None
               ) -> tuple[QCircuit, float, float]:
    """Draw one PEC circuit: returns ``(circuit, sign, gamma)``."""
    rng = rng or np.random.default_rng()
    reps = {1: depolarizing_quasi_probabilities(p1, 1) if p1 > 0 else None,
            2: depolarizing_quasi_probabilities(p2, 2) if p2 > 0 else None}
    tables = {}
    for k, qp in reps.items():
        if qp is None:
            continue
        words = list(qp)
        q = np.array([qp[w] for w in words])
        g = float(np.abs(q).sum())
        tables[k] = (words, np.abs(q) / g, np.sign(q), g)
    ops = []
    sign = 1.0
    gamma = 1.0
    for ins in circuit.data:
        ops.append(ins)
        if isinstance(ins, GateOp) and "noiseless" not in ins.annotations and len(ins.qubits) in tables:
            words, probs, signs, g = tables[len(ins.qubits)]
            i = rng.choice(len(words), p=probs)
            ops.extend(_pauli_ops(words[i], ins.qubits))
            sign *= signs[i]
            gamma *= g
    return _rebuild(circuit, ops), float(sign), gamma


def pec(executor: Callable[[QCircuit], float], circuit: QCircuit, p1: float, p2: float = 0.0, *,
        num_samples: int = 500, seed: int | None = None) -> PECResult:
    """PEC estimate of the noiseless value of ``executor(circuit)``.

    ``executor`` must evaluate circuits under the same depolarizing noise
    (``p1`` after one-qubit gates, ``p2`` after two-qubit gates) while treating
    the inserted Pauli corrections (annotated ``noiseless``) as ideal.
    """
    rng = np.random.default_rng(seed)
    samples = []
    gamma = 1.0
    for _ in range(num_samples):
        c, sign, gamma = pec_sample(circuit, p1, p2, rng=rng)
        samples.append(sign * gamma * float(executor(c)))
    arr = np.asarray(samples)
    return PECResult(float(arr.mean()), float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0,
                     gamma, num_samples, samples)
