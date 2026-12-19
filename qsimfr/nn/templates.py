"""Circuit templates: data encodings and trainable ansatze.

Every template is a small callable object that appends gates to a
:class:`~qsimfr.ir.QCircuit`::

    sel = StronglyEntanglingLayers(layers=2)
    w = sel.init_params(num_qubits=4, seed=1)        # shape sel.shape(4)
    qc = QCircuit(4)
    AngleEncoding()(qc, x)
    sel(qc, w)

Inputs and weights may be numbers, NumPy arrays or symbolic parameters
(object arrays of :class:`~qsimfr.ir.Param`, as produced when a template is
used inside a ``@qkernel``), so every template is differentiable through the
kernel machinery.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Sequence

import numpy as np

from ..ir.circuit import QCircuit
from ..ir.fermion import excitation_generator, hartree_fock_bits, uccsd_excitations
from ..ir.params import ParamExpr, arctan2, sqrt

__all__ = [
    "Template",
    "AngleEncoding",
    "AmplitudeEncoding",
    "IQPEncoding",
    "ZZFeatureMap",
    "HardwareEfficientAnsatz",
    "StronglyEntanglingLayers",
    "QCNNLayer",
    "QCNN",
    "UCCSD",
    "entangling_pairs",
    "multiplexed_rotation",
    "apply_pauli_rotation",
]


def _wires(qc: QCircuit, wires: Sequence[int] | None) -> list[int]:
    return list(range(qc.num_qubits)) if wires is None else [int(w) for w in wires]


def _flat(x) -> list:
    if isinstance(x, ParamExpr):
        return [x]
    if hasattr(x, "detach"):  # torch tensor given directly
        x = x.detach().cpu().numpy()
    arr = np.asarray(x, dtype=object)
    return list(arr.ravel())


def _is_zero(v) -> bool:
    if isinstance(v, ParamExpr):
        return v.is_constant and abs(float(v)) < 1e-14
    try:
        return abs(complex(v)) < 1e-14
    except TypeError:
        return False


def _num(v):
    """Plain float for numeric scalars, the expression itself otherwise."""
    if isinstance(v, ParamExpr):
        return float(v) if v.is_constant else v
    return float(np.real(v))


def entangling_pairs(wires: Sequence[int], pattern: str = "linear") -> list[tuple[int, int]]:
    """Qubit pairs for ``linear``, ``circular``, ``full`` or ``pairwise`` (brick-wall) entanglement."""
    w = list(wires)
    n = len(w)
    if n < 2:
        return []
    if pattern == "linear":
        return [(w[i], w[i + 1]) for i in range(n - 1)]
    if pattern == "circular":
        pairs = [(w[i], w[i + 1]) for i in range(n - 1)]
        return pairs + ([(w[-1], w[0])] if n > 2 else [])
    if pattern == "full":
        return list(itertools.combinations(w, 2))
    if pattern == "pairwise":
        return [(w[i], w[i + 1]) for i in range(0, n - 1, 2)] + [(w[i], w[i + 1]) for i in range(1, n - 1, 2)]
    raise ValueError(f"unknown entanglement pattern {pattern!r}")


class Template:
    """Base class: ``shape(num_qubits)`` describes the weights (``()`` for encodings)."""

    def shape(self, num_qubits: int) -> tuple[int, ...]:
        return ()

    def init_params(self, num_qubits: int, seed: int | None = None, scale: float = 2 * math.pi) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.uniform(0, scale, size=self.shape(num_qubits))

    def __call__(self, qc: QCircuit, *args, wires: Sequence[int] | None = None) -> QCircuit:
        raise NotImplementedError

    def __repr__(self) -> str:
        fields = ", ".join(f"{k}={v!r}" for k, v in vars(self).items())
        return f"{type(self).__name__}({fields})"


# ---------------------------------------------------------------------------
# encodings
# ---------------------------------------------------------------------------
class AngleEncoding(Template):
    """One rotation per feature: ``R_axis(scale * x_i)`` on wire ``i``."""

    def __init__(self, rotation: str = "Y", scale: float = 1.0, hadamard: bool = False):
        rotation = rotation.upper()
        if rotation not in ("X", "Y", "Z"):
            raise ValueError("rotation must be X, Y or Z")
        self.rotation = rotation
        self.scale = scale
        self.hadamard = hadamard

    def __call__(self, qc, x, wires=None):
        ws = _wires(qc, wires)
        feats = _flat(x)
        if len(feats) > len(ws):
            raise ValueError(f"{len(feats)} features do not fit on {len(ws)} wires")
        gate = {"X": qc.rx, "Y": qc.ry, "Z": qc.rz}[self.rotation]
        for f, q in zip(feats, ws):
            if self.hadamard:
                qc.h(q)
            gate(self.scale * f if self.scale != 1.0 else f, q)
        return qc


def multiplexed_rotation(qc: QCircuit, axis: str, angles: Sequence[Any], controls: Sequence[int],
                         target: int) -> QCircuit:
    """Uniformly controlled ``R_axis``: angle ``angles[j]`` when the controls read ``j``.

    ``controls[0]`` is the most significant bit of ``j``.  Uses the recursive
    split ``UC(a) = UC((a_L + a_R)/2) CX UC((a_L - a_R)/2) CX``; halves that are
    identically zero are skipped.
    """
    angles = list(angles)
    if len(angles) != 2 ** len(controls):
        raise ValueError("need 2**len(controls) angles")
    rot = {"Y": qc.ry, "Z": qc.rz}[axis.upper()]
    if not controls:
        if not _is_zero(angles[0]):
            rot(_num(angles[0]), target)
        return qc
    half = len(angles) // 2
    lo, hi = angles[:half], angles[half:]
    mean = [(a + b) / 2 for a, b in zip(lo, hi)]
    diff = [(a - b) / 2 for a, b in zip(lo, hi)]
    multiplexed_rotation(qc, axis, mean, controls[1:], target)
    if not all(_is_zero(d) for d in diff):
        qc.cx(controls[0], target)
        multiplexed_rotation(qc, axis, diff, controls[1:], target)
        qc.cx(controls[0], target)
    return qc


class AmplitudeEncoding(Template):
    """Prepare ``sum_i x_i |i> / ||x||`` from ``|0...0>`` (wire 0 is the most significant bit).

    Real inputs, numeric or symbolic, use a tree of uniformly controlled RY
    rotations whose angles are ``2 atan2(||right||, ||left||)`` of each block,
    so normalisation is implicit and the template is differentiable.  Complex
    NumPy inputs additionally get a tree of uniformly controlled RZ phases.
    Shorter inputs are padded with ``pad_with``.
    """

    def __init__(self, pad_with: float | None = None, normalize: bool = True):
        self.pad_with = pad_with
        self.normalize = normalize

    def __call__(self, qc, x, wires=None):
        ws = _wires(qc, wires)
        n = len(ws)
        dim = 2**n
        vals = _flat(x)
        if len(vals) > dim:
            raise ValueError(f"{len(vals)} amplitudes do not fit on {n} wires")
        if len(vals) < dim:
            if self.pad_with is None:
                raise ValueError(f"need {dim} amplitudes (or pass pad_with=...)")
            vals = vals + [self.pad_with] * (dim - len(vals))
        symbolic = any(isinstance(v, ParamExpr) and not v.is_constant for v in vals)
        is_complex = not symbolic and any(abs(np.imag(complex(_num_c(v)))) > 1e-15 for v in vals)
        if not symbolic:
            arr = np.array([_num_c(v) for v in vals], dtype=complex)
            norm = np.linalg.norm(arr)
            if norm < 1e-15:
                raise ValueError("cannot encode the zero vector")
            if not self.normalize and abs(norm - 1) > 1e-8:
                raise ValueError(f"input has norm {norm:.6g}; pass normalize=True to rescale")
            mags = np.abs(arr) if is_complex else np.real(arr)
            vals = [float(v) for v in mags]
            phases = np.angle(arr) if is_complex else None
        else:
            phases = None
        self._ry_tree(qc, vals, ws)
        if phases is not None:
            self._rz_tree(qc, list(phases), ws)
        return qc

    @staticmethod
    def _norm(block):
        if all(not isinstance(v, ParamExpr) or v.is_constant for v in block):
            return math.sqrt(sum(_num(v) ** 2 for v in block))
        acc = 0
        for v in block:
            if not _is_zero(v):
                acc = acc + v * v
        return sqrt(acc)

    def _ry_tree(self, qc, vals, ws):
        n = len(ws)
        for k in range(n):
            size = 2 ** (n - k)
            angles = []
            for j in range(2**k):
                block = vals[j * size:(j + 1) * size]
                left, right = block[: size // 2], block[size // 2:]
                if size == 2:
                    a, b = left[0], right[0]
                else:
                    a, b = self._norm(left), self._norm(right)
                if _is_zero(a) and _is_zero(b):
                    angles.append(0.0)
                else:
                    angles.append(2 * arctan2(b, a))
            multiplexed_rotation(qc, "Y", angles, ws[:k], ws[k])

    @staticmethod
    def _rz_tree(qc, phases, ws):
        psi = list(phases)
        for k in range(len(ws) - 1, -1, -1):
            angles = [psi[2 * j + 1] - psi[2 * j] for j in range(len(psi) // 2)]
            psi = [(psi[2 * j] + psi[2 * j + 1]) / 2 for j in range(len(psi) // 2)]
            multiplexed_rotation(qc, "Z", angles, ws[:k], ws[k])
        if abs(psi[0]) > 1e-15:
            qc.gphase(float(psi[0]))


def _num_c(v):
    if isinstance(v, ParamExpr):
        return complex(float(v))
    return complex(v)


class IQPEncoding(Template):
    """Instantaneous-quantum-polynomial encoding: ``(H, RZ(x_i), RZZ(x_i x_j))`` repeated."""

    def __init__(self, reps: int = 1, pattern: str = "full"):
        self.reps = reps
        self.pattern = pattern

    def __call__(self, qc, x, wires=None):
        ws = _wires(qc, wires)
        feats = _flat(x)
        if len(feats) != len(ws):
            raise ValueError("IQPEncoding needs one feature per wire")
        idx = {w: i for i, w in enumerate(ws)}
        for _ in range(self.reps):
            for q in ws:
                qc.h(q)
            for f, q in zip(feats, ws):
                qc.rz(f, q)
            for a, b in entangling_pairs(ws, self.pattern):
                qc.rzz(feats[idx[a]] * feats[idx[b]], a, b)
        return qc


class ZZFeatureMap(Template):
    """Second-order Pauli-Z feature map.

    Each repetition applies ``H`` and ``P(alpha x_i)`` to every wire and
    ``CX P(alpha (pi - x_i)(pi - x_j)) CX`` to each entangled pair.
    """

    def __init__(self, reps: int = 2, entanglement: str = "full", alpha: float = 2.0):
        self.reps = reps
        self.entanglement = entanglement
        self.alpha = alpha

    def __call__(self, qc, x, wires=None):
        ws = _wires(qc, wires)
        feats = _flat(x)
        if len(feats) != len(ws):
            raise ValueError("ZZFeatureMap needs one feature per wire")
        idx = {w: i for i, w in enumerate(ws)}
        for _ in range(self.reps):
            for q in ws:
                qc.h(q)
            for f, q in zip(feats, ws):
                qc.p(self.alpha * f, q)
            for a, b in entangling_pairs(ws, self.entanglement):
                phi = self.alpha * (math.pi - feats[idx[a]]) * (math.pi - feats[idx[b]])
                qc.cx(a, b)
                qc.p(phi, b)
                qc.cx(a, b)
        return qc


# ---------------------------------------------------------------------------
# ansatze
# ---------------------------------------------------------------------------
class HardwareEfficientAnsatz(Template):
    """Layers of single-qubit rotations followed by a fixed entangler.

    Weights have shape ``(layers, num_qubits, len(rotations))``; with
    ``final_rotation`` an extra rotation layer closes the circuit, giving
    ``(layers + 1, num_qubits, len(rotations))``.
    """

    def __init__(self, layers: int = 1, rotations: Sequence[str] = ("ry", "rz"), entangler: str = "cx",
                 entanglement: str = "linear", final_rotation: bool = False):
        self.layers = layers
        self.rotations = tuple(r.lower() for r in rotations)
        if set(self.rotations) - {"rx", "ry", "rz"}:
            raise ValueError("rotations must be drawn from rx, ry, rz")
        if entangler not in ("cx", "cz", "iswap", "rzz"):
            raise ValueError("entangler must be cx, cz, iswap or rzz")
        self.entangler = entangler
        self.entanglement = entanglement
        self.final_rotation = final_rotation

    def shape(self, num_qubits):
        return (self.layers + int(self.final_rotation), num_qubits, len(self.rotations))

    def _rot_layer(self, qc, w, ws):
        for i, q in enumerate(ws):
            for k, r in enumerate(self.rotations):
                getattr(qc, r)(w[i][k], q)

    def __call__(self, qc, weights, wires=None):
        ws = _wires(qc, wires)
        w = np.asarray(weights, dtype=object)
        if w.shape != self.shape(len(ws)):
            raise ValueError(f"weights must have shape {self.shape(len(ws))}, got {w.shape}")
        for layer in range(self.layers):
            self._rot_layer(qc, w[layer], ws)
            for a, b in entangling_pairs(ws, self.entanglement):
                if self.entangler == "rzz":
                    qc.rzz(math.pi / 2, a, b)
                else:
                    getattr(qc, self.entangler)(a, b)
        if self.final_rotation:
            self._rot_layer(qc, w[self.layers], ws)
        return qc


class StronglyEntanglingLayers(Template):
    """General rotations ``RZ RY RZ`` on every wire, then CNOTs with a layer-dependent range.

    In layer ``l`` qubit ``i`` controls qubit ``(i + r_l) mod n`` with
    ``r_l = (l mod (n - 1)) + 1`` unless ``ranges`` is given.  Weights have
    shape ``(layers, num_qubits, 3)``.
    """

    def __init__(self, layers: int = 1, ranges: Sequence[int] | None = None, entangler: str = "cx"):
        self.layers = layers
        self.ranges = None if ranges is None else list(ranges)
        self.entangler = entangler

    def shape(self, num_qubits):
        return (self.layers, num_qubits, 3)

    def __call__(self, qc, weights, wires=None):
        ws = _wires(qc, wires)
        n = len(ws)
        w = np.asarray(weights, dtype=object)
        if w.shape != self.shape(n):
            raise ValueError(f"weights must have shape {self.shape(n)}, got {w.shape}")
        for layer in range(self.layers):
            for i, q in enumerate(ws):
                qc.rz(w[layer, i, 0], q)
                qc.ry(w[layer, i, 1], q)
                qc.rz(w[layer, i, 2], q)
            if n > 1:
                r = self.ranges[layer] if self.ranges is not None else (layer % (n - 1)) + 1
                for i in range(n):
                    getattr(qc, self.entangler)(ws[i], ws[(i + r) % n])
        return qc


class QCNNLayer(Template):
    """One convolution + pooling stage of a quantum convolutional network.

    Convolution: a shared two-qubit block (6 angles) on even then odd
    neighbour pairs.  Pooling: each pair ``(src, sink)`` applies
    ``CRZ(src -> sink)`` and, conditioned on ``src = 0``, ``CRX``, after which
    ``src`` is discarded.  Weights have shape ``(8,)`` and are shared across
    the layer.  Calling the layer returns the remaining wires.
    """

    num_conv = 6
    num_pool = 2

    def shape(self, num_qubits):
        return (self.num_conv + self.num_pool,)

    @staticmethod
    def conv_block(qc, w, a, b):
        qc.ry(w[0], a)
        qc.ry(w[1], b)
        qc.cx(a, b)
        qc.ry(w[2], a)
        qc.rz(w[3], b)
        qc.cx(b, a)
        qc.ry(w[4], a)
        qc.ry(w[5], b)

    @staticmethod
    def pool_block(qc, w, src, sink):
        qc.crz(w[0], src, sink)
        qc.x(src)
        qc.crx(w[1], src, sink)
        qc.x(src)

    def __call__(self, qc, weights, wires=None) -> list[int]:  # type: ignore[override]
        ws = _wires(qc, wires)
        w = list(np.asarray(weights, dtype=object).ravel())
        if len(w) != self.num_conv + self.num_pool:
            raise ValueError("QCNNLayer weights must have 8 entries")
        if len(ws) < 2:
            return ws
        for a, b in entangling_pairs(ws, "pairwise"):
            self.conv_block(qc, w[: self.num_conv], a, b)
        kept = []
        for i in range(0, len(ws) - 1, 2):
            self.pool_block(qc, w[self.num_conv:], ws[i], ws[i + 1])
            kept.append(ws[i + 1])
        if len(ws) % 2:
            kept.append(ws[-1])
        return kept


class QCNN(Template):
    """Stack of :class:`QCNNLayer` stages until one wire remains; weights ``(stages, 8)``.

    Calling it returns the readout wire.
    """

    def __init__(self):
        self.layer = QCNNLayer()

    @staticmethod
    def num_stages(num_qubits: int) -> int:
        return max(1, math.ceil(math.log2(num_qubits))) if num_qubits > 1 else 0

    def shape(self, num_qubits):
        return (self.num_stages(num_qubits), 8)

    def __call__(self, qc, weights, wires=None) -> int:  # type: ignore[override]
        ws = _wires(qc, wires)
        w = np.asarray(weights, dtype=object)
        for s in range(self.num_stages(len(ws))):
            ws = self.layer(qc, w[s], ws)
        return ws[0]


class UCCSD(Template):
    """Unitary coupled-cluster singles and doubles on a Hartree-Fock reference.

    Modes map to qubits with Jordan-Wigner.  Each excitation ``T`` contributes
    ``exp(theta (T - T†))``, compiled exactly into Pauli exponentials.  Weights
    have shape ``(reps, num_excitations)``.
    """

    def __init__(self, num_electrons: int, reps: int = 1, spin_interleaved: bool = True,
                 singles: bool = True, doubles: bool = True, include_reference: bool = True):
        self.num_electrons = num_electrons
        self.reps = reps
        self.spin_interleaved = spin_interleaved
        self.singles = singles
        self.doubles = doubles
        self.include_reference = include_reference
        self._cache: dict[int, list] = {}

    def excitations(self, num_qubits: int):
        return uccsd_excitations(num_qubits, self.num_electrons, spin_interleaved=self.spin_interleaved,
                                 singles=self.singles, doubles=self.doubles)

    def generators(self, num_qubits: int):
        if num_qubits not in self._cache:
            self._cache[num_qubits] = [excitation_generator(c, a) for c, a in self.excitations(num_qubits)]
        return self._cache[num_qubits]

    def shape(self, num_qubits):
        return (self.reps, len(self.excitations(num_qubits)))

    def init_params(self, num_qubits, seed=None, scale=0.0):
        rng = np.random.default_rng(seed)
        return rng.normal(0, scale, size=self.shape(num_qubits)) if scale else np.zeros(self.shape(num_qubits))

    def __call__(self, qc, weights, wires=None):
        ws = _wires(qc, wires)
        n = len(ws)
        w = np.asarray(weights, dtype=object)
        if w.shape != self.shape(n):
            raise ValueError(f"weights must have shape {self.shape(n)}, got {w.shape}")
        if self.include_reference:
            for q, bit in zip(ws, hartree_fock_bits(n, self.num_electrons)):
                if bit:
                    qc.x(q)
        gens = self.generators(n)
        for r in range(self.reps):
            for theta, K in zip(w[r], gens):
                apply_pauli_rotation(qc, K, theta, ws)
        return qc


def apply_pauli_rotation(qc: QCircuit, generator, theta, wires: Sequence[int] | None = None) -> QCircuit:
    """Append ``exp(-i theta G)`` for a Hermitian ``G`` whose Pauli terms commute.

    Each term ``c P`` becomes ``pauliexp(2 c theta, P)``; with commuting terms
    the product is exact.
    """
    ws = _wires(qc, wires)
    for ps, c in generator.terms.items():
        if ps.is_identity:
            continue
        coeff = float(np.real(c))
        word = "".join(p for _, p in ps.ops)
        qs = [ws[q] for q, _ in ps.ops]
        qc.pauliexp(2 * coeff * theta, word, qs)
    return qc

