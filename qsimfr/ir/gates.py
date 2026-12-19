"""Gate library for the qsimfr IR.

Every gate is a :class:`QGate` carrying

* a batched, backend-agnostic matrix builder (NumPy or PyTorch, autograd-safe),
* an optional diagonal builder used by the simulators' fast path,
* the generator spectrum of each parameter, from which both the
  parameter-shift rule (cost level) and the analytic matrix derivative
  (adjoint differentiation) are derived,
* an exact decomposition into smaller gates (used by the transpiler and for
  emitting OpenQASM 3 ``gate`` definitions of non-standard gates).

Matrix conventions: ``rx(t) = exp(-i t X / 2)`` (likewise ``ry``, ``rz``),
``p(l) = diag(1, e^{i l})``, ``u3`` follows the OpenQASM 3 ``U`` gate, and the
first qubit of a gate is the most significant bit of its matrix index (so the
control of ``cx`` is qubit 0 of the gate).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from .._backend import Backend, NumpyBackend, get_backend, is_torch
from .params import ParamExpr, as_expr

__all__ = [
    "ShiftRule",
    "QGate",
    "ControlledGate",
    "InverseGate",
    "PowerGate",
    "UnitaryGate",
    "PauliExpGate",
    "CompositeGate",
    "GATES",
    "STD_GATE_NAMES",
    "get_gate",
    "register_gate",
]

PI = math.pi
_NP = NumpyBackend()


# ---------------------------------------------------------------------------
# shift rules
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ShiftRule:
    """General parameter-shift rule for equidistant frequencies.

    The cost, as a function of the parameter, is a trigonometric polynomial with
    frequencies contained in ``{omega, 2 omega, ..., terms * omega}``.  The exact
    derivative is a linear combination of ``2 * terms`` shifted evaluations.
    """

    omega: float = 1.0
    terms: int = 1

    def recipe(self) -> list[tuple[float, float]]:
        """List of ``(shift, coefficient)`` pairs."""
        out: list[tuple[float, float]] = []
        R = self.terms
        for mu in range(1, R + 1):
            x = (2 * mu - 1) * PI / (2 * R)
            c = (-1) ** (mu - 1) / (4 * R * math.sin(x / 2) ** 2)
            out.append((x / self.omega, c * self.omega))
            out.append((-x / self.omega, -c * self.omega))
        return out


def _rule_from_spectrum(spec: Sequence[float] | None) -> ShiftRule | None:
    if spec is None:
        return None
    vals = sorted(set(round(float(v), 12) for v in spec))
    diffs = sorted({round(b - a, 12) for i, a in enumerate(vals) for b in vals[i + 1 :]})
    diffs = [d for d in diffs if d > 1e-12]
    if not diffs:
        return ShiftRule(1.0, 0)
    w0 = diffs[0]
    for d in diffs:
        r = d / w0
        if abs(r - round(r)) > 1e-9:
            return None
    return ShiftRule(w0, int(round(diffs[-1] / w0)))


def _matrix_omega(spec: Sequence[float] | None) -> float | None:
    if spec is None:
        return None
    mags = {round(abs(float(v)), 12) for v in spec if abs(v) > 1e-12}
    if len(mags) == 1:
        return mags.pop()
    if not mags:
        return 0.0
    return None


# ---------------------------------------------------------------------------
# gate class
# ---------------------------------------------------------------------------
class QGate:
    """A (possibly parametric) unitary gate definition."""

    def __init__(
        self,
        name: str,
        num_qubits: int,
        num_params: int = 0,
        *,
        param_names: Sequence[str] = (),
        matrix_fn: Callable[..., Any] | None = None,
        diag_fn: Callable[..., Any] | None = None,
        const_matrix: np.ndarray | None = None,
        spectra: Sequence[Sequence[float] | None] | None = None,
        std: bool = False,
        inverse_fn: Callable[[tuple], tuple["QGate", tuple]] | None = None,
        decomp_fn: Callable[[tuple], list] | None = None,
        self_inverse: bool = False,
    ):
        self.name = name
        self.num_qubits = num_qubits
        self.num_params = num_params
        self.param_names = tuple(param_names) or tuple(f"p{i}" for i in range(num_params))
        self._matrix_fn = matrix_fn
        self._diag_fn = diag_fn
        self._const = None if const_matrix is None else np.asarray(const_matrix, dtype=complex)
        if self._const is not None and diag_fn is None and _is_diag(self._const):
            d = np.diag(self._const).copy()
            self._diag_fn = lambda B: d
        self.spectra = tuple(spectra) if spectra is not None else (None,) * num_params
        self.std = std
        self._inverse_fn = inverse_fn
        self._decomp_fn = decomp_fn
        self.self_inverse = self_inverse

    # -- identity ---------------------------------------------------------
    def __repr__(self) -> str:
        return f"QGate({self.name!r}, qubits={self.num_qubits}, params={self.num_params})"

    def __eq__(self, other) -> bool:
        return isinstance(other, QGate) and type(other) is type(self) and other.name == self.name

    def __hash__(self) -> int:
        return hash((type(self).__name__, self.name))

    @property
    def dim(self) -> int:
        return 2**self.num_qubits

    @property
    def is_parametric(self) -> bool:
        return self.num_params > 0

    @property
    def is_diagonal(self) -> bool:
        return self._diag_fn is not None

    # -- numerics ---------------------------------------------------------
    def _prep(self, params, backend):
        params = tuple(params)
        if len(params) != self.num_params:
            raise ValueError(f"gate {self.name} expects {self.num_params} params, got {len(params)}")
        B = backend if backend is not None else get_backend(*params)
        vals = []
        for p in params:
            if isinstance(p, ParamExpr):
                p = float(p)
            vals.append(B.asarray(p, real=True))
        return B, vals

    def matrix(self, params: Sequence[Any] = (), backend: Backend | None = None):
        """Matrix of shape ``(..., 2^k, 2^k)``; batch dims come from the params."""
        B, vals = self._prep(params, backend)
        if self._const is not None:
            return B.asarray(self._const, complex_=True)
        if self._matrix_fn is not None:
            return self._matrix_fn(B, *vals)
        if self._diag_fn is not None:
            d = self._diag_fn(B, *vals)
            return _diag_to_matrix(B, d)
        raise NotImplementedError(f"gate {self.name} has no matrix")

    def diagonal(self, params: Sequence[Any] = (), backend: Backend | None = None):
        if self._diag_fn is None:
            return None
        B, vals = self._prep(params, backend)
        return B.asarray(self._diag_fn(B, *vals), complex_=True)

    def shift_rule(self, k: int) -> ShiftRule | None:
        return _rule_from_spectrum(self.spectra[k])

    def matrix_derivative(self, params: Sequence[Any], k: int, backend: Backend | None = None):
        """Exact ``dU/dparams[k]`` (finite differences only as a last resort)."""
        params = list(params)
        w = _matrix_omega(self.spectra[k])
        B = backend if backend is not None else get_backend(*params)
        if w == 0.0:
            return B.zeros(tuple(self.matrix(params, B).shape))
        if w is None:
            h = 1e-6
            plus, minus = list(params), list(params)
            plus[k] = params[k] + h
            minus[k] = params[k] - h
            return (self.matrix(plus, B) - self.matrix(minus, B)) / (2 * h)
        s = PI / (2 * w)
        plus, minus = list(params), list(params)
        plus[k] = params[k] + s
        minus[k] = params[k] - s
        return (self.matrix(plus, B) - self.matrix(minus, B)) * (w / 2)

    # -- algebra ----------------------------------------------------------
    def inverse(self, params: Sequence[Any] = ()) -> tuple["QGate", tuple]:
        params = tuple(params)
        if self.self_inverse:
            return self, params
        if self._inverse_fn is not None:
            return self._inverse_fn(params)
        return InverseGate(self), params

    def control(self, num_ctrl: int = 1, ctrl_state: str | None = None) -> "ControlledGate":
        return ControlledGate(self, num_ctrl, ctrl_state)

    def power(self, exponent: float) -> "PowerGate":
        return PowerGate(self, exponent)

    def decompose(self, params: Sequence[Any] = ()) -> list[tuple["QGate", tuple[int, ...], tuple]] | None:
        """Exact decomposition as ``[(gate, local_qubits, params), ...]`` or None."""
        if self._decomp_fn is None:
            return None
        out = []
        for name_or_gate, qubits, ps in self._decomp_fn(tuple(params)):
            g = get_gate(name_or_gate) if isinstance(name_or_gate, str) else name_or_gate
            out.append((g, tuple(qubits), tuple(ps)))
        return out


def _is_diag(m: np.ndarray) -> bool:
    return np.allclose(m, np.diag(np.diag(m)))


def _diag_to_matrix(B: Backend, d):
    n = d.shape[-1]
    eye = B.asarray(np.eye(n), complex_=True)
    return d[..., :, None] * eye


# ---------------------------------------------------------------------------
# matrix builders
# ---------------------------------------------------------------------------
def _rx(B, t):
    c, s = B.cos(t / 2), B.sin(t / 2)
    return B.matrix([[c, -1j * s], [-1j * s, c]])


def _ry(B, t):
    c, s = B.cos(t / 2), B.sin(t / 2)
    return B.matrix([[c, -s], [s, c]])


def _rz_d(B, t):
    return B.diag([B.exp(-0.5j * t), B.exp(0.5j * t)])


def _p_d(B, t):
    return B.diag([B.ones(tuple(t.shape)), B.exp(1j * t)])


def _u3(B, t, p, lam):
    c, s = B.cos(t / 2), B.sin(t / 2)
    return B.matrix([[c, -B.exp(1j * lam) * s], [B.exp(1j * p) * s, B.exp(1j * (p + lam)) * c]])


def _u2(B, p, lam):
    return _u3(B, B.asarray(PI / 2, real=True), p, lam)


def _rxx(B, t):
    c, s = B.cos(t / 2), B.sin(t / 2)
    z = 0 * c
    m = -1j * s
    return B.matrix([[c, z, z, m], [z, c, m, z], [z, m, c, z], [m, z, z, c]])


def _ryy(B, t):
    c, s = B.cos(t / 2), B.sin(t / 2)
    z = 0 * c
    m, q = -1j * s, 1j * s
    return B.matrix([[c, z, z, q], [z, c, m, z], [z, m, c, z], [q, z, z, c]])


def _rzz_d(B, t):
    a, b = B.exp(-0.5j * t), B.exp(0.5j * t)
    return B.diag([a, b, b, a])


def _crz_d(B, t):
    one = B.ones(tuple(t.shape))
    return B.diag([one, one, B.exp(-0.5j * t), B.exp(0.5j * t)])


def _cp_d(B, t):
    one = B.ones(tuple(t.shape))
    return B.diag([one, one, one, B.exp(1j * t)])


def _gphase_d(B, t):
    return B.diag([B.exp(1j * t)])


def _block_controlled(B: Backend, base, num_ctrl: int, ctrl_state: str):
    """``I (+) U`` with the control pattern ``ctrl_state`` (string over controls)."""
    d = base.shape[-1]
    D = d * 2**num_ctrl
    batch = tuple(base.shape[:-2])
    M = B.zeros(batch + (D, D))
    idx = np.arange(D - d)
    if B.name == "torch":
        it = B.torch.as_tensor(idx, device=M.device)
        M[..., it, it] = 1.0
    else:
        M[..., idx, idx] = 1.0
    M[..., D - d :, D - d :] = base
    mask = 0
    for j, bit in enumerate(ctrl_state):
        if bit == "0":
            mask |= 1 << (num_ctrl - 1 - j)
    if mask:
        perm = np.arange(D) ^ (mask * d)
        M = B.index_select(B.index_select(M, perm, axis=-2), perm, axis=-1)
    return M


# ---------------------------------------------------------------------------
# constant matrices
# ---------------------------------------------------------------------------
_S2 = 1 / math.sqrt(2)
_I2 = np.eye(2)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.diag([1, -1]).astype(complex)
_H = np.array([[1, 1], [1, -1]], dtype=complex) * _S2
_SX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]])
_PAULI = {"I": _I2.astype(complex), "X": _X, "Y": _Y, "Z": _Z}


def _ctrl_np(u: np.ndarray, n: int = 1) -> np.ndarray:
    d = u.shape[0]
    m = np.eye(d * 2**n, dtype=complex)
    m[-d:, -d:] = u
    return m


_SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
_ISWAP = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=complex)


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------
GATES: dict[str, QGate] = {}

# names from the OpenQASM 3 standard library (stdgates.inc) plus builtins
STD_GATE_NAMES = frozenset(
    "p x y z h s sdg t tdg sx rx ry rz cx cy cz cp crx cry crz ch swap ccx cswap cu "
    "CX phase cphase id u1 u2 u3 U gphase".split()
)


def register_gate(gate: QGate, *aliases: str) -> QGate:
    GATES[gate.name] = gate
    for a in aliases:
        GATES[a] = gate
    return gate


def _inv(name: str, fn=None):
    """inverse spec: map to named gate with transformed params."""

    def f(params):
        g = GATES[name]
        return g, tuple(fn(params)) if fn else params

    return f


ROT = (-0.5, 0.5)
PHASE = (0.0, 1.0)
CROT = (-0.5, 0.0, 0.5)

_g = register_gate
_g(QGate("id", 1, const_matrix=_I2, std=True, self_inverse=True))
_g(QGate("x", 1, const_matrix=_X, std=True, self_inverse=True))
_g(QGate("y", 1, const_matrix=_Y, std=True, self_inverse=True))
_g(QGate("z", 1, const_matrix=_Z, std=True, self_inverse=True))
_g(QGate("h", 1, const_matrix=_H, std=True, self_inverse=True))
_g(QGate("s", 1, const_matrix=np.diag([1, 1j]), std=True, inverse_fn=_inv("sdg")))
_g(QGate("sdg", 1, const_matrix=np.diag([1, -1j]), std=True, inverse_fn=_inv("s")))
_g(QGate("t", 1, const_matrix=np.diag([1, np.exp(1j * PI / 4)]), std=True, inverse_fn=_inv("tdg")))
_g(QGate("tdg", 1, const_matrix=np.diag([1, np.exp(-1j * PI / 4)]), std=True, inverse_fn=_inv("t")))
_g(QGate("sx", 1, const_matrix=_SX, std=True, inverse_fn=_inv("sxdg")))
_g(QGate("sxdg", 1, const_matrix=_SX.conj().T, inverse_fn=_inv("sx"),
         decomp_fn=lambda p: [("s", (0,), ()), ("h", (0,), ()), ("s", (0,), ())]))
_neg = lambda ps: tuple(-as_expr(v) if isinstance(v, ParamExpr) else -v for v in ps)  # noqa: E731
_g(QGate("rx", 1, 1, param_names=("theta",), matrix_fn=_rx, spectra=[ROT], std=True,
         inverse_fn=_inv("rx", _neg)))
_g(QGate("ry", 1, 1, param_names=("theta",), matrix_fn=_ry, spectra=[ROT], std=True,
         inverse_fn=_inv("ry", _neg)))
_g(QGate("rz", 1, 1, param_names=("theta",), diag_fn=_rz_d, spectra=[ROT], std=True,
         inverse_fn=_inv("rz", _neg)))
_g(QGate("p", 1, 1, param_names=("lambda",), diag_fn=_p_d, spectra=[PHASE], std=True,
         inverse_fn=_inv("p", _neg)))
_g(QGate("phase", 1, 1, param_names=("lambda",), diag_fn=_p_d, spectra=[PHASE], std=True,
         inverse_fn=_inv("phase", _neg)))
_g(QGate("u1", 1, 1, param_names=("lambda",), diag_fn=_p_d, spectra=[PHASE], std=True,
         inverse_fn=_inv("u1", _neg)))
_g(QGate("u2", 1, 2, param_names=("phi", "lambda"), matrix_fn=_u2, spectra=[PHASE, PHASE], std=True,
         inverse_fn=lambda ps: (GATES["u3"], (-PI / 2, -as_expr(ps[1]) if isinstance(ps[1], ParamExpr) else -ps[1],
                                              -as_expr(ps[0]) if isinstance(ps[0], ParamExpr) else -ps[0]))))
_g(QGate("u3", 1, 3, param_names=("theta", "phi", "lambda"), matrix_fn=_u3,
         spectra=[ROT, PHASE, PHASE], std=True,
         inverse_fn=lambda ps: (GATES["u3"], _neg((ps[0], ps[2], ps[1])))), "u", "U")
_g(QGate("gphase", 0, 1, param_names=("gamma",), diag_fn=_gphase_d, spectra=[(-1.0,)], std=True,
         inverse_fn=_inv("gphase", _neg)))

# -- two-qubit --------------------------------------------------------------
_g(QGate("cx", 2, const_matrix=_ctrl_np(_X), std=True, self_inverse=True), "CX", "cnot")
_g(QGate("cy", 2, const_matrix=_ctrl_np(_Y), std=True, self_inverse=True,
         decomp_fn=lambda p: [("sdg", (1,), ()), ("cx", (0, 1), ()), ("s", (1,), ())]))
_g(QGate("cz", 2, const_matrix=_ctrl_np(_Z), std=True, self_inverse=True,
         decomp_fn=lambda p: [("h", (1,), ()), ("cx", (0, 1), ()), ("h", (1,), ())]))
_g(QGate("ch", 2, const_matrix=_ctrl_np(_H), std=True, self_inverse=True,
         decomp_fn=lambda p: [("s", (1,), ()), ("h", (1,), ()), ("t", (1,), ()), ("cx", (0, 1), ()),
                              ("tdg", (1,), ()), ("h", (1,), ()), ("sdg", (1,), ())]))
_g(QGate("swap", 2, const_matrix=_SWAP, std=True, self_inverse=True,
         decomp_fn=lambda p: [("cx", (0, 1), ()), ("cx", (1, 0), ()), ("cx", (0, 1), ())]))
_g(QGate("iswap", 2, const_matrix=_ISWAP,
         decomp_fn=lambda p: [("s", (0,), ()), ("s", (1,), ()), ("h", (0,), ()), ("cx", (0, 1), ()),
                              ("cx", (1, 0), ()), ("h", (1,), ())]))


def _half(v):
    return v / 2


def _cp_dec(ps):
    lam = ps[0]
    return [("p", (0,), (_half(lam),)), ("cx", (0, 1), ()), ("p", (1,), (-_half(lam),)),
            ("cx", (0, 1), ()), ("p", (1,), (_half(lam),))]


def _crz_dec(ps):
    t = ps[0]
    return [("rz", (1,), (_half(t),)), ("cx", (0, 1), ()), ("rz", (1,), (-_half(t),)), ("cx", (0, 1), ())]


def _cry_dec(ps):
    t = ps[0]
    return [("ry", (1,), (_half(t),)), ("cx", (0, 1), ()), ("ry", (1,), (-_half(t),)), ("cx", (0, 1), ())]


def _crx_dec(ps):
    return [("h", (1,), ())] + _crz_dec(ps) + [("h", (1,), ())]


_g(QGate("cp", 2, 1, param_names=("lambda",), diag_fn=_cp_d, spectra=[PHASE], std=True,
         inverse_fn=_inv("cp", _neg), decomp_fn=_cp_dec), "cphase", "cu1")
_g(QGate("crz", 2, 1, param_names=("theta",), diag_fn=_crz_d, spectra=[CROT], std=True,
         inverse_fn=_inv("crz", _neg), decomp_fn=_crz_dec))
_g(QGate("cry", 2, 1, param_names=("theta",),
         matrix_fn=lambda B, t: _block_controlled(B, _ry(B, t), 1, "1"), spectra=[CROT], std=True,
         inverse_fn=_inv("cry", _neg), decomp_fn=_cry_dec))
_g(QGate("crx", 2, 1, param_names=("theta",),
         matrix_fn=lambda B, t: _block_controlled(B, _rx(B, t), 1, "1"), spectra=[CROT], std=True,
         inverse_fn=_inv("crx", _neg), decomp_fn=_crx_dec))


def _cu_mat(B, t, p, lam, g):
    ph = B.asarray(B.exp(1j * g), complex_=True)
    return _block_controlled(B, ph[..., None, None] * _u3(B, t, p, lam), 1, "1")


def _cu_dec(ps):
    t, p, lam, g = ps
    return [("p", (0,), (g,)), ("p", (0,), ((lam + p) / 2,)), ("p", (1,), ((lam - p) / 2,)),
            ("cx", (0, 1), ()), ("u3", (1,), (-t / 2, 0.0, -(p + lam) / 2)), ("cx", (0, 1), ()),
            ("u3", (1,), (t / 2, p, 0.0))]


_g(QGate("cu", 2, 4, param_names=("theta", "phi", "lambda", "gamma"), matrix_fn=_cu_mat,
         spectra=[CROT, PHASE, PHASE, PHASE], std=True, decomp_fn=_cu_dec,
         inverse_fn=lambda ps: (GATES["cu"], _neg((ps[0], ps[2], ps[1], ps[3])))))


def _rzz_dec(ps):
    return [("cx", (0, 1), ()), ("rz", (1,), (ps[0],)), ("cx", (0, 1), ())]


def _rxx_dec(ps):
    return ([("h", (0,), ()), ("h", (1,), ())] + _rzz_dec(ps) + [("h", (0,), ()), ("h", (1,), ())])


def _ryy_dec(ps):
    return ([("rx", (0,), (PI / 2,)), ("rx", (1,), (PI / 2,))] + _rzz_dec(ps)
            + [("rx", (0,), (-PI / 2,)), ("rx", (1,), (-PI / 2,))])


_g(QGate("rzz", 2, 1, param_names=("theta",), diag_fn=_rzz_d, spectra=[ROT],
         inverse_fn=_inv("rzz", _neg), decomp_fn=_rzz_dec))
_g(QGate("rxx", 2, 1, param_names=("theta",), matrix_fn=_rxx, spectra=[ROT],
         inverse_fn=_inv("rxx", _neg), decomp_fn=_rxx_dec))
_g(QGate("ryy", 2, 1, param_names=("theta",), matrix_fn=_ryy, spectra=[ROT],
         inverse_fn=_inv("ryy", _neg), decomp_fn=_ryy_dec))

# -- three-qubit ------------------------------------------------------------
_CCX_DEC = [("h", (2,), ()), ("cx", (1, 2), ()), ("tdg", (2,), ()), ("cx", (0, 2), ()), ("t", (2,), ()),
            ("cx", (1, 2), ()), ("tdg", (2,), ()), ("cx", (0, 2), ()), ("t", (1,), ()), ("t", (2,), ()),
            ("h", (2,), ()), ("cx", (0, 1), ()), ("t", (0,), ()), ("tdg", (1,), ()), ("cx", (0, 1), ())]
_g(QGate("ccx", 3, const_matrix=_ctrl_np(_X, 2), std=True, self_inverse=True,
         decomp_fn=lambda p: list(_CCX_DEC)), "toffoli")
_g(QGate("cswap", 3, const_matrix=_ctrl_np(_SWAP, 1), std=True, self_inverse=True,
         decomp_fn=lambda p: [("cx", (2, 1), ()), ("ccx", (0, 1, 2), ()), ("cx", (2, 1), ())]),
   "fredkin")


# ---------------------------------------------------------------------------
# derived gates
# ---------------------------------------------------------------------------
class ControlledGate(QGate):
    """``ctrl @ base`` (``negctrl`` patterns through ``ctrl_state``)."""

    def __init__(self, base: QGate, num_ctrl: int = 1, ctrl_state: str | None = None):
        ctrl_state = ctrl_state or "1" * num_ctrl
        if len(ctrl_state) != num_ctrl or set(ctrl_state) - {"0", "1"}:
            raise ValueError("ctrl_state must be a 0/1 string with one char per control")
        self.base = base
        self.num_ctrl = num_ctrl
        self.ctrl_state = ctrl_state
        spectra = tuple(None if s is None else tuple(s) + (0.0,) for s in base.spectra)
        super().__init__(
            _ctrl_name(base.name, num_ctrl, ctrl_state),
            base.num_qubits + num_ctrl,
            base.num_params,
            param_names=base.param_names,
            spectra=spectra,
        )

    def __eq__(self, other):
        return (isinstance(other, ControlledGate) and other.base == self.base
                and other.num_ctrl == self.num_ctrl and other.ctrl_state == self.ctrl_state)

    def __hash__(self):
        return hash(("ctrl", self.base, self.num_ctrl, self.ctrl_state))

    def matrix(self, params=(), backend=None):
        B, _ = self._prep(params, backend)
        base = self.base.matrix(params, B)
        return _block_controlled(B, base, self.num_ctrl, self.ctrl_state)

    def diagonal(self, params=(), backend=None):
        return None

    def inverse(self, params=()):
        g, ps = self.base.inverse(params)
        return ControlledGate(g, self.num_ctrl, self.ctrl_state), ps

    def decompose(self, params=()):
        return None  # synthesized by the transpiler


def _ctrl_name(base: str, n: int, state: str) -> str:
    parts = []
    run_bit, run_len = state[0], 0
    for b in state:
        if b == run_bit:
            run_len += 1
        else:
            parts.append((run_bit, run_len))
            run_bit, run_len = b, 1
    parts.append((run_bit, run_len))
    mods = []
    for bit, ln in parts:
        kw = "ctrl" if bit == "1" else "negctrl"
        mods.append(kw if ln == 1 else f"{kw}({ln})")
    return " @ ".join(mods) + f" @ {base}"


class InverseGate(QGate):
    def __init__(self, base: QGate):
        self.base = base
        spectra = tuple(None if s is None else tuple(-v for v in s) for s in base.spectra)
        super().__init__(f"inv @ {base.name}", base.num_qubits, base.num_params,
                         param_names=base.param_names, spectra=spectra)

    def __eq__(self, other):
        return isinstance(other, InverseGate) and other.base == self.base

    def __hash__(self):
        return hash(("inv", self.base))

    def matrix(self, params=(), backend=None):
        B, _ = self._prep(params, backend)
        m = self.base.matrix(params, B)
        return B.conj(m.swapaxes(-1, -2)) if B.name == "torch" else np.conj(m.swapaxes(-1, -2))

    def diagonal(self, params=(), backend=None):
        d = self.base.diagonal(params, backend)
        if d is None:
            return None
        return d.conj() if not is_torch(d) else d.conj().resolve_conj()

    def inverse(self, params=()):
        return self.base, tuple(params)

    def decompose(self, params=()):
        dec = self.base.decompose(params)
        if dec is None:
            return None
        out = []
        for g, q, ps in reversed(dec):
            gi, pi = g.inverse(ps)
            out.append((gi, q, pi))
        return out


class PowerGate(QGate):
    """``pow(k) @ base`` computed through the eigen-decomposition of the base."""

    def __init__(self, base: QGate, exponent: float):
        self.base = base
        self.exponent = float(exponent)
        spectra = tuple(None if s is None else tuple(self.exponent * v for v in s) for s in base.spectra)
        super().__init__(f"pow({_fmt(self.exponent)}) @ {base.name}", base.num_qubits, base.num_params,
                         param_names=base.param_names, spectra=spectra)

    def __eq__(self, other):
        return isinstance(other, PowerGate) and other.base == self.base and other.exponent == self.exponent

    def __hash__(self):
        return hash(("pow", self.base, self.exponent))

    def matrix(self, params=(), backend=None):
        B, _ = self._prep(params, backend)
        k = self.exponent
        if float(k).is_integer() and k >= 0:
            m = self.base.matrix(params, B)
            out = B.asarray(np.eye(self.dim), complex_=True)
            for _ in range(int(k)):
                out = out @ m
            return out
        m = self.base.matrix(params, _NP) if B.name == "numpy" else None
        if m is None:
            mt = self.base.matrix(params, B)
            evals, evecs = B.torch.linalg.eig(mt)
            return evecs @ B.torch.diag_embed(evals**k) @ B.torch.linalg.inv(evecs)
        out = _fractional_power(np.asarray(m), k)
        return B.asarray(out, complex_=True)

    def inverse(self, params=()):
        return PowerGate(self.base, -self.exponent), tuple(params)


def _fractional_power(m: np.ndarray, k: float) -> np.ndarray:
    # unitary matrices are normal: Schur form is diagonal
    from scipy.linalg import schur

    if m.ndim == 2:
        T, Z = schur(m, output="complex")
        d = np.diag(T) ** k
        return (Z * d) @ Z.conj().T
    return np.stack([_fractional_power(x, k) for x in m])


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else repr(v)


class UnitaryGate(QGate):
    """An arbitrary constant unitary on ``k`` qubits."""

    _counter = 0

    def __init__(self, matrix: np.ndarray, label: str | None = None, check: bool = True):
        m = np.asarray(matrix, dtype=complex)
        if m.ndim != 2 or m.shape[0] != m.shape[1] or m.shape[0] & (m.shape[0] - 1):
            raise ValueError("unitary matrix must be square with power-of-two dimension")
        if check and not np.allclose(m @ m.conj().T, np.eye(m.shape[0]), atol=1e-8):
            raise ValueError("matrix is not unitary")
        k = int(round(math.log2(m.shape[0])))
        UnitaryGate._counter += 1
        super().__init__(label or "unitary", k, const_matrix=m)
        self.label = label

    def __eq__(self, other):
        return (isinstance(other, UnitaryGate) and other.num_qubits == self.num_qubits
                and np.allclose(other._const, self._const, atol=1e-12))

    def __hash__(self):
        return hash(("unitary", self.num_qubits, np.round(self._const, 10).tobytes()))

    def inverse(self, params=()):
        return UnitaryGate(self._const.conj().T, label=self.label, check=False), ()


@functools.lru_cache(maxsize=None)
def _pauli_np(pauli: str) -> np.ndarray:
    m = np.array([[1.0 + 0j]])
    for ch in pauli:
        m = np.kron(m, _PAULI[ch])
    return m


class PauliExpGate(QGate):
    """``exp(-i theta/2 P)`` for a Pauli word ``P`` such as ``"XZY"``."""

    def __init__(self, pauli: str):
        pauli = pauli.upper()
        if not pauli or set(pauli) - set("IXYZ"):
            raise ValueError(f"invalid Pauli word {pauli!r}")
        self.pauli = pauli
        diag = None
        if set(pauli) <= set("IZ"):
            signs = np.real(np.diag(_pauli_np(pauli)))

            def diag(B, t, _s=signs):  # noqa: E306
                t = B.asarray(t, real=True)
                sg = B.asarray(_s, real=True)
                return B.exp(-0.5j * t[..., None] * sg)

        super().__init__(f"pauliexp_{pauli}", len(pauli), 1, param_names=("theta",), spectra=[ROT],
                         diag_fn=diag, decomp_fn=self._decomp,
                         inverse_fn=lambda ps: (self, _neg(ps)))
        if diag is None:
            self._matrix_fn = self._mat

    def _mat(self, B, t):
        P = B.asarray(_pauli_np(self.pauli), complex_=True)
        eye = B.asarray(np.eye(self.dim), complex_=True)
        c = B.asarray(B.cos(t / 2), complex_=True)
        s = B.asarray(B.sin(t / 2), complex_=True)
        return c[..., None, None] * eye + (-1j * s)[..., None, None] * P

    def _decomp(self, ps):
        theta = ps[0]
        act = [i for i, c in enumerate(self.pauli) if c != "I"]
        if not act:
            return [("gphase", (), (-theta / 2,))]
        pre, post = [], []
        for i in act:
            c = self.pauli[i]
            if c == "X":
                pre.append(("h", (i,), ()))
                post.append(("h", (i,), ()))
            elif c == "Y":
                pre.append(("rx", (i,), (PI / 2,)))
                post.append(("rx", (i,), (-PI / 2,)))
        ladder = [("cx", (act[j], act[j + 1]), ()) for j in range(len(act) - 1)]
        return pre + ladder + [("rz", (act[-1],), (theta,))] + list(reversed(ladder)) + post


class CompositeGate(QGate):
    """A user-defined gate given by a body of sub-gates (OpenQASM ``gate``)."""

    def __init__(self, name: str, num_qubits: int, formals: Sequence[Any], body: list):
        from .params import Param

        self.formals = tuple(formals)  # Param objects
        self.body = list(body)  # [(QGate, local qubits, params-exprs over formals)]
        if not all(isinstance(f, Param) for f in self.formals):
            raise TypeError("formals must be Param objects")
        super().__init__(name, num_qubits, len(self.formals),
                         param_names=tuple(f.name for f in self.formals), spectra=None)

    def __eq__(self, other):
        return isinstance(other, CompositeGate) and other.name == self.name and len(other.body) == len(self.body)

    def __hash__(self):
        return hash(("composite", self.name, self.num_qubits))

    def _bind(self, params):
        mapping = dict(zip(self.formals, params))
        out = []
        for g, q, ps in self.body:
            vals = tuple(p.substitute(mapping) if isinstance(p, ParamExpr) else p for p in ps)
            vals = tuple(float(v) if isinstance(v, ParamExpr) and v.is_constant else v for v in vals)
            out.append((g, q, vals))
        return out

    def decompose(self, params=()):
        return self._bind(tuple(params))

    def matrix(self, params=(), backend=None):
        from .._kernels import apply_matrix

        params = tuple(params)
        B = backend if backend is not None else get_backend(*params)
        vals = [B.to_numpy(B.asarray(p, real=True)) if not isinstance(p, ParamExpr) else np.asarray(float(p))
                for p in params]
        shape = np.broadcast_shapes(*[np.shape(v) for v in vals]) if vals else ()
        if shape:
            mats = [self.matrix(tuple(np.broadcast_to(v, shape)[i] for v in vals), _NP) for i in range(shape[0])]
            return B.asarray(np.stack(mats), complex_=True)
        k, d = self.num_qubits, self.dim
        state = np.eye(d, dtype=complex).reshape((d,) + (2,) * k)
        for g, q, ps in self._bind(tuple(float(v) for v in vals)):
            m = g.matrix(ps, _NP)
            state = apply_matrix(_NP, state, m, q, k)
        return B.asarray(state.reshape(d, d).T, complex_=True)


# ---------------------------------------------------------------------------
# lookup
# ---------------------------------------------------------------------------
def get_gate(name: str) -> QGate:
    """Return a registered gate (also resolves ``pauliexp_<WORD>`` names)."""
    g = GATES.get(name)
    if g is not None:
        return g
    if name.startswith("pauliexp_"):
        return _pauliexp(name[len("pauliexp_") :])
    raise KeyError(f"unknown gate '{name}'")


@functools.lru_cache(maxsize=None)
def _pauliexp(word: str) -> PauliExpGate:
    return PauliExpGate(word)
