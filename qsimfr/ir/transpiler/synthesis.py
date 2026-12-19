"""Unitary synthesis: Euler angles, KAK (Cartan) two-qubit decomposition,
uniformly-controlled rotations and the quantum Shannon decomposition.

All routines return gate lists ``[(gate_name, local_qubits, params), ...]``
in time order; global phase is returned (or emitted as ``gphase``) so that the
result is exact, not merely equal up to phase.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from ..gates import get_gate

__all__ = [
    "u3_angles",
    "one_qubit_ops",
    "KAKDecomposition",
    "kak_decompose",
    "two_qubit_ops",
    "num_cx_required",
    "uc_rotation_ops",
    "synthesize_unitary",
    "ops_unitary",
]

PI = math.pi
_ATOL = 1e-9

_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.diag([1.0 + 0j, -1.0])
_XX, _YY, _ZZ = np.kron(_X, _X), np.kron(_Y, _Y), np.kron(_Z, _Z)
_MAGIC = np.array([[1, 0, 0, 1j], [0, 1j, 1, 0], [0, 1j, -1, 0], [1, 0, 0, -1j]], dtype=complex) / math.sqrt(2)
_MAGIC_DG = _MAGIC.conj().T
# eigenvalues of XX, YY, ZZ in the magic basis (diagonal there)
_LAMBDA = np.array([np.real(np.diag(_MAGIC_DG @ P @ _MAGIC)) for P in (_XX, _YY, _ZZ)])
_SOLVE = np.linalg.inv(np.vstack([np.ones(4), _LAMBDA]).T)  # theta_k = phi + a*lxx + b*lyy + c*lzz


def _wrap(a: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    a = math.fmod(a + PI, 2 * PI)
    if a <= 0:
        a += 2 * PI
    return a - PI


def _mat(name: str, *ps) -> np.ndarray:
    return get_gate(name).matrix(list(ps))


def ops_unitary(ops, num_qubits: int, phase: float = 0.0) -> np.ndarray:
    """Dense unitary of a gate list (for verification)."""
    from ..._backend import NumpyBackend
    from ..._kernels import apply_matrix

    B = NumpyBackend()
    d = 2**num_qubits
    st = np.eye(d, dtype=complex).reshape((d,) + (2,) * num_qubits)
    for name, qs, ps in ops:
        g = get_gate(name) if isinstance(name, str) else name
        st = apply_matrix(B, st, g.matrix([float(p) for p in ps], B), qs, num_qubits)
    return st.reshape(d, d).T * np.exp(1j * phase)


# ---------------------------------------------------------------------------
# one qubit
# ---------------------------------------------------------------------------
def u3_angles(U: np.ndarray) -> tuple[float, float, float, float]:
    """``U = exp(i*phase) * u3(theta, phi, lam)``; returns ``(theta, phi, lam, phase)``."""
    U = np.asarray(U, dtype=complex)
    det = np.linalg.det(U)
    V = U / np.sqrt(det)
    theta = 2 * math.atan2(abs(V[1, 0]), abs(V[0, 0]))
    if abs(V[0, 0]) < 1e-12:
        s, d = 0.0, 2 * np.angle(V[1, 0])
    elif abs(V[1, 0]) < 1e-12:
        s, d = 2 * np.angle(V[1, 1]), 0.0
    else:
        s, d = 2 * np.angle(V[1, 1]), 2 * np.angle(V[1, 0])
    phi, lam = (s + d) / 2, (s - d) / 2
    ref = _mat("u3", theta, phi, lam)
    i, j = np.unravel_index(np.argmax(np.abs(ref)), ref.shape)
    phase = float(np.angle(U[i, j] / ref[i, j]))
    return float(theta), float(_wrap(phi)), float(_wrap(lam)), phase


def one_qubit_ops(U: np.ndarray, basis: str = "zsx", qubit: int = 0, atol: float = 1e-10):
    """Decompose a 1-qubit unitary.

    ``basis`` is ``"u3"`` (one gate), ``"zsx"`` (rz/sx/x), ``"zyz"`` (rz/ry) or
    ``"zxz"`` (rz/rx).  Returns ``(ops, phase)`` with
    ``U = exp(i phase) * prod(ops)`` exactly.
    """
    theta, phi, lam, _ = u3_angles(U)
    q = (qubit,)
    ops: list = []

    def rz(a):
        a = _wrap(a)
        if abs(a) > atol:
            ops.append(("rz", q, (a,)))

    t = _wrap(theta)
    if basis == "u3":
        ops = [("u3", q, (theta, phi, lam))]
    elif basis == "zyz":  # u3 ~ rz(phi) ry(theta) rz(lam)
        rz(lam)
        if abs(t) > atol:
            ops.append(("ry", q, (theta,)))
        rz(phi)
    elif basis == "zxz":  # ry(t) = rz(pi/2) rx(t) rz(-pi/2)
        rz(lam - PI / 2)
        if abs(t) > atol:
            ops.append(("rx", q, (theta,)))
        rz(phi + PI / 2)
    elif basis == "zsx":
        if abs(t) < atol:
            rz(phi + lam)
        elif abs(t - PI / 2) < atol:  # u3(pi/2, phi, lam) ~ rz(phi+pi/2) sx rz(lam-pi/2)
            rz(lam - PI / 2)
            ops.append(("sx", q, ()))
            rz(phi + PI / 2)
        elif abs(abs(t) - PI) < atol:  # u3(pi, phi, lam) ~ rz(phi-pi/2) x rz(lam+pi/2)
            rz(lam + PI / 2)
            ops.append(("x", q, ()))
            rz(phi - PI / 2)
        else:  # u3 ~ rz(phi+pi) sx rz(theta+pi) sx rz(lam)
            rz(lam)
            ops.append(("sx", q, ()))
            rz(theta + PI)
            ops.append(("sx", q, ()))
            rz(phi + PI)
    else:
        raise ValueError(f"unknown 1q basis {basis}")
    V = ops_unitary([(g, (0,), ps) for g, _, ps in ops], 1) if ops else np.eye(2, dtype=complex)
    i, j = np.unravel_index(np.argmax(np.abs(V)), V.shape)
    phase = float(np.angle(U[i, j] / V[i, j]))
    if not np.allclose(U, np.exp(1j * phase) * V, atol=1e-8):
        raise ArithmeticError(f"one-qubit synthesis ({basis}) failed verification")
    return ops, phase


# ---------------------------------------------------------------------------
# two qubits: KAK
# ---------------------------------------------------------------------------
@dataclass
class KAKDecomposition:
    """``U = e^{i phase} (A0 (x) A1) exp(i(a XX + b YY + c ZZ)) (B0 (x) B1)``."""

    phase: float
    a: float
    b: float
    c: float
    A0: np.ndarray
    A1: np.ndarray
    B0: np.ndarray
    B1: np.ndarray

    def canonical(self) -> np.ndarray:
        from scipy.linalg import expm

        return expm(1j * (self.a * _XX + self.b * _YY + self.c * _ZZ))

    def unitary(self) -> np.ndarray:
        return (np.exp(1j * self.phase) * np.kron(self.A0, self.A1) @ self.canonical()
                @ np.kron(self.B0, self.B1))


def _kron_factor(M: np.ndarray) -> tuple[np.ndarray, np.ndarray, complex]:
    """Factor ``M = g * kron(A, B)`` with ``A, B`` in SU(2)."""
    R = M.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
    u, s, vh = np.linalg.svd(R)
    A = (u[:, 0] * math.sqrt(s[0])).reshape(2, 2)
    B = (vh[0, :] * math.sqrt(s[0])).reshape(2, 2)
    da, db = np.linalg.det(A), np.linalg.det(B)
    A = A / np.sqrt(da)
    B = B / np.sqrt(db)
    K = np.kron(A, B)
    i, j = np.unravel_index(np.argmax(np.abs(K)), K.shape)
    g = M[i, j] / K[i, j]
    return A, B, g


def _real_orthogonal_diagonalizer(M: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Real orthogonal ``P`` (det +1) with ``P.T @ M @ P`` diagonal, for complex symmetric unitary M."""
    Re, Im = M.real, M.imag
    for _ in range(100):
        w = rng.normal(size=2)
        _, P = np.linalg.eigh(w[0] * Re + w[1] * Im)
        D = P.T @ M @ P
        if np.allclose(D, np.diag(np.diag(D)), atol=1e-10):
            if np.linalg.det(P) < 0:
                P[:, 0] = -P[:, 0]
            return P
    raise np.linalg.LinAlgError("simultaneous diagonalisation failed")


def kak_decompose(U: np.ndarray, seed: int = 1234) -> KAKDecomposition:
    U = np.asarray(U, dtype=complex)
    if U.shape != (4, 4):
        raise ValueError("kak_decompose expects a 4x4 unitary")
    rng = np.random.default_rng(seed)
    det = np.linalg.det(U)
    g0 = det ** 0.25
    Usu = U / g0
    Up = _MAGIC_DG @ Usu @ _MAGIC
    M = Up.T @ Up
    P = _real_orthogonal_diagonalizer(M, rng)
    D = np.diag(P.T @ M @ P)
    theta = np.angle(D) / 2
    d = np.exp(1j * theta)
    K1 = Up @ P @ np.diag(1 / d)
    if np.linalg.det(K1).real < 0:
        theta[0] += PI
        d[0] = -d[0]
        K1 = Up @ P @ np.diag(1 / d)
    K1 = K1.real
    K2 = P.T
    sol = _SOLVE @ theta  # [phi, a, b, c]
    phi, a, b, c = (float(v) for v in sol)
    L = _MAGIC @ K1 @ _MAGIC_DG
    R = _MAGIC @ K2 @ _MAGIC_DG
    A0, A1, ga = _kron_factor(L)
    B0, B1, gb = _kron_factor(R)
    phase = float(np.angle(g0 * ga * gb * np.exp(1j * phi)))
    kak = KAKDecomposition(phase, a, b, c, A0, A1, B0, B1)
    return _normalize_kak(kak)


def _normalize_kak(k: KAKDecomposition) -> KAKDecomposition:
    """Shift each coefficient into (-pi/4, pi/4] absorbing ``exp(i pi/2 PP) = i PP`` locally."""
    a, b, c = k.a, k.b, k.c
    A0, A1, phase = k.A0.copy(), k.A1.copy(), k.phase
    paulis = (_X, _Y, _Z)
    coeffs = [a, b, c]
    for idx in range(3):
        v = coeffs[idx]
        n = round(v / (PI / 2))
        if n:
            coeffs[idx] = v - n * PI / 2
            # exp(i n pi/2 PP) = (i PP)^n
            P = paulis[idx]
            for _ in range(abs(n) % 4):
                sgn = 1 if n > 0 else -1
                A0 = A0 @ P
                A1 = A1 @ P
                phase += sgn * PI / 2
    return KAKDecomposition(float(_wrap(phase)), *coeffs, A0, A1, k.B0, k.B1)


def num_cx_required(U: np.ndarray, atol: float = 1e-8) -> int:
    k = kak_decompose(U)
    return _cx_count(k, atol)


def _cx_count(k: KAKDecomposition, atol: float) -> int:
    vals = sorted(abs(v) for v in (k.a, k.b, k.c))
    if vals[2] < atol:
        return 0
    if vals[1] < atol and abs(vals[2] - PI / 4) < atol:
        return 1
    if vals[0] < atol:
        return 2
    return 3


_PERMS = list(itertools.permutations(range(4)))
_SIGNS = [np.diag(s) for s in itertools.product([1, -1], repeat=4) if np.prod(s) > 0]


def _match(DU: np.ndarray, DT: np.ndarray):
    """Find (P, S, phase) with DU = e^{i phase} S P^T DT P (P permutation, S even sign)."""
    for perm in _PERMS:
        Pm = np.eye(4)[:, list(perm)]
        T = np.diag(Pm.T @ np.diag(DT) @ Pm)
        for S in _SIGNS:
            cand = np.diag(S) * T
            ph = DU[0] / cand[0]
            if np.allclose(DU, ph * cand, atol=1e-8):
                if np.linalg.det(Pm) < 0:
                    Pm = Pm.copy()
                    Pm[:, 0] = -Pm[:, 0]
                return Pm, S, float(np.angle(ph))
    return None


def _template_ops(n_cx: int, k: KAKDecomposition):
    """Gate list realizing exp(i(aXX+bYY+cZZ)) up to locals; returns (ops, exact_flag)."""
    a, b, c = k.a, k.b, k.c
    if n_cx == 3:
        ops = [("rz", (1,), (-PI / 2,)), ("cx", (1, 0), ()),
               ("rz", (0,), (PI / 2 - 2 * c,)), ("ry", (1,), (2 * a - PI / 2,)),
               ("cx", (0, 1), ()), ("ry", (1,), (PI / 2 - 2 * b,)), ("cx", (1, 0), ()),
               ("rz", (0,), (PI / 2,))]
        return ops
    if n_cx == 2:
        # CX (e^{i a' X} (x) e^{i c' Z}) CX = exp(i(a' XX + c' ZZ)); a', c' = two nonzero coeffs
        nz = sorted([a, b, c], key=abs, reverse=True)[:2]
        return [("cx", (0, 1), ()), ("rx", (0,), (-2 * nz[0],)), ("rz", (1,), (-2 * nz[1],)), ("cx", (0, 1), ())]
    if n_cx == 1:
        return [("cx", (0, 1), ())]
    return []


def two_qubit_ops(U: np.ndarray, basis_1q: str = "u3", atol: float = 1e-8):
    """Minimal-CX exact synthesis of a 4x4 unitary.

    Returns ``(ops, phase)`` with ``U = exp(i phase) * unitary(ops)``.
    """
    U = np.asarray(U, dtype=complex)
    k = kak_decompose(U)
    n_cx = _cx_count(k, atol)
    if n_cx == 0:
        A = k.A0 @ k.B0
        Bm = k.A1 @ k.B1
        ops0, p0 = one_qubit_ops(A, basis_1q, 0)
        ops1, p1 = one_qubit_ops(Bm, basis_1q, 1)
        phase = k.phase + p0 + p1
        total = ops0 + ops1
        # include the canonical part (identity up to tolerance) exactly via a final correction
        return _finish(U, total, phase, basis_1q)
    core = _template_ops(n_cx, k)
    T = ops_unitary(core, 2)
    if n_cx == 3:
        # T = e^{i g} N(a,b,c) exactly
        TL, TR = np.eye(4), np.eye(4)
        L = np.kron(k.A0, k.A1)
        R = np.kron(k.B0, k.B1)
    else:
        kt = kak_decompose(T)
        DU = np.exp(1j * (np.array([0.0, k.a, k.b, k.c]) @ np.vstack([np.ones(4), _LAMBDA])))
        DT = np.exp(1j * (np.array([0.0, kt.a, kt.b, kt.c]) @ np.vstack([np.ones(4), _LAMBDA])))
        m = _match(DU, DT)
        if m is None:  # fall back to the generic 3-CX circuit
            return two_qubit_ops_forced3(U, basis_1q)
        Pm, S, _ = m
        # N_U = e^{i ph} M (S P^T) N_T (P) M^dag ; N_T = (At)^dag T (Bt)^dag e^{-i phase_t}
        SPt = _MAGIC @ (np.diag(np.diag(S)) @ Pm.T) @ _MAGIC_DG
        Pp = _MAGIC @ Pm @ _MAGIC_DG
        L = np.kron(k.A0, k.A1) @ SPt @ np.kron(kt.A0, kt.A1).conj().T
        R = np.kron(kt.B0, kt.B1).conj().T @ Pp @ np.kron(k.B0, k.B1)
        TL, TR = np.eye(4), np.eye(4)
    A0, A1, _ = _kron_factor(L @ TL)
    B0, B1, _ = _kron_factor(TR @ R)
    pre0, _ = one_qubit_ops(B0, basis_1q, 0)
    pre1, _ = one_qubit_ops(B1, basis_1q, 1)
    post0, _ = one_qubit_ops(A0, basis_1q, 0)
    post1, _ = one_qubit_ops(A1, basis_1q, 1)
    ops = pre0 + pre1 + core + post0 + post1
    return _finish(U, ops, 0.0, basis_1q)


def two_qubit_ops_forced3(U: np.ndarray, basis_1q: str = "u3"):
    k = kak_decompose(U)
    core = _template_ops(3, k)
    pre0, _ = one_qubit_ops(k.B0, basis_1q, 0)
    pre1, _ = one_qubit_ops(k.B1, basis_1q, 1)
    post0, _ = one_qubit_ops(k.A0, basis_1q, 0)
    post1, _ = one_qubit_ops(k.A1, basis_1q, 1)
    return _finish(U, pre0 + pre1 + core + post0 + post1, 0.0, basis_1q)


def _finish(U, ops, phase_guess, basis_1q):
    """Compute the exact global phase of ``ops`` relative to ``U`` and verify."""
    V = ops_unitary(ops, 2)
    i, j = np.unravel_index(np.argmax(np.abs(V)), V.shape)
    phase = float(np.angle(U[i, j] / V[i, j]))
    if not np.allclose(U, np.exp(1j * phase) * V, atol=1e-7):
        raise ArithmeticError("two-qubit synthesis failed verification")
    return ops, phase


# ---------------------------------------------------------------------------
# uniformly controlled rotations (Gray-code construction)
# ---------------------------------------------------------------------------
def _gray(i: int) -> int:
    return i ^ (i >> 1)


def uc_rotation_ops(axis: str, angles, controls, target):
    """Multiplexed rotation: apply ``R_axis(angles[j])`` on ``target`` when the
    controls (``controls[0]`` most significant) are in basis state ``j``.

    Works with numeric or symbolic angles (the angle transform is linear).
    Uses ``2^k`` rotations and ``2^k`` CNOTs.
    """
    axis = axis.lower()
    if axis not in ("y", "z"):
        raise ValueError("axis must be 'y' or 'z'")
    angles = list(angles)
    k = len(controls)
    if len(angles) != 2**k:
        raise ValueError("need 2^k angles")
    gate = "r" + axis
    if k == 0:
        return [(gate, (target,), (angles[0],))]
    n = 2**k
    ops = []
    for i in range(n):
        gi = _gray(i)
        theta = 0
        for j in range(n):
            sign = -1 if bin(gi & j).count("1") % 2 else 1
            theta = theta + sign * angles[j]
        theta = theta / n
        ops.append((gate, (target,), (theta,)))
        nxt = _gray((i + 1) % n)
        changed = (gi ^ nxt).bit_length() - 1  # bit index (0 = least significant)
        ctrl = controls[k - 1 - changed]
        ops.append(("cx", (ctrl, target), ()))
    return ops


# ---------------------------------------------------------------------------
# general n-qubit synthesis (quantum Shannon decomposition)
# ---------------------------------------------------------------------------
def _demultiplex(A: np.ndarray, B: np.ndarray):
    """``diag(A, B) = (I (x) V) diag(D, D^dag) (I (x) W)``."""
    from scipy.linalg import schur

    T, V = schur(A @ B.conj().T, output="complex")
    evals = np.diag(T)
    Dg = np.sqrt(evals)
    W = np.diag(Dg) @ V.conj().T @ B
    return V, Dg, W


def _qsd(U: np.ndarray, qubits: list[int], basis_1q: str):
    n = len(qubits)
    if n == 1:
        ops, ph = one_qubit_ops(U, basis_1q, qubits[0])
        return ops, ph
    if n == 2:
        ops, ph = two_qubit_ops(U, basis_1q)
        return [(g, tuple(qubits[q] for q in qs), ps) for g, qs, ps in ops], ph
    from scipy.linalg import cossin

    d = U.shape[0] // 2
    u, cs, vdh = cossin(U, p=d, q=d)
    L0, L1 = u[:d, :d], u[d:, d:]
    R0, R1 = vdh[:d, :d], vdh[d:, d:]
    c = np.clip(np.real(np.diag(cs[:d, :d])), -1, 1)
    s = np.real(np.diag(cs[d:, :d]))
    ry_angles = [2 * math.atan2(si, ci) for si, ci in zip(s, c)]
    top, rest = qubits[0], qubits[1:]
    ops: list = []
    phase = 0.0
    # right multiplexor diag(R0, R1)
    V, Dg, W = _demultiplex(R0, R1)
    o, p = _qsd(W, rest, basis_1q)
    ops += o
    phase += p
    ops += uc_rotation_ops("z", [-2 * np.angle(x) for x in Dg], rest, top)
    o, p = _qsd(V, rest, basis_1q)
    ops += o
    phase += p
    # cosine-sine core: multiplexed ry on top
    ops += uc_rotation_ops("y", ry_angles, rest, top)
    V, Dg, W = _demultiplex(L0, L1)
    o, p = _qsd(W, rest, basis_1q)
    ops += o
    phase += p
    ops += uc_rotation_ops("z", [-2 * np.angle(x) for x in Dg], rest, top)
    o, p = _qsd(V, rest, basis_1q)
    ops += o
    phase += p
    return ops, phase


def synthesize_unitary(U: np.ndarray, basis_1q: str = "u3", with_phase: bool = True):
    """Exact gate list (``gphase`` included) for an arbitrary unitary."""
    U = np.asarray(U, dtype=complex)
    n = int(round(math.log2(U.shape[0])))
    ops, _ = _qsd(U, list(range(n)), basis_1q)
    V = ops_unitary(ops, n)
    i, j = np.unravel_index(np.argmax(np.abs(V)), V.shape)
    phase = float(np.angle(U[i, j] / V[i, j]))
    if not np.allclose(U, np.exp(1j * phase) * V, atol=1e-7):
        raise ArithmeticError("unitary synthesis failed verification")
    if with_phase and abs(phase) > 1e-12:
        ops = ops + [("gphase", (), (phase,))]
    return [(get_gate(g) if isinstance(g, str) else g, tuple(q), tuple(p)) for g, q, p in ops]
