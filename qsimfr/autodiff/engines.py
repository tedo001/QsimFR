"""Gradient engines.

Every engine computes the Jacobian of the *differentiable* measurement
outputs of a program with respect to its slots::

    J[b, m, s] = d output[b, m] / d theta[b, s]

where ``output`` is the concatenation of all expval / var (one column each)
and probs (``2^k`` columns) results.  The chain rule to user parameters is
applied by the caller, either symbolically or by torch autograd.

adjoint
    One forward pass and one backward sweep over the gate list.  Exact,
    state-vector only, unitary programs, expval/var outputs.
parameter-shift
    ``2R`` shifted evaluations per slot from the generator spectrum of the gate
    the slot belongs to (``R = 1`` for Pauli rotations, ``R = 2`` for
    controlled rotations, ...).  Exact in expectation on any device, including
    shot-based QPUs.  All shifted parameter sets go out as one batch.
spsa
    Simultaneous perturbation: two evaluations per random direction,
    independent of the number of slots.
finite-diff
    Central differences (reference implementation).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .._backend import NumpyBackend, to_numpy
from .._kernels import apply_matrix
from ..ir.measurements import ExpVal, MeasurementProcess, Probs, Var
from ..ir.observables import Hermitian
from ..simulators._engine import SVRep
from ..simulators.program import GateK, Program

__all__ = [
    "differentiable",
    "output_sizes",
    "flatten_outputs",
    "unflatten_outputs",
    "adjoint_jacobian",
    "param_shift_jacobian",
    "spsa_jacobian",
    "finite_diff_jacobian",
    "slot_jacobian",
    "select_method",
    "GradientError",
    "METHODS",
]

METHODS = ("adjoint", "parameter-shift", "spsa", "finite-diff", "backprop")


class GradientError(ValueError):
    pass


def differentiable(m: MeasurementProcess) -> bool:
    return isinstance(m, (ExpVal, Var, Probs))


def output_sizes(ms: Sequence[MeasurementProcess], num_qubits: int) -> list[int]:
    out = []
    for m in ms:
        if isinstance(m, Probs):
            out.append(2 ** (num_qubits if m.wires is None else len(m.wires)))
        else:
            out.append(1)
    return out


def flatten_outputs(results: Sequence, ms: Sequence[MeasurementProcess]) -> np.ndarray:
    cols = []
    for r, m in zip(results, ms):
        r = to_numpy(r)
        cols.append(r.reshape(r.shape[0], -1))
    return np.concatenate(cols, axis=1)


def unflatten_outputs(flat, ms: Sequence[MeasurementProcess], num_qubits: int) -> list:
    out = []
    off = 0
    for m, k in zip(ms, output_sizes(ms, num_qubits)):
        piece = flat[:, off:off + k]
        out.append(piece if isinstance(m, Probs) else piece[:, 0])
        off += k
    return out


def _eval_flat(device, program: Program, theta: np.ndarray, ms, shots) -> np.ndarray:
    return flatten_outputs(device.execute(program, theta, list(ms), shots=shots), ms)


# ---------------------------------------------------------------------------
# adjoint
# ---------------------------------------------------------------------------
def _square(obs):
    return Hermitian(obs.matrix @ obs.matrix, obs.wires) if isinstance(obs, Hermitian) else obs * obs


def _apply_obs(rep: SVRep, state, obs):
    if isinstance(obs, Hermitian):
        return apply_matrix(rep.B, state, rep.B.asarray(obs.matrix, complex_=True), obs.wires, rep.n)
    out = None
    for s, c in obs:
        t = state * c if s.is_identity else rep.apply_pauli(state, s) * c
        out = t if out is None else out + t
    return out if out is not None else state * 0


def adjoint_jacobian(device, program: Program, theta, ms: Sequence[MeasurementProcess], shots=None):
    """Exact Jacobian by the adjoint method; returns ``(values (b, M), J (b, M, S))``."""
    if shots:
        raise GradientError("the adjoint method needs exact expectation values (shots=None)")
    if not program.is_unitary:
        raise GradientError("the adjoint method needs a unitary program (no mid-circuit measurement/reset/if)")
    if any(not isinstance(m, (ExpVal, Var)) for m in ms):
        raise GradientError("the adjoint method supports expval and var outputs")
    noise = getattr(device, "noise_model", None)
    if getattr(device, "kind", "statevector") != "statevector" or (noise is not None and not noise.is_trivial):
        raise GradientError("the adjoint method needs a noiseless state-vector device")
    theta = np.asarray(to_numpy(theta), dtype=float)
    if theta.ndim == 1:
        theta = theta[None]
    b, S = theta.shape
    B = NumpyBackend()
    rep = SVRep(B, program.num_qubits)
    ops = [op for op in program.ops if isinstance(op, GateK)]
    mats = [op.operator(B, theta) for op in ops]
    psi = rep.init(b)
    for op, (d, m) in zip(ops, mats):
        psi = rep.apply(psi, d, m, op.wires)

    # observables whose expectation we differentiate, and how they combine into outputs
    obs_list = []
    for m in ms:
        obs_list.append(m.observable)
        if isinstance(m, Var):
            obs_list.append(_square(m.observable))
    lams = [_apply_obs(rep, psi, o) for o in obs_list]
    vals = np.stack([rep.inner(psi, lam) for lam in lams], axis=1)  # (b, K)
    K = len(obs_list)
    G = np.zeros((b, K, S))
    for op, (d, m) in zip(reversed(ops), reversed(mats)):
        inv_d = None if d is None else np.conj(d)
        inv_m = None if m is None else np.conj(np.swapaxes(m, -1, -2))
        psi = rep.apply(psi, inv_d, inv_m, op.wires)
        slot_refs = [(i, v) for i, (kind, v) in enumerate(op.refs) if kind == "s"]
        for k, s in slot_refs:
            dU = op.gate.matrix_derivative(op.params(theta), k, B)
            mu = rep.apply(psi, None, dU, op.wires)
            for j, lam in enumerate(lams):
                G[:, j, s] += 2 * rep.inner(lam, mu)
        lams = [rep.apply(lam, inv_d, inv_m, op.wires) for lam in lams]

    # combine into outputs
    out_vals, out_J = [], []
    j = 0
    for m in ms:
        if isinstance(m, Var):
            e, e2 = vals[:, j], vals[:, j + 1]
            out_vals.append(e2 - e**2)
            out_J.append(G[:, j + 1] - 2 * e[:, None] * G[:, j])
            j += 2
        else:
            out_vals.append(vals[:, j])
            out_J.append(G[:, j])
            j += 1
    return np.stack(out_vals, axis=1), np.stack(out_J, axis=1)


# ---------------------------------------------------------------------------
# parameter shift
# ---------------------------------------------------------------------------
def _slot_recipe(program: Program, s: int, fd_step: float) -> list[tuple[float, float]]:
    op, k = program.slot_owner[s]
    rule = op.gate.shift_rule(k)
    if rule is None or rule.terms == 0:
        if rule is not None and rule.terms == 0:
            return []
        return [(fd_step, 1 / (2 * fd_step)), (-fd_step, -1 / (2 * fd_step))]
    return rule.recipe()


def _linearise(ms: Sequence[MeasurementProcess]) -> tuple[list[MeasurementProcess], list[tuple]]:
    """Replace each ``var(O)`` by ``expval(O), expval(O^2)`` (shift rules need linear outputs)."""
    expanded: list[MeasurementProcess] = []
    plan: list[tuple] = []
    for m in ms:
        if isinstance(m, Var):
            plan.append(("var", len(expanded)))
            expanded += [ExpVal(m.observable), ExpVal(_square(m.observable))]
        else:
            plan.append(("lin", len(expanded)))
            expanded.append(m)
    return expanded, plan


def param_shift_jacobian(device, program: Program, theta, ms, shots=None, *, fd_step: float = 1e-4,
                         slots: Sequence[int] | None = None):
    """Jacobian from parameter-shift rules (one batched device call).

    Variances are differentiated through ``d<O^2> - 2 <O> d<O>``.
    """
    theta = np.asarray(to_numpy(theta), dtype=float)
    if theta.ndim == 1:
        theta = theta[None]
    b, S = theta.shape
    slots = range(S) if slots is None else slots
    lin, plan = _linearise(ms)
    has_var = any(kind == "var" for kind, _ in plan)
    rows, meta = [], []
    for s in slots:
        for shift, coeff in _slot_recipe(program, s, fd_step):
            t = theta.copy()
            t[:, s] += shift
            rows.append(t)
            meta.append((s, coeff))
    sizes_lin = output_sizes(lin, program.num_qubits)
    M_lin = sum(sizes_lin)
    J_lin = np.zeros((b, M_lin, S))
    if rows or has_var:
        big = np.concatenate(rows + ([theta] if has_var else []), axis=0)
        flat = _eval_flat(device, program, big, lin, shots)
        for i, (s, coeff) in enumerate(meta):
            J_lin[:, :, s] += coeff * flat[i * b:(i + 1) * b]
        base = flat[len(rows) * b:] if has_var else None
    offs = np.cumsum([0] + sizes_lin)
    blocks = []
    for kind, i in plan:
        if kind == "var":
            e = base[:, offs[i]]
            blocks.append((J_lin[:, offs[i + 1]] - 2 * e[:, None] * J_lin[:, offs[i]])[:, None, :])
        else:
            blocks.append(J_lin[:, offs[i]:offs[i + 1]])
    return np.concatenate(blocks, axis=1)


# ---------------------------------------------------------------------------
# SPSA and finite differences
# ---------------------------------------------------------------------------
def spsa_jacobian(device, program: Program, theta, ms, shots=None, *, epsilon: float = 0.05,
                  num_directions: int = 4, rng: np.random.Generator | None = None):
    rng = rng or np.random.default_rng()
    theta = np.asarray(to_numpy(theta), dtype=float)
    if theta.ndim == 1:
        theta = theta[None]
    b, S = theta.shape
    M = sum(output_sizes(ms, program.num_qubits))
    if S == 0:
        return np.zeros((b, M, 0))
    deltas = rng.choice([-1.0, 1.0], size=(num_directions, b, S))
    rows = []
    for d in deltas:
        rows += [theta + epsilon * d, theta - epsilon * d]
    flat = _eval_flat(device, program, np.concatenate(rows, axis=0), ms, shots)
    J = np.zeros((b, M, S))
    for i, d in enumerate(deltas):
        plus = flat[(2 * i) * b:(2 * i + 1) * b]
        minus = flat[(2 * i + 1) * b:(2 * i + 2) * b]
        J += ((plus - minus) / (2 * epsilon))[:, :, None] * d[:, None, :]
    return J / num_directions


def finite_diff_jacobian(device, program: Program, theta, ms, shots=None, *, h: float = 1e-6):
    theta = np.asarray(to_numpy(theta), dtype=float)
    if theta.ndim == 1:
        theta = theta[None]
    b, S = theta.shape
    M = sum(output_sizes(ms, program.num_qubits))
    if S == 0:
        return np.zeros((b, M, 0))
    rows = []
    for s in range(S):
        for sign in (1, -1):
            t = theta.copy()
            t[:, s] += sign * h
            rows.append(t)
    flat = _eval_flat(device, program, np.concatenate(rows, axis=0), ms, shots)
    J = np.zeros((b, M, S))
    for s in range(S):
        J[:, :, s] = (flat[(2 * s) * b:(2 * s + 1) * b] - flat[(2 * s + 1) * b:(2 * s + 2) * b]) / (2 * h)
    return J


# ---------------------------------------------------------------------------
# dispatch
# ---------------------------------------------------------------------------
def select_method(diff_method: str, device, program: Program, ms, shots, torch_inputs: bool) -> str:
    """Resolve ``"best"`` to a concrete method for this device/program."""
    if diff_method != "best":
        if diff_method not in METHODS:
            raise GradientError(f"unknown diff_method {diff_method!r}; choose from {METHODS} or 'best'")
        return diff_method
    analytic = not shots and getattr(device, "analytic", False)
    if torch_inputs and analytic and getattr(device, "supports_backprop", False):
        return "backprop"
    if analytic and getattr(device, "supports_adjoint", False) and program.is_unitary and \
            all(isinstance(m, (ExpVal, Var)) for m in ms):
        return "adjoint"
    return "parameter-shift"


def slot_jacobian(method: str, device, program: Program, theta, ms, shots=None, **options) -> np.ndarray:
    """Dispatch to an engine; returns ``J`` with shape ``(b, M, S)``."""
    if method == "adjoint":
        return adjoint_jacobian(device, program, theta, ms, shots)[1]
    if method == "parameter-shift":
        return param_shift_jacobian(device, program, theta, ms, shots, **options)
    if method == "spsa":
        return spsa_jacobian(device, program, theta, ms, shots, **options)
    if method == "finite-diff":
        return finite_diff_jacobian(device, program, theta, ms, shots, **options)
    raise GradientError(f"method {method!r} does not produce a slot Jacobian")
