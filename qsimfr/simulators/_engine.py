"""Execution engine shared by the state-vector and density-matrix simulators.

The engine runs a compiled :class:`~qsimfr.simulators.program.Program` on a
*state representation* (pure states or density matrices) and turns the result
into measurement outputs.

Mid-circuit measurements are handled in one of two ways:

* **branching** (exact): every measurement splits the ensemble into
  unnormalised branches, one per outcome, each carrying its classical bits.
  The squared norm (trace) of a branch is its probability.  Feed-forward
  blocks run per branch.  Density-matrix branches with equal bits are merged.
* **trajectories** (sampling, pure states only): the batch is replicated
  ``T`` times and every replica samples its own measurement outcomes and Kraus
  operators; conditionals are evaluated per replica with masks.  Used for
  noisy pure-state simulation and when branching would explode.

Both produce an *ensemble*: a list of branches whose per-element results add
up (after folding the ``T`` replicas) to the exact (or sampled) answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .._backend import Backend
from .._kernels import apply_diagonal, apply_matrix
from ..ir.gates import get_gate
from ..ir.measurements import (
    BitCounts,
    Counts,
    DensityMatrix,
    ExpVal,
    MeasurementProcess,
    Probs,
    Sample,
    State,
    Var,
)
from ..ir.observables import Hermitian, PauliString
from .channels import KrausChannel, apply_readout
from .noise import NoiseModel, Timeline
from .program import DelayK, GateK, IfK, MeasureK, Program, ResetK

__all__ = ["SVRep", "DMRep", "Branch", "Ensemble", "run_program", "compute_results", "BranchLimitError"]


class BranchLimitError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# state representations
# ---------------------------------------------------------------------------
def _sum_except_batch(B: Backend, x):
    return x.reshape(x.shape[0], -1).sum(1)


def _bmask(B: Backend, ndim: int, axis: int, values):
    shape = [1] * ndim
    shape[axis] = 2
    return B.asarray(np.asarray(values, dtype=complex).reshape(shape), complex_=True)


def _trace_pairs(B: Backend, x, k: int, r: int):
    """``x`` shaped ``(b, K, R, K, R)``: trace over the R pair -> ``(b, K, K)``."""
    if B.name == "torch":
        return B.torch.diagonal(x, dim1=2, dim2=4).sum(-1)
    return np.einsum("bkrlr->bkl", x)


class SVRep:
    """Batched pure states ``(b, 2, ..., 2)``."""

    kind = "statevector"
    mergeable = False

    def __init__(self, B: Backend, n: int):
        self.B = B
        self.n = n

    def init(self, b: int):
        s = self.B.zeros((b,) + (2,) * self.n)
        s[(slice(None),) + (0,) * self.n] = 1.0
        return s

    def apply(self, s, diag, mat, wires):
        if diag is not None:
            return apply_diagonal(self.B, s, diag, wires, self.n)
        return apply_matrix(self.B, s, mat, wires, self.n)

    def project(self, s, q: int, o: int):
        return s * _bmask(self.B, self.n + 1, q + 1, [1 - o, o])

    def weight(self, s):
        return _sum_except_batch(self.B, self.B.abs2(s))

    def flip(self, s, q: int):
        return self.B.flip(s, q + 1)

    def scale(self, s, w):
        """Multiply probabilities by ``w`` (scalar or per batch element)."""
        f = np.sqrt(w) if np.isscalar(w) else self.B.asarray(np.sqrt(w), real=True).reshape((-1,) + (1,) * self.n)
        return s * f

    def diag_probs(self, s):
        return self.B.abs2(s)

    def apply_pauli(self, s, ps: PauliString):
        phase = 1.0 + 0j
        for q, p in ps.ops:
            if p in ("Z", "Y"):
                s = s * _bmask(self.B, self.n + 1, q + 1, [1, -1])
            if p in ("X", "Y"):
                s = self.B.flip(s, q + 1)
            if p == "Y":
                phase *= 1j
        return s * phase if phase != 1 else s

    def inner(self, s, t):
        return self.B.real(_sum_except_batch(self.B, self.B.conj(s) * t))

    def expval_pauli(self, s, ps: PauliString):
        return self.inner(s, self.apply_pauli(s, ps))

    def expval_matrix(self, s, m, wires):
        return self.inner(s, apply_matrix(self.B, s, self.B.asarray(m, complex_=True), wires, self.n))

    def reduced(self, s, wires: Sequence[int]):
        B = self.B
        b = s.shape[0]
        k = len(wires)
        st = B.moveaxis(s, [w + 1 for w in wires], list(range(1, k + 1))).reshape(b, 2**k, -1)
        if B.name == "torch":
            return B.torch.einsum("bir,bjr->bij", st, st.conj())
        return np.einsum("bir,bjr->bij", st, st.conj())


class DMRep:
    """Batched density matrices ``(b, 2,...,2 [rows], 2,...,2 [cols])``."""

    kind = "density"
    mergeable = True

    def __init__(self, B: Backend, n: int):
        self.B = B
        self.n = n

    def init(self, b: int):
        r = self.B.zeros((b,) + (2,) * (2 * self.n))
        r[(slice(None),) + (0,) * (2 * self.n)] = 1.0
        return r

    def apply(self, r, diag, mat, wires):
        n, B = self.n, self.B
        cols = [w + n for w in wires]
        if diag is not None:
            r = apply_diagonal(B, r, diag, wires, 2 * n)
            return apply_diagonal(B, r, B.conj(diag), cols, 2 * n)
        r = apply_matrix(B, r, mat, wires, 2 * n)
        return apply_matrix(B, r, B.conj(mat), cols, 2 * n)

    def apply_channel(self, r, ch: KrausChannel, wires):
        out = None
        for k in ch.operators:
            kk = self.B.asarray(k, complex_=True)
            t = self.apply(r, None, kk, wires)
            out = t if out is None else out + t
        return out

    def project(self, r, q: int, o: int):
        m = [1 - o, o]
        r = r * _bmask(self.B, 2 * self.n + 1, q + 1, m)
        return r * _bmask(self.B, 2 * self.n + 1, q + 1 + self.n, m)

    def _flat(self, r):
        d = 2**self.n
        return r.reshape(r.shape[0], d, d)

    def _diag(self, r):
        m = self._flat(r)
        if self.B.name == "torch":
            return self.B.torch.diagonal(m, dim1=1, dim2=2)
        return np.diagonal(m, axis1=1, axis2=2)

    def weight(self, r):
        return self.B.real(self._diag(r).sum(-1))

    def flip(self, r, q: int):
        return self.B.flip(self.B.flip(r, q + 1), q + 1 + self.n)

    def scale(self, r, w):
        f = w if np.isscalar(w) else self.B.asarray(w, real=True).reshape((-1,) + (1,) * (2 * self.n))
        return r * f

    def diag_probs(self, r):
        return self.B.real(self._diag(r)).reshape((r.shape[0],) + (2,) * self.n)

    def expval_pauli(self, r, ps: PauliString):
        t = r
        phase = 1.0 + 0j
        for q, p in ps.ops:
            if p in ("Z", "Y"):
                t = t * _bmask(self.B, 2 * self.n + 1, q + 1, [1, -1])
            if p in ("X", "Y"):
                t = self.B.flip(t, q + 1)
            if p == "Y":
                phase *= 1j
        return self.B.real(self._diag(t).sum(-1) * phase)

    def expval_matrix(self, r, m, wires):
        t = apply_matrix(self.B, r, self.B.asarray(m, complex_=True), wires, 2 * self.n)
        return self.B.real(self._diag(t).sum(-1))

    def reduced(self, r, wires: Sequence[int]):
        B, n = self.B, self.n
        b = r.shape[0]
        k = len(wires)
        others = [q for q in range(n) if q not in wires]
        order = [0] + [w + 1 for w in wires] + [q + 1 for q in others] + [w + 1 + n for w in wires] + \
                [q + 1 + n for q in others]
        t = r.permute(*order) if B.name == "torch" else np.transpose(r, order)
        R = 2 ** len(others)
        t = t.reshape(b, 2**k, R, 2**k, R)
        return _trace_pairs(B, t, 2**k, R)


# ---------------------------------------------------------------------------
# ensembles
# ---------------------------------------------------------------------------
@dataclass
class Branch:
    state: Any
    bits: np.ndarray  # (1 or batch, num_clbits) int8
    timeline: Timeline | None = None


@dataclass
class Ensemble:
    rep: Any
    branches: list[Branch]
    fold: int  # trajectories per batch element (1 for exact branching)
    batch: int
    final_measurements: list[tuple[int, int]]
    noise: NoiseModel | None
    global_phase: Any = 0.0


def _gate_noise(noise, op: GateK, tl: Timeline | None):
    if noise is None or op.noiseless:
        return []
    chans = list(noise.gate_channels(op.gate.name, op.wires))
    if tl is not None:
        chans += tl.schedule(op.wires, noise.duration(op.gate.name, len(op.wires)))
    return chans


def run_program(rep, program: Program, theta, *, noise: NoiseModel | None = None, trajectories: int | None = None,
                rng: np.random.Generator | None = None, max_branches: int = 4096, initial_state=None) -> Ensemble:
    """Run ``program`` with slot values ``theta`` (``(b, S)``)."""
    B = rep.B
    b = int(theta.shape[0])
    nc = program.num_clbits
    rng = rng or np.random.default_rng()
    noise = None if noise is not None and noise.is_trivial else noise
    use_tl = noise is not None and bool(noise.relaxation)
    if trajectories:
        if rep.kind != "statevector":
            raise ValueError("trajectories are only defined for pure states")
        T = int(trajectories)
        if B.name == "torch":
            theta_t = theta.repeat_interleave(T, dim=0)
        else:
            theta_t = np.repeat(theta, T, axis=0)
        state = rep.init(b * T) if initial_state is None else _repeat(B, initial_state, T)
        bits = np.zeros((b * T, nc), dtype=np.int8)
        tl = Timeline(noise, program.num_qubits) if use_tl else None
        state, bits, tl = _run_traj(rep, program.ops, state, bits, theta_t, noise, tl, rng)
        if tl is not None:
            state = _traj_channels(rep, state, tl.align(), rng)
        state = rep.scale(state, 1.0 / T)
        branches = [Branch(state, bits, tl)]
        fold = T
    else:
        state = rep.init(b) if initial_state is None else initial_state
        tl = Timeline(noise, program.num_qubits) if use_tl else None
        branches = [Branch(state, np.zeros((1, nc), dtype=np.int8), tl)]
        branches = _run_branches(rep, program.ops, branches, theta, noise, max_branches)
        if use_tl:
            for br in branches:
                for ch, w in br.timeline.align():
                    br.state = rep.apply_channel(br.state, ch, w)
        fold = 1
    return Ensemble(rep, branches, fold, b, list(program.final_measurements), noise, program.global_phase)


def _repeat(B, x, T):
    if B.name == "torch":
        return x.repeat_interleave(T, dim=0)
    return np.repeat(x, T, axis=0)


# ---- exact branching -----------------------------------------------------------
def _merge(rep, branches: list[Branch]) -> list[Branch]:
    if not rep.mergeable or len(branches) < 2:
        return branches
    merged: dict[tuple, Branch] = {}
    for br in branches:
        key = (br.bits.tobytes(), None if br.timeline is None else tuple(br.timeline.t))
        if key in merged:
            merged[key].state = merged[key].state + br.state
        else:
            merged[key] = br
    return list(merged.values())


def _run_branches(rep, ops, branches: list[Branch], theta, noise, max_branches) -> list[Branch]:
    for op in ops:
        if isinstance(op, GateK):
            diag, mat = op.operator(rep.B, theta)
            for br in branches:
                br.state = rep.apply(br.state, diag, mat, op.wires)
                for ch, w in _gate_noise(noise, op, br.timeline):
                    br.state = _apply_channel_exact(rep, br.state, ch, w)
        elif isinstance(op, MeasureK):
            err = noise.readout.get(op.qubit) if noise is not None else None
            new: list[Branch] = []
            for br in branches:
                if br.timeline is not None:
                    for ch, w in br.timeline.schedule([op.qubit], noise.measure_duration):
                        br.state = _apply_channel_exact(rep, br.state, ch, w)
                for o in (0, 1):
                    s = rep.project(br.state, op.qubit, o)
                    if float(np.max(_np(rep.weight(s)))) < 1e-14:
                        continue
                    for rec in (0, 1):
                        p = 1.0 if err is None else float(err.matrix[rec, o])
                        if (err is None and rec != o) or p <= 0:
                            continue
                        bits = br.bits.copy()
                        bits[:, op.clbit] = rec
                        new.append(Branch(rep.scale(s, p) if p != 1.0 else s, bits,
                                          None if br.timeline is None else br.timeline.copy()))
            branches = _merge(rep, new)
        elif isinstance(op, ResetK):
            new = []
            for br in branches:
                if br.timeline is not None:
                    for ch, w in br.timeline.schedule([op.qubit], noise.reset_duration):
                        br.state = _apply_channel_exact(rep, br.state, ch, w)
                if rep.mergeable:
                    br.state = rep.project(br.state, op.qubit, 0) + rep.flip(rep.project(br.state, op.qubit, 1),
                                                                             op.qubit)
                    new.append(br)
                    continue
                for o in (0, 1):
                    s = rep.project(br.state, op.qubit, o)
                    if float(np.max(_np(rep.weight(s)))) < 1e-14:
                        continue
                    new.append(Branch(rep.flip(s, op.qubit) if o else s, br.bits.copy(),
                                      None if br.timeline is None else br.timeline.copy()))
            branches = new
        elif isinstance(op, DelayK):
            for br in branches:
                if br.timeline is not None:
                    for ch, w in br.timeline.schedule(op.wires, op.seconds):
                        br.state = _apply_channel_exact(rep, br.state, ch, w)
        elif isinstance(op, IfK):
            new = []
            for br in branches:
                body = op.true_ops if op.condition.evaluate(list(br.bits[0])) else op.false_ops
                new.extend(_run_branches(rep, body, [br], theta, noise, max_branches))
            branches = _merge(rep, new)
        if len(branches) > max_branches:
            raise BranchLimitError(
                f"exact simulation needs more than {max_branches} measurement branches; "
                "use shots with trajectory sampling instead")
    return branches


def _apply_channel_exact(rep, state, ch: KrausChannel, wires):
    if rep.kind == "density":
        return rep.apply_channel(state, ch, wires)
    raise ValueError("noise on pure states requires trajectory sampling (set shots or trajectories)")


def _np(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


# ---- trajectories --------------------------------------------------------------
def _traj_channels(rep, state, chans, rng):
    for ch, w in chans:
        state = _sample_kraus(rep, state, ch, w, rng)
    return state


def _sample_kraus(rep, state, ch: KrausChannel, wires, rng):
    B = rep.B
    outs = [rep.apply(state, None, B.asarray(k, complex_=True), wires) for k in ch.operators]
    if len(outs) == 1:
        return outs[0]
    probs = np.stack([_np(rep.weight(o)) for o in outs], axis=1)
    norm = probs.sum(1, keepdims=True)
    probs = probs / np.where(norm > 0, norm, 1)
    u = rng.random(probs.shape[0])
    pick = (probs.cumsum(1) < u[:, None]).sum(1).clip(0, len(outs) - 1)
    chosen = probs[np.arange(len(pick)), pick]
    coef = np.zeros_like(probs)
    coef[np.arange(len(pick)), pick] = np.sqrt(norm[:, 0]) / np.sqrt(np.where(chosen > 0, chosen * norm[:, 0], 1))
    out = None
    for k, o in enumerate(outs):
        c = B.asarray(coef[:, k], complex_=True).reshape((-1,) + (1,) * rep.n)
        out = o * c if out is None else out + o * c
    return out


def _where(B, mask: np.ndarray, a, b, ndim_extra: int):
    if B.name == "torch":
        m = B.torch.as_tensor(mask, device=a.device).reshape((-1,) + (1,) * ndim_extra)
        return B.torch.where(m, a, b)
    return np.where(mask.reshape((-1,) + (1,) * ndim_extra), a, b)


def _run_traj(rep, ops, state, bits, theta, noise, tl, rng):
    B = rep.B
    for op in ops:
        if isinstance(op, GateK):
            diag, mat = op.operator(B, theta)
            state = rep.apply(state, diag, mat, op.wires)
            state = _traj_channels(rep, state, _gate_noise(noise, op, tl), rng)
        elif isinstance(op, (MeasureK, ResetK)):
            q = op.qubit
            if tl is not None:
                dur = noise.measure_duration if isinstance(op, MeasureK) else noise.reset_duration
                state = _traj_channels(rep, state, tl.schedule([q], dur), rng)
            s1 = rep.project(state, q, 1)
            w1 = _np(rep.weight(s1))
            w = _np(rep.weight(state))
            p1 = np.clip(w1 / np.where(w > 0, w, 1), 0, 1)
            out = rng.random(len(p1)) < p1
            s0 = state - s1
            pick = np.where(out, p1, 1 - p1)
            scale = 1 / np.sqrt(np.where(pick > 0, pick, 1))
            state = _where(B, out, s1, s0, rep.n) * B.asarray(scale, complex_=True).reshape((-1,) + (1,) * rep.n)
            if isinstance(op, MeasureK):
                rec = out.astype(np.int8)
                err = noise.readout.get(q) if noise is not None else None
                if err is not None:
                    flip_p = np.where(out, err.p10, err.p01)
                    rec = np.where(rng.random(len(rec)) < flip_p, 1 - rec, rec).astype(np.int8)
                bits = bits.copy()
                bits[:, op.clbit] = rec
            else:
                state = _where(B, out, rep.flip(state, q), state, rep.n)
        elif isinstance(op, DelayK):
            if tl is not None:
                state = _traj_channels(rep, state, tl.schedule(op.wires, op.seconds), rng)
        elif isinstance(op, IfK):
            mask = op.condition.evaluate_array(bits)
            tl_t = None if tl is None else tl.copy()
            tl_f = None if tl is None else tl.copy()
            st_t, bt_t, tl_t = _run_traj(rep, op.true_ops, state, bits, theta, noise, tl_t, rng)
            st_f, bt_f, tl_f = _run_traj(rep, op.false_ops, state, bits, theta, noise, tl_f, rng)
            state = _where(B, mask, st_t, st_f, rep.n)
            bits = np.where(mask[:, None], bt_t, bt_f).astype(np.int8)
            if tl is not None:  # conservative: the later of both branches
                tl.t = [max(a, b2) for a, b2 in zip(tl_t.t, tl_f.t)]
    return state, bits, tl


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------
def _fold(B, x, batch: int, fold: int):
    if fold == 1:
        return x
    return x.reshape((batch, fold) + tuple(x.shape[1:])).sum(1)


def _marginal(B, p, n: int, wires: Sequence[int]):
    """``p`` shaped ``(b, 2,...,2)`` (real) -> ``(b, 2^k)`` over ``wires`` in that order."""
    keep = list(wires)
    drop = tuple(q + 1 for q in range(n) if q not in keep)
    if drop:
        p = p.sum(dim=drop) if B.name == "torch" else p.sum(axis=drop)
    rest = sorted(keep)
    perm = [0] + [rest.index(w) + 1 for w in keep]
    if perm != list(range(len(perm))):
        p = p.permute(*perm) if B.name == "torch" else np.transpose(p, perm)
    return p.reshape(p.shape[0], 2 ** len(keep))


def _probs(ens: Ensemble, wires):
    rep, B = ens.rep, ens.rep.B
    total = None
    for br in ens.branches:
        p = _marginal(B, rep.diag_probs(br.state), rep.n, wires)
        total = p if total is None else total + p
    return _fold(B, total, ens.batch, ens.fold)


def _expval_obs(ens: Ensemble, obs):
    rep, B = ens.rep, ens.rep.B
    total = None
    if isinstance(obs, Hermitian):
        for br in ens.branches:
            v = rep.expval_matrix(br.state, obs.matrix, obs.wires)
            total = v if total is None else total + v
        return _fold(B, total, ens.batch, ens.fold)
    diag_terms = [(s, c) for s, c in obs if s.is_diagonal and not s.is_identity]
    other = [(s, c) for s, c in obs if not s.is_diagonal]
    ident = sum((c.real for s, c in obs if s.is_identity), 0.0)
    for br in ens.branches:
        v = rep.weight(br.state) * ident
        if diag_terms:
            p = rep.diag_probs(br.state)
            for s, c in diag_terms:
                sign = np.ones((2,) * rep.n)
                for q, _ in s.ops:
                    shape = [1] * rep.n
                    shape[q] = 2
                    sign = sign * np.array([1.0, -1.0]).reshape(shape)
                sg = B.asarray(sign, real=True)
                v = v + c.real * (p * sg).reshape(p.shape[0], -1).sum(1)
        for s, c in other:
            v = v + c.real * rep.expval_pauli(br.state, s)
        total = v if total is None else total + v
    return _fold(B, total, ens.batch, ens.fold)


def _square(obs):
    if isinstance(obs, Hermitian):
        return Hermitian(obs.matrix @ obs.matrix, obs.wires)
    return obs * obs


def _reduced(ens: Ensemble, wires):
    rep, B = ens.rep, ens.rep.B
    total = None
    for br in ens.branches:
        r = rep.reduced(br.state, wires)
        total = r if total is None else total + r
    return _fold(B, total, ens.batch, ens.fold)


def _state(ens: Ensemble, bindings_phase):
    rep, B = ens.rep, ens.rep.B
    if rep.kind != "statevector" or len(ens.branches) != 1 or ens.fold != 1:
        raise ValueError("state() is only defined for a pure state; request density_matrix() instead")
    s = ens.branches[0].state
    s = s.reshape(s.shape[0], 2**rep.n)
    if bindings_phase is not None:
        gp = bindings_phase
        if np.ndim(_np(gp)) == 0 and float(_np(gp)) == 0.0:
            return s
        ph = B.torch.exp(1j * B.asarray(gp, real=True)) if B.name == "torch" else np.exp(1j * np.asarray(gp, float))
        if getattr(ph, "ndim", 0):
            ph = ph.reshape(-1, 1)
        s = s * ph
    return s


def _readout_probs(ens: Ensemble, p, wires):
    if ens.noise is None or not ens.noise.readout:
        return p
    return apply_readout(_np(p), ens.noise.readout_errors(wires))


def _bit_distribution(ens: Ensemble, num_clbits: int) -> np.ndarray:
    """Distribution over the classical register ``(batch, 2^num_clbits)``; bit 0 most significant."""
    if num_clbits > 24:
        raise ValueError("too many classical bits for a dense distribution")
    rep = ens.rep
    fm = ens.final_measurements
    qs = [q for q, _ in fm]
    cs = [c for _, c in fm]
    weights_pos = [num_clbits - 1 - c for c in range(num_clbits)]
    out = None
    for br in ens.branches:
        bits = br.bits.astype(np.int64)
        base = (bits * (1 << np.array(weights_pos, dtype=np.int64))).sum(1)  # (1 or b')
        if qs:
            p = _np(_marginal(rep.B, rep.diag_probs(br.state), rep.n, qs))
            if ens.noise is not None and ens.noise.readout:
                p = apply_readout(p, ens.noise.readout_errors(qs))
            mask = sum(1 << weights_pos[c] for c in set(cs))
            k = len(qs)
            codes = np.zeros(2**k, dtype=np.int64)
            for o in range(2**k):
                v = 0
                for i, c in enumerate(cs):
                    if (o >> (k - 1 - i)) & 1:
                        v |= 1 << weights_pos[c]
                codes[o] = v
            full = (base[:, None] & ~mask) | codes[None, :]
        else:
            p = _np(rep.weight(br.state))[:, None]
            full = base[:, None] * np.ones((1, 1), dtype=np.int64)
        nb = p.shape[0]
        full = np.broadcast_to(full, (nb, full.shape[1]))
        dist = np.zeros((nb, 2**num_clbits))
        np.add.at(dist, (np.arange(nb)[:, None].repeat(full.shape[1], 1), full), p)
        out = dist if out is None else out + dist
    if ens.fold > 1:
        out = out.reshape(ens.batch, ens.fold, -1).sum(1)
    return out


def _bitstring(i: int, k: int) -> str:
    return format(i, f"0{k}b") if k else ""


def _sample_counts(p: np.ndarray, shots: int, rng, k: int) -> list[dict[str, int]]:
    out = []
    for row in p:
        row = np.clip(row, 0, None)
        row = row / row.sum()
        c = rng.multinomial(shots, row)
        out.append({_bitstring(i, k): int(v) for i, v in enumerate(c) if v})
    return out


def _sample_bits(p: np.ndarray, shots: int, rng, k: int) -> np.ndarray:
    out = np.zeros((p.shape[0], shots, k), dtype=np.int8)
    for b, row in enumerate(p):
        row = np.clip(row, 0, None)
        idx = rng.choice(len(row), size=shots, p=row / row.sum())
        for j in range(k):
            out[b, :, j] = (idx >> (k - 1 - j)) & 1
    return out


_H = get_gate("h").matrix()
_SDG = get_gate("sdg").matrix()


def _expval_shots(ens: Ensemble, obs, shots: int, rng) -> np.ndarray:
    """Estimate ``<obs>`` from ``shots`` samples per qubit-wise-commuting group."""
    rep, B = ens.rep, ens.rep.B
    if isinstance(obs, Hermitian):
        vals, vecs = np.linalg.eigh(obs.matrix)
        rot = vecs.conj().T
        wires = list(obs.wires)
        p = None
        for br in ens.branches:
            s = rep.apply(br.state, None, B.asarray(rot, complex_=True), wires)
            q = _marginal(B, rep.diag_probs(s), rep.n, wires)
            p = q if p is None else p + q
        p = _readout_probs(ens, _np(_fold(B, p, ens.batch, ens.fold)), wires)
        est = []
        for row in p:
            c = rng.multinomial(shots, np.clip(row, 0, None) / np.clip(row, 0, None).sum())
            est.append(float(c @ vals) / shots)
        return np.array(est)
    total = np.zeros(ens.batch)
    for s_, c in obs:
        if s_.is_identity:
            total += c.real
    groups: list[list[tuple[PauliString, complex]]] = []
    for s_, c in obs:
        if s_.is_identity:
            continue
        for g in groups:
            if all(s_.qubitwise_commutes(t) for t, _ in g):
                g.append((s_, c))
                break
        else:
            groups.append([(s_, c)])
    for g in groups:
        basis: dict[int, str] = {}
        for s_, _ in g:
            basis.update(s_.as_dict)
        wires = sorted(basis)
        p = None
        for br in ens.branches:
            st = br.state
            for q in wires:
                if basis[q] == "X":
                    st = rep.apply(st, None, B.asarray(_H, complex_=True), [q])
                elif basis[q] == "Y":
                    st = rep.apply(st, None, B.asarray(_H @ _SDG, complex_=True), [q])
            m = _marginal(B, rep.diag_probs(st), rep.n, wires)
            p = m if p is None else p + m
        p = _readout_probs(ens, _np(_fold(B, p, ens.batch, ens.fold)), wires)
        k = len(wires)
        for b, row in enumerate(p):
            row = np.clip(row, 0, None)
            cnt = rng.multinomial(shots, row / row.sum())
            for s_, c in g:
                pos = [wires.index(q) for q in s_.wires]
                par = np.array([(-1) ** sum((i >> (k - 1 - j)) & 1 for j in pos) for i in range(2**k)])
                total[b] += c.real * float(cnt @ par) / shots
    return total


def compute_results(ens: Ensemble, measurements: Sequence[MeasurementProcess], *, shots: int | None = None,
                    rng: np.random.Generator | None = None, num_clbits: int = 0, global_phase=None) -> list:
    """Evaluate measurement processes on an ensemble (results have leading batch axis)."""
    rng = rng or np.random.default_rng()
    rep, B = ens.rep, ens.rep.B
    n = rep.n
    out: list[Any] = []
    for m in measurements:
        if isinstance(m, ExpVal):
            if shots:
                out.append(_expval_shots(ens, m.observable, shots, rng))
            else:
                out.append(_expval_obs(ens, m.observable))
        elif isinstance(m, Var):
            if shots:
                e = _expval_shots(ens, m.observable, shots, rng)
                e2 = _expval_shots(ens, _square(m.observable), shots, rng)
                out.append(e2 - e**2)
            else:
                e = _expval_obs(ens, m.observable)
                out.append(_expval_obs(ens, _square(m.observable)) - e**2)
        elif isinstance(m, Probs):
            wires = list(range(n)) if m.wires is None else list(m.wires)
            p = _probs(ens, wires)
            if ens.noise is not None and ens.noise.readout:
                p = B.asarray(_readout_probs(ens, p, wires), real=True)
            if shots:
                cnt = np.stack([rng.multinomial(shots, np.clip(r, 0, None) / np.clip(r, 0, None).sum())
                                for r in _np(p)])
                p = cnt / shots
            out.append(p)
        elif isinstance(m, (Counts, Sample)):
            if not shots:
                raise ValueError(f"{m.kind}() requires shots")
            wires = list(range(n)) if m.wires is None else list(m.wires)
            p = _readout_probs(ens, _np(_probs(ens, wires)), wires)
            if isinstance(m, Counts):
                out.append(_sample_counts(p, shots, rng, len(wires)))
            else:
                out.append(_sample_bits(p, shots, rng, len(wires)))
        elif isinstance(m, BitCounts):
            if num_clbits == 0:
                raise ValueError("the circuit has no classical bits")
            dist = _bit_distribution(ens, num_clbits)
            if shots:
                out.append(_sample_counts(dist, shots, rng, num_clbits))
            else:
                out.append([{_bitstring(i, num_clbits): float(v) for i, v in enumerate(row) if v > 1e-15}
                            for row in dist])
        elif isinstance(m, State):
            out.append(_state(ens, global_phase))
        elif isinstance(m, DensityMatrix):
            wires = list(range(n)) if m.wires is None else list(m.wires)
            out.append(_reduced(ens, wires))
        else:
            raise TypeError(f"unsupported measurement {m!r}")
    return out

