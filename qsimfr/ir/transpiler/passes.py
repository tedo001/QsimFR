"""Transpiler passes and the pass manager."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from ..circuit import Barrier, Delay, GateOp, IfElse, Instruction, Measurement, QCircuit, Reset
from ..gates import (
    CompositeGate,
    ControlledGate,
    InverseGate,
    PauliExpGate,
    PowerGate,
    QGate,
    UnitaryGate,
    get_gate,
)
from ..params import ParamExpr, as_expr
from .coupling import CouplingMap
from .routing import TranspilerError, apply_routing, sabre_layout
from .synthesis import (
    _kron_factor,
    kak_decompose,
    one_qubit_ops,
    ops_unitary,
    synthesize_unitary,
    two_qubit_ops,
)

__all__ = [
    "Target",
    "PropertySet",
    "BasePass",
    "PassManager",
    "Unroll",
    "BasisTranslator",
    "CancelInverses",
    "MergeRotations",
    "Optimize1Q",
    "Fuse2Q",
    "SabreLayoutRouting",
    "GateDirection",
    "RemoveBarriers",
    "CheckMap",
]

PI = math.pi
_TWO_Q_NATIVE = ("cx", "cz", "iswap")


# ---------------------------------------------------------------------------
@dataclass
class Target:
    """What a device can execute natively."""

    num_qubits: int | None = None
    coupling_map: CouplingMap | None = None
    basis_gates: tuple[str, ...] = ("rz", "sx", "x", "cx")
    name: str = "target"
    gate_durations: dict[str, float] = field(default_factory=dict)  # seconds
    supports_mid_circuit: bool = True

    def __post_init__(self):
        self.basis_gates = tuple(self.basis_gates)
        if self.coupling_map is not None and self.num_qubits is None:
            self.num_qubits = self.coupling_map.num_qubits

    @property
    def two_qubit_gate(self) -> str | None:
        for g in self.basis_gates:
            if g in _TWO_Q_NATIVE:
                return g
        return None

    @property
    def one_qubit_basis(self) -> str:
        b = set(self.basis_gates)
        if {"rz", "sx"} <= b:
            return "zsx"
        if {"rz", "ry"} <= b:
            return "zyz"
        if {"rz", "rx"} <= b:
            return "zxz"
        if "u3" in b or "u" in b:
            return "u3"
        raise TranspilerError(f"basis {self.basis_gates} lacks a universal single-qubit set")

    def to_dict(self) -> dict:
        return {"num_qubits": self.num_qubits, "basis_gates": list(self.basis_gates), "name": self.name,
                "coupling_map": None if self.coupling_map is None else self.coupling_map.to_dict()}


class PropertySet(dict):
    pass


class BasePass:
    name = "pass"

    def run(self, circuit: QCircuit, props: PropertySet) -> QCircuit:
        raise NotImplementedError

    def __repr__(self):
        return f"{type(self).__name__}()"


class PassManager:
    def __init__(self, passes: Iterable[BasePass] = ()):
        self.passes = list(passes)
        self.properties = PropertySet()

    def append(self, p: BasePass) -> "PassManager":
        self.passes.append(p)
        return self

    def run(self, circuit: QCircuit) -> QCircuit:
        self.properties = PropertySet()
        self.properties["log"] = []
        out = circuit
        for p in self.passes:
            before = out.size()
            out = p.run(out, self.properties)
            self.properties["log"].append((type(p).__name__, before, out.size()))
        return out


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _map_body(circuit: QCircuit, fn: Callable[[list[Instruction]], list[Instruction]]) -> QCircuit:
    def walk(seq):
        new = fn(seq)
        out = []
        for ins in new:
            if isinstance(ins, IfElse):
                out.append(IfElse(ins.condition, walk(ins.true_body),
                                  None if ins.false_body is None else walk(ins.false_body)))
            else:
                out.append(ins)
        return out

    c = circuit.copy()
    c.data = walk(circuit.data)
    return c


def _numeric(params) -> bool:
    return all(not isinstance(p, ParamExpr) and np.ndim(p) == 0 for p in params)


def _op(name_or_gate, qubits, params=()) -> GateOp:
    g = get_gate(name_or_gate) if isinstance(name_or_gate, str) else name_or_gate
    return GateOp(g, tuple(qubits), tuple(float(p) if isinstance(p, ParamExpr) and p.is_constant else p
                                         for p in params))


_CTRL1 = {"x": "cx", "y": "cy", "z": "cz", "h": "ch", "swap": "cswap", "rx": "crx", "ry": "cry", "rz": "crz",
          "p": "cp", "phase": "cp", "u1": "cp"}


def _expand_gate(op: GateOp) -> list[GateOp] | None:
    """One level of expansion for gates outside the <=2q library set, or None."""
    g = op.gate
    qs = op.qubits
    if isinstance(g, ControlledGate):
        nc = g.num_ctrl
        flips = [_op("x", (qs[i],)) for i, b in enumerate(g.ctrl_state) if b == "0"]
        base = g.base
        inner: list[GateOp] | None = None
        if nc == 1 and base.name in _CTRL1:
            inner = [_op(_CTRL1[base.name], qs, op.params)]
        elif nc == 1 and base.name in ("u3", "u", "U"):
            th, ph, la = op.params
            inner = [_op("cu", qs, (th, ph, la, 0.0))]
        elif nc == 2 and base.name == "x":
            inner = [_op("ccx", qs)]
        elif _numeric(op.params):
            m = ControlledGate(base, nc).matrix([float(p) for p in op.params])
            inner = _synth(m, qs)
        else:
            raise TranspilerError(f"cannot synthesize {g.name} with symbolic parameters")
        return flips + inner + flips
    if isinstance(g, (UnitaryGate,)):
        return _synth(g._const, qs)
    if isinstance(g, PowerGate):
        if float(g.exponent).is_integer() and g.exponent >= 0:
            return [GateOp(g.base, qs, op.params) for _ in range(int(g.exponent))]
        if _numeric(op.params):
            return _synth(g.matrix([float(p) for p in op.params]), qs)
        raise TranspilerError(f"cannot synthesize {g.name} with symbolic parameters")
    if isinstance(g, InverseGate):
        dec = g.decompose(op.params)
        if dec is not None:
            return [GateOp(sg, tuple(qs[i] for i in q), ps) for sg, q, ps in dec]
        if _numeric(op.params):
            return _synth(g.matrix([float(p) for p in op.params]), qs)
        raise TranspilerError(f"cannot invert {g.base.name} symbolically")
    if isinstance(g, (CompositeGate, PauliExpGate)) or g.num_qubits > 2:
        dec = g.decompose(op.params)
        if dec is None:
            if _numeric(op.params):
                return _synth(g.matrix([float(p) for p in op.params]), qs)
            raise TranspilerError(f"gate {g.name} has no decomposition")
        return [GateOp(sg, tuple(qs[i] for i in q), ps) for sg, q, ps in dec]
    if g.name == "gphase":
        return []
    return None


def _synth(m: np.ndarray, qs) -> list[GateOp]:
    out = []
    for g, q, ps in synthesize_unitary(m, basis_1q="u3", with_phase=False):
        out.append(GateOp(g, tuple(qs[i] for i in q), ps))
    return out


# ---------------------------------------------------------------------------
class Unroll(BasePass):
    """Expand everything to library gates on at most two qubits."""

    def run(self, circuit, props):
        def fn(seq):
            out: list[Instruction] = []
            stack = list(reversed(seq))
            while stack:
                ins = stack.pop()
                if isinstance(ins, GateOp):
                    exp = _expand_gate(ins)
                    if exp is not None:
                        stack.extend(reversed(exp))
                        continue
                out.append(ins)
            return out

        c = _map_body(circuit, fn)
        c.global_phase = 0.0 if not isinstance(c.global_phase, ParamExpr) else c.global_phase
        return c


# ---------------------------------------------------------------------------
# basis translation
# ---------------------------------------------------------------------------
def _sym_1q(name: str, ps, basis: str, q: int) -> list[GateOp] | None:
    """Symbolic single-qubit rewrite rules (valid up to global phase)."""
    if basis == "zsx":
        if name == "rx":
            return [_op("rz", (q,), (PI / 2,)), _op("sx", (q,)), _op("rz", (q,), (ps[0] + PI,)), _op("sx", (q,)),
                    _op("rz", (q,), (PI / 2,))]
        if name == "ry":
            return [_op("sx", (q,)), _op("rz", (q,), (ps[0] + PI,)), _op("sx", (q,)), _op("rz", (q,), (PI,))]
        if name in ("u3", "u", "U"):
            th, ph, la = ps
            return [_op("rz", (q,), (la,)), _op("sx", (q,)), _op("rz", (q,), (th + PI,)), _op("sx", (q,)),
                    _op("rz", (q,), (ph + PI,))]
        if name == "u2":
            ph, la = ps
            return [_op("rz", (q,), (la - PI / 2,)), _op("sx", (q,)), _op("rz", (q,), (ph + PI / 2,))]
    if basis == "zyz":
        if name == "rx":
            return [_op("rz", (q,), (-PI / 2,)), _op("ry", (q,), (ps[0],)), _op("rz", (q,), (PI / 2,))]
        if name in ("u3", "u", "U"):
            th, ph, la = ps
            return [_op("rz", (q,), (la,)), _op("ry", (q,), (th,)), _op("rz", (q,), (ph,))]
        if name == "u2":
            ph, la = ps
            return [_op("rz", (q,), (la,)), _op("ry", (q,), (PI / 2,)), _op("rz", (q,), (ph,))]
    if basis == "zxz":
        if name == "ry":
            return [_op("rz", (q,), (-PI / 2,)), _op("rx", (q,), (ps[0],)), _op("rz", (q,), (PI / 2,))]
        if name in ("u3", "u", "U"):
            th, ph, la = ps
            return [_op("rz", (q,), (la - PI / 2,)), _op("rx", (q,), (th,)), _op("rz", (q,), (ph + PI / 2,))]
    if name in ("p", "phase", "u1"):
        return [_op("rz", (q,), (ps[0],))]
    if basis == "u3":
        if name == "rx":
            return [_op("u3", (q,), (ps[0], -PI / 2, PI / 2))]
        if name == "ry":
            return [_op("u3", (q,), (ps[0], 0.0, 0.0))]
        if name == "rz":
            return [_op("u3", (q,), (0.0, 0.0, ps[0]))]
        if name == "u2":
            return [_op("u3", (q,), (PI / 2, ps[0], ps[1]))]
    return None


@functools.lru_cache(maxsize=None)
def _cx_in_native(native: str) -> tuple[tuple, ...]:
    """CX expressed with the native 2q gate and u3 gates: list of (name, qubits, params)."""
    cx = get_gate("cx").matrix()
    if native == "cx":
        return (("cx", (0, 1), ()),)
    if native == "cz":
        return (("h", (1,), ()), ("cz", (0, 1), ()), ("h", (1,), ()))
    if native == "iswap":
        # CX ~ (locals) iSWAP (C0 x C1) iSWAP (locals): search a Clifford middle layer
        isw = get_gate("iswap").matrix()
        cands = ["id", "h", "s", "sdg", "sx", "sxdg", "x", "y", "z"]
        for a in cands:
            for b in cands:
                mid = np.kron(get_gate(a).matrix(), get_gate(b).matrix())
                T = isw @ mid @ isw
                k = kak_decompose(T)
                vals = sorted(abs(v) for v in (k.a, k.b, k.c))
                if vals[0] < 1e-9 and vals[1] < 1e-9 and abs(vals[2] - PI / 4) < 1e-9:
                    core = [("iswap", (0, 1), ()), (a, (0,), ()), (b, (1,), ()), ("iswap", (0, 1), ())]
                    return tuple(_wrap_locals(cx, core))
        raise TranspilerError("could not derive CX from iSWAP")
    raise TranspilerError(f"unsupported native two-qubit gate {native}")


def _wrap_locals(U: np.ndarray, core: list) -> list:
    """Find single-qubit gates L, R with U = e^{ig} L * core * R; return full list."""
    from .synthesis import _LAMBDA, _MAGIC, _MAGIC_DG, _match

    T = ops_unitary(core, 2)
    ku, kt = kak_decompose(U), kak_decompose(T)
    basis = np.vstack([np.ones(4), _LAMBDA])
    DU = np.exp(1j * (np.array([0.0, ku.a, ku.b, ku.c]) @ basis))
    DT = np.exp(1j * (np.array([0.0, kt.a, kt.b, kt.c]) @ basis))
    m = _match(DU, DT)
    if m is None:
        raise TranspilerError("gates are not locally equivalent")
    Pm, S, _ = m
    SPt = _MAGIC @ (np.diag(np.diag(S)) @ Pm.T) @ _MAGIC_DG
    Pp = _MAGIC @ Pm @ _MAGIC_DG
    L = np.kron(ku.A0, ku.A1) @ SPt @ np.kron(kt.A0, kt.A1).conj().T
    R = np.kron(kt.B0, kt.B1).conj().T @ Pp @ np.kron(ku.B0, ku.B1)
    A0, A1, _ = _kron_factor(L)
    B0, B1, _ = _kron_factor(R)
    pre = one_qubit_ops(B0, "u3", 0)[0] + one_qubit_ops(B1, "u3", 1)[0]
    post = one_qubit_ops(A0, "u3", 0)[0] + one_qubit_ops(A1, "u3", 1)[0]
    full = pre + list(core) + post
    V = ops_unitary(full, 2)
    i, j = np.unravel_index(np.argmax(np.abs(V)), V.shape)
    if not np.allclose(U, U[i, j] / V[i, j] * V, atol=1e-8):
        raise TranspilerError("local wrapping failed")
    return full


class BasisTranslator(BasePass):
    """Rewrite into the target basis (e.g. ``rz, sx, x, cx`` / ``cz`` / ``iswap``)."""

    def __init__(self, basis_gates: Sequence[str]):
        self.target = Target(basis_gates=tuple(basis_gates))
        self.basis = set(basis_gates)

    def run(self, circuit, props):
        b1 = self.target.one_qubit_basis
        native = self.target.two_qubit_gate

        def lower_2q(op: GateOp) -> list[GateOp]:
            # 1) to cx + 1q
            if op.gate.name == "cx":
                pieces = [op]
            else:
                dec = op.gate.decompose(op.params)
                if dec is not None:
                    pieces = []
                    for g, q, ps in dec:
                        sub = GateOp(g, tuple(op.qubits[i] for i in q), ps)
                        pieces.extend(lower_2q(sub) if g.num_qubits == 2 else [sub])
                    return pieces
                if not _numeric(op.params):
                    raise TranspilerError(f"cannot translate symbolic {op.gate.name}")
                ops, _ = two_qubit_ops(op.gate.matrix([float(p) for p in op.params]), "u3")
                pieces = [GateOp(get_gate(g), tuple(op.qubits[i] for i in q), ps) for g, q, ps in ops]
            # 2) cx -> native
            out = []
            for p in pieces:
                if p.gate.name == "cx" and native != "cx":
                    if native is None:
                        raise TranspilerError("target has no two-qubit gate")
                    for g, q, ps in _cx_in_native(native):
                        out.append(GateOp(get_gate(g), tuple(p.qubits[i] for i in q), ps))
                else:
                    out.append(p)
            return out

        def lower_1q(op: GateOp) -> list[GateOp]:
            name = op.gate.name
            q = op.qubits[0]
            if name in self.basis:
                return [op]
            if name == "id":
                return []
            if _numeric(op.params):
                ops, _ = one_qubit_ops(op.gate.matrix([float(p) for p in op.params]), b1, q)
                if b1 == "zsx" and "x" not in self.basis:
                    ops2 = []
                    for g, qq, ps in ops:
                        ops2 += [("sx", qq, ()), ("sx", qq, ())] if g == "x" else [(g, qq, ps)]
                    ops = ops2
                return [GateOp(get_gate(g), qq, ps) for g, qq, ps in ops]
            rule = _sym_1q(name, op.params, b1, q)
            if rule is None:
                raise TranspilerError(f"no symbolic rule for {name} into basis {sorted(self.basis)}")
            out = []
            for r in rule:
                out.extend(lower_1q(r) if r.gate.name not in self.basis else [r])
            return out

        def fn(seq):
            out: list[Instruction] = []
            for ins in seq:
                if not isinstance(ins, GateOp):
                    out.append(ins)
                    continue
                if ins.gate.name in self.basis:
                    out.append(ins)
                    continue
                n = ins.gate.num_qubits
                if n == 0:
                    continue  # global phase is irrelevant on hardware
                if n == 1:
                    out.extend(lower_1q(ins))
                elif n == 2:
                    for p in lower_2q(ins):
                        if p.gate.name in self.basis:
                            out.append(p)
                        elif p.gate.num_qubits == 1:
                            out.extend(lower_1q(p))
                        else:
                            raise TranspilerError(f"could not lower {p.gate.name}")
                else:
                    raise TranspilerError(f"run Unroll before BasisTranslator (found {ins.gate.name})")
            return out

        return _map_body(circuit, fn)


# ---------------------------------------------------------------------------
# optimisation
# ---------------------------------------------------------------------------
_SYMMETRIC = {"cz", "swap", "iswap", "rzz", "rxx", "ryy", "cp"}
_ROTATIONS = {"rx": 4 * PI, "ry": 4 * PI, "rz": 4 * PI, "p": 2 * PI, "phase": 2 * PI, "u1": 2 * PI,
              "rzz": 4 * PI, "rxx": 4 * PI, "ryy": 4 * PI, "crz": 4 * PI, "crx": 4 * PI, "cry": 4 * PI,
              "cp": 2 * PI}


def _same_wires(a: GateOp, b: GateOp) -> bool:
    if a.qubits == b.qubits:
        return True
    return a.gate.name in _SYMMETRIC and set(a.qubits) == set(b.qubits)


def _is_inverse_pair(a: GateOp, b: GateOp) -> bool:
    if not _same_wires(a, b):
        return False
    inv = a.inverse()
    if inv.gate.name != b.gate.name or len(inv.params) != len(b.params):
        return False
    for x, y in zip(inv.params, b.params):
        if isinstance(x, ParamExpr) or isinstance(y, ParamExpr):
            if not as_expr(x).structurally_equal(as_expr(y)):
                return False
        elif np.ndim(x) or np.ndim(y) or abs(float(x) - float(y)) > 1e-12:
            return False
    return True


class _Peephole(BasePass):
    """Base for passes that look at consecutive ops on the same wires."""

    def combine(self, a: GateOp, b: GateOp) -> list[GateOp] | None:  # None = no change
        raise NotImplementedError

    def run(self, circuit, props):
        def fn(seq):
            changed = True
            ops = list(seq)
            while changed:
                changed = False
                last: dict[int, int] = {}
                out: list[Instruction | None] = []
                for ins in ops:
                    if isinstance(ins, GateOp) and ins.qubits:
                        prev_idx = {last.get(q) for q in ins.qubits}
                        if len(prev_idx) == 1 and None not in prev_idx:
                            j = prev_idx.pop()
                            prev = out[j]
                            if isinstance(prev, GateOp) and set(prev.qubits) == set(ins.qubits):
                                res = self.combine(prev, ins)
                                if res is not None:
                                    changed = True
                                    out[j] = None
                                    for q in prev.qubits:
                                        last.pop(q, None)
                                    # find previous op index per qubit again (slow path but simple)
                                    for k in range(len(out) - 1, -1, -1):
                                        o = out[k]
                                        if o is None:
                                            continue
                                        for q in o.qubits:
                                            if q in ins.qubits and q not in last:
                                                last[q] = k
                                    for r in res:
                                        out.append(r)
                                        for q in r.qubits:
                                            last[q] = len(out) - 1
                                    continue
                    out.append(ins)
                    for q in ins.qubits:
                        last[q] = len(out) - 1
                ops = [o for o in out if o is not None]
            return ops

        return _map_body(circuit, fn)


class CancelInverses(_Peephole):
    """Remove adjacent gate/inverse pairs (``h h``, ``cx cx``, ``s sdg`` ...)."""

    def combine(self, a, b):
        return [] if _is_inverse_pair(a, b) else None


class MergeRotations(_Peephole):
    """Merge consecutive same-axis rotations; drop identities (mod period)."""

    def combine(self, a, b):
        name = a.gate.name
        if name != b.gate.name or name not in _ROTATIONS or not _same_wires(a, b):
            return None
        if name.startswith("c") and a.qubits != b.qubits:
            return None
        s = a.params[0] + b.params[0]
        if isinstance(s, ParamExpr):
            s = float(s) if s.is_constant else s
        if not isinstance(s, ParamExpr) and np.ndim(s) == 0:
            per = _ROTATIONS[name]
            r = math.fmod(float(s), per)
            if abs(r) < 1e-12 or abs(abs(r) - per) < 1e-12:
                return []
        return [GateOp(a.gate, a.qubits, (s,))]


class Optimize1Q(BasePass):
    """Collapse runs of numeric single-qubit gates and resynthesize them."""

    def __init__(self, basis: str = "u3", basis_gates: Sequence[str] | None = None):
        self.basis_gates = None if basis_gates is None else set(basis_gates)
        self.basis = Target(basis_gates=tuple(basis_gates)).one_qubit_basis if basis_gates else basis

    def run(self, circuit, props):
        def flush(run: list[GateOp], out: list[Instruction]):
            if not run:
                return
            if len(run) == 1 and (self.basis_gates is None or run[0].gate.name in self.basis_gates):
                out.append(run[0])
                return
            q = run[0].qubits[0]
            m = np.eye(2, dtype=complex)
            for op in run:
                m = op.gate.matrix([float(p) for p in op.params]) @ m
            ops, _ = one_qubit_ops(m, self.basis, q)
            if self.basis == "zsx" and self.basis_gates is not None and "x" not in self.basis_gates:
                ops = [o for g, qq, ps in ops for o in ([("sx", qq, ()), ("sx", qq, ())] if g == "x" else [(g, qq, ps)])]
            new = [GateOp(get_gate(g), qq, ps) for g, qq, ps in ops]
            out.extend(new if len(new) <= len(run) else run)

        def fn(seq):
            out: list[Instruction] = []
            runs: dict[int, list[GateOp]] = {}
            for ins in seq:
                if (isinstance(ins, GateOp) and len(ins.qubits) == 1 and _numeric(ins.params)
                        and ins.gate.num_params == len(ins.params)):
                    runs.setdefault(ins.qubits[0], []).append(ins)
                    continue
                for q in ins.qubits:
                    flush(runs.pop(q, []), out)
                out.append(ins)
            for q in sorted(runs):
                flush(runs[q], out)
            return out

        return _map_body(circuit, fn)


class Fuse2Q(BasePass):
    """Collect maximal blocks acting on a qubit pair.

    ``mode="unitary"`` replaces each block by one :class:`UnitaryGate` (fast
    simulation); ``mode="resynth"`` re-synthesizes blocks with KAK whenever
    that lowers the two-qubit gate count (hardware compilation).
    """

    def __init__(self, mode: str = "resynth", min_block: int = 2):
        if mode not in ("unitary", "resynth"):
            raise ValueError("mode must be 'unitary' or 'resynth'")
        self.mode = mode
        self.min_block = min_block

    def run(self, circuit, props):
        def fn(seq):
            out: list[Instruction | None] = []
            blocks: dict[frozenset, dict] = {}
            owner: dict[int, frozenset] = {}
            pending1: dict[int, list[int]] = {}

            def close(key):
                blk = blocks.pop(key, None)
                if blk is None:
                    return
                for q in key:
                    owner.pop(q, None)
                self._finalize(blk, out)

            for ins in seq:
                numeric_gate = isinstance(ins, GateOp) and _numeric(ins.params) and 0 < len(ins.qubits) <= 2
                if numeric_gate and len(ins.qubits) == 2:
                    key = frozenset(ins.qubits)
                    if owner.get(ins.qubits[0]) == key and owner.get(ins.qubits[1]) == key:
                        out.append(ins)
                        blocks[key]["idx"].append(len(out) - 1)
                        continue
                    for q in ins.qubits:
                        if q in owner:
                            close(owner[q])
                    idx = []
                    for q in ins.qubits:
                        idx.extend(pending1.pop(q, []))
                    out.append(ins)
                    idx.append(len(out) - 1)
                    blocks[key] = {"idx": sorted(idx), "qubits": tuple(sorted(ins.qubits))}
                    for q in ins.qubits:
                        owner[q] = key
                    continue
                if numeric_gate and len(ins.qubits) == 1:
                    q = ins.qubits[0]
                    out.append(ins)
                    if q in owner:
                        blocks[owner[q]]["idx"].append(len(out) - 1)
                    else:
                        pending1.setdefault(q, []).append(len(out) - 1)
                    continue
                touched = set(ins.qubits)
                if isinstance(ins, IfElse):
                    touched |= set(ins.qubits)
                for q in touched:
                    if q in owner:
                        close(owner[q])
                    pending1.pop(q, None)
                out.append(ins)
            for key in list(blocks):
                close(key)
            flat: list[Instruction] = []
            for o in out:
                if isinstance(o, _Bundle):
                    flat.extend(o)
                elif o is not None:
                    flat.append(o)
            return flat

        return _map_body(circuit, fn)

    def _finalize(self, blk, out):
        idx = blk["idx"]
        ops = [out[i] for i in idx]
        if len(ops) < self.min_block:
            return
        a, b = blk["qubits"]
        local = {a: 0, b: 1}
        m = ops_unitary([(o.gate, tuple(local[q] for q in o.qubits), o.params) for o in ops], 2)
        if self.mode == "unitary":
            new = [GateOp(UnitaryGate(m, check=False), (a, b))]
        else:
            syn, _ = two_qubit_ops(m, "u3")
            ncx = sum(1 for g, _, _ in syn if g == "cx")
            cx_equiv = sum(_cx_cost(o) for o in ops if len(o.qubits) == 2)
            if ncx >= cx_equiv:
                return
            new = [GateOp(get_gate(g), tuple((a, b)[i] for i in q), ps) for g, q, ps in syn]
        for i in idx:
            out[i] = None
        # the block only touches (a, b), so its last position is a valid slot
        out[idx[-1]] = _Bundle(new)

    def __repr__(self):
        return f"Fuse2Q(mode={self.mode!r})"


class _Bundle(list):
    """Temporary container placed in the op list by Fuse2Q (flattened below)."""


def _cx_cost(op: GateOp) -> int:
    return {"cx": 1, "cz": 1, "cy": 1, "ch": 1, "iswap": 2, "swap": 3, "rzz": 2, "rxx": 2, "ryy": 2, "cp": 2,
            "crz": 2, "cry": 2, "crx": 2, "cu": 2}.get(op.gate.name, 3)


class SabreLayoutRouting(BasePass):
    """Choose an initial layout and insert SWAPs for the coupling map."""

    def __init__(self, coupling_map: CouplingMap, seed: int | None = 0, trials: int = 4,
                 initial_layout: Sequence[int] | None = None):
        self.coupling_map = coupling_map
        self.seed = seed
        self.trials = trials
        self.initial_layout = initial_layout

    def run(self, circuit, props):
        res = sabre_layout(circuit, self.coupling_map, seed=self.seed, trials=self.trials,
                           initial=self.initial_layout)
        props["num_swaps"] = res.num_swaps
        out = apply_routing(circuit, self.coupling_map, res)
        props["layout"] = out.layout
        return out


class GateDirection(BasePass):
    """Flip ``cx`` gates that go against a directed coupling map."""

    def __init__(self, coupling_map: CouplingMap):
        self.cm = coupling_map

    def run(self, circuit, props):
        if not self.cm.directed:
            return circuit

        def fn(seq):
            out = []
            for ins in seq:
                if isinstance(ins, GateOp) and ins.gate.name == "cx":
                    a, b = ins.qubits
                    if not self.cm.has_edge(a, b) and self.cm.has_edge(b, a):
                        out += [_op("h", (a,)), _op("h", (b,)), _op("cx", (b, a)), _op("h", (a,)), _op("h", (b,))]
                        continue
                out.append(ins)
            return out

        return _map_body(circuit, fn)


class RemoveBarriers(BasePass):
    def run(self, circuit, props):
        return _map_body(circuit, lambda seq: [i for i in seq if not isinstance(i, Barrier)])


class CheckMap(BasePass):
    """Record whether every 2q gate sits on a coupling-map edge (``props['is_mapped']``)."""

    def __init__(self, coupling_map: CouplingMap):
        self.cm = coupling_map

    def run(self, circuit, props):
        ok = True
        for ins in circuit.iter_ops():
            if isinstance(ins, GateOp) and len(ins.qubits) == 2:
                a, b = ins.qubits
                if not (self.cm.has_edge(a, b) if self.cm.directed else self.cm.is_adjacent(a, b)):
                    ok = False
                    break
        props["is_mapped"] = ok
        return circuit


_ = (Delay, Measurement, Reset, QGate, Any)
