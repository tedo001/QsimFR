"""Compilation of a :class:`~qsimfr.ir.QCircuit` into a flat simulator program.

A program is the circuit with every gate resolved to a library gate on
concrete wires, and every *symbolic* gate parameter replaced by a reference to
a **slot**.  Slots are evaluated in one go into an array ``theta`` of shape
``(batch, n_slots)`` from user bindings, so

* broadcasting over a batch of parameter sets is a single batched tensor
  operation inside the simulator, and
* gradient engines differentiate with respect to slots, while the chain rule
  through the classical expressions that define the slots is handled either
  symbolically (:meth:`Program.slot_jacobian`) or by torch autograd.

Terminal measurements (nothing touches the qubit or reads the bit afterwards)
are removed from the instruction stream and recorded in
``final_measurements`` so they can be sampled from the final state instead of
branching the simulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .._backend import Backend, get_backend, is_torch
from ..ir.circuit import (
    Barrier,
    Condition,
    Delay,
    Duration,
    GateOp,
    IfElse,
    Instruction,
    Measurement,
    QCircuit,
    Reset,
)
from ..ir.gates import CompositeGate, QGate
from ..ir.params import Param, ParamExpr, evaluate

__all__ = ["Program", "GateK", "MeasureK", "ResetK", "IfK", "DelayK", "compile_circuit", "ProgramError"]


class ProgramError(ValueError):
    pass


@dataclass
class GateK:
    gate: QGate
    wires: tuple[int, ...]
    refs: tuple[tuple[str, Any], ...]  # ("c", value) or ("s", slot index)
    noiseless: bool = False
    _np_matrix: Any = field(default=None, repr=False)
    _np_diag: Any = field(default=None, repr=False)

    @property
    def slots(self) -> list[int]:
        return [v for kind, v in self.refs if kind == "s"]

    @property
    def is_diagonal(self) -> bool:
        return self.gate.is_diagonal

    def params(self, theta) -> list:
        """Gate parameters for this op: floats or ``(batch,)`` columns of ``theta``."""
        return [v if kind == "c" else theta[:, v] for kind, v in self.refs]

    def operator(self, B: Backend, theta):
        """Return ``(diag, matrix)``; exactly one of them is not None."""
        if not any(kind == "s" for kind, _ in self.refs):
            if self.gate.is_diagonal:
                if self._np_diag is None:
                    self._np_diag = np.asarray(self.gate.diagonal([v for _, v in self.refs]), dtype=complex)
                return B.asarray(self._np_diag, complex_=True), None
            if self._np_matrix is None:
                self._np_matrix = np.asarray(self.gate.matrix([v for _, v in self.refs]), dtype=complex)
            return None, B.asarray(self._np_matrix, complex_=True)
        ps = self.params(theta)
        if self.gate.is_diagonal:
            return self.gate.diagonal(ps, B), None
        return None, self.gate.matrix(ps, B)


@dataclass
class MeasureK:
    qubit: int
    clbit: int


@dataclass
class ResetK:
    qubit: int


@dataclass
class DelayK:
    wires: tuple[int, ...]
    seconds: float


@dataclass
class IfK:
    condition: Condition
    true_ops: list
    false_ops: list


@dataclass
class Program:
    num_qubits: int
    num_clbits: int
    ops: list
    slot_exprs: list[ParamExpr]
    slot_owner: list[tuple[GateK, int]]  # (op, parameter index)
    parameters: list[Param]
    final_measurements: list[tuple[int, int]]
    global_phase: Any = 0.0
    _diff_cache: dict = field(default_factory=dict, repr=False)

    # ---- inspection --------------------------------------------------------
    @property
    def num_slots(self) -> int:
        return len(self.slot_exprs)

    @property
    def is_unitary(self) -> bool:
        return all(isinstance(op, (GateK, DelayK)) for op in self.ops)

    def gate_ops(self) -> list[GateK]:
        out: list[GateK] = []

        def walk(ops):
            for op in ops:
                if isinstance(op, GateK):
                    out.append(op)
                elif isinstance(op, IfK):
                    walk(op.true_ops)
                    walk(op.false_ops)

        walk(self.ops)
        return out

    # ---- slot evaluation -----------------------------------------------------
    def batch_size(self, bindings: Mapping[Any, Any] | None) -> int | None:
        """Common leading batch size of the bound values (None if all scalar)."""
        size = None
        for v in (bindings or {}).values():
            shape = tuple(getattr(v, "shape", ()))
            if len(shape) > 1:
                raise ProgramError("bound parameter values must be scalars or 1-D batches")
            if shape and shape[0] != 1:
                if size is not None and size != shape[0]:
                    raise ProgramError(f"inconsistent batch sizes {size} and {shape[0]}")
                size = shape[0]
        return size

    def slot_values(self, bindings: Mapping[Any, Any] | None = None, backend: Backend | None = None):
        """Evaluate all slots: returns ``theta`` with shape ``(batch, n_slots)``.

        ``bindings`` maps :class:`Param` objects (or their names) to scalars,
        1-D arrays (a batch) or torch tensors; torch inputs keep their graph.
        """
        bindings = dict(bindings or {})
        missing = [p.name for p in self.parameters if p not in bindings and p.name not in bindings]
        if missing:
            raise ProgramError(f"unbound parameters: {missing}")
        bsz = self.batch_size(bindings) or 1
        B = backend or get_backend(*bindings.values())
        cols = []
        for e in self.slot_exprs:
            v = evaluate(e, bindings)
            v = B.asarray(v, real=True)
            if B.name == "torch":
                v = v.reshape(-1).expand(bsz) if v.numel() == 1 else v.reshape(bsz)
            else:
                v = np.broadcast_to(np.asarray(v, dtype=B.rdtype).reshape(-1), (bsz,))
            cols.append(v)
        if not cols:
            return B.zeros((bsz, 0), complex_=False)
        if B.name == "torch":
            return B.torch.stack(cols, dim=1)
        return np.stack(cols, axis=1)

    def slot_jacobian(self, bindings: Mapping[Any, Any] | None = None) -> np.ndarray:
        """``d theta[b, s] / d parameters[p]`` as a NumPy array ``(batch, S, P)``."""
        bindings = {k: (v.detach().cpu().numpy() if is_torch(v) else v) for k, v in (bindings or {}).items()}
        bsz = self.batch_size(bindings) or 1
        J = np.zeros((bsz, self.num_slots, len(self.parameters)))
        for s, e in enumerate(self.slot_exprs):
            for j, p in enumerate(self.parameters):
                if p not in e.params():
                    continue
                key = (s, j)
                if key not in self._diff_cache:
                    self._diff_cache[key] = e.diff(p)
                J[:, s, j] = np.broadcast_to(np.asarray(evaluate(self._diff_cache[key], bindings), float), (bsz,))
        return J

    def to_circuit(self, theta_row: Sequence[Any] | None = None, *, slot_symbols: Sequence[Param] | None = None,
                   include_final_measurements: bool = True) -> QCircuit:
        """Rebuild a circuit, with slots set to ``theta_row`` values or to ``slot_symbols``."""
        if (theta_row is None) == (slot_symbols is None):
            raise ProgramError("give exactly one of theta_row / slot_symbols")
        vals = list(slot_symbols) if slot_symbols is not None else [float(v) for v in np.asarray(theta_row).ravel()]
        qc = QCircuit(self.num_qubits, self.num_clbits)

        def conv(ops):
            out: list[Instruction] = []
            for op in ops:
                if isinstance(op, GateK):
                    ps = tuple(v if kind == "c" else vals[v] for kind, v in op.refs)
                    out.append(GateOp(op.gate, op.wires, ps, ("noiseless",) if op.noiseless else ()))
                elif isinstance(op, MeasureK):
                    out.append(Measurement(op.qubit, op.clbit))
                elif isinstance(op, ResetK):
                    out.append(Reset(op.qubit))
                elif isinstance(op, DelayK):
                    out.append(Delay(op.wires, Duration(op.seconds * 1e9, "ns")))
                elif isinstance(op, IfK):
                    out.append(IfElse(op.condition, conv(op.true_ops), conv(op.false_ops) or None))
            return out

        qc.data = conv(self.ops)
        if include_final_measurements:
            qc.data += [Measurement(q, c) for q, c in self.final_measurements]
        if not isinstance(self.global_phase, ParamExpr):
            qc.global_phase = float(self.global_phase)
        return qc

    def global_phase_value(self, bindings: Mapping[Any, Any] | None = None):
        gp = self.global_phase
        if isinstance(gp, ParamExpr):
            return evaluate(gp, bindings or {})
        return float(gp)


# ---------------------------------------------------------------------------
# compilation
# ---------------------------------------------------------------------------
def _flatten_composites(ops: Sequence[Instruction]) -> list[Instruction]:
    out: list[Instruction] = []
    for ins in ops:
        if isinstance(ins, GateOp) and isinstance(ins.gate, CompositeGate):
            dec = ins.gate.decompose(ins.params)
            sub = [GateOp(g, tuple(ins.qubits[i] for i in q), tuple(ps), ins.annotations) for g, q, ps in dec]
            out.extend(_flatten_composites(sub))
        elif isinstance(ins, IfElse):
            out.append(IfElse(ins.condition, _flatten_composites(ins.true_body),
                              None if ins.false_body is None else _flatten_composites(ins.false_body)))
        else:
            out.append(ins)
    return out


def _touches(ins: Instruction) -> tuple[set[int], set[int], set[int]]:
    """(qubits touched, clbits read, clbits written) of an instruction, recursively."""
    if isinstance(ins, IfElse):
        q, r, w = set(), set(ins.condition.clbits), set()
        for sub in ins.true_body + (ins.false_body or []):
            a, b, c = _touches(sub)
            q |= a
            r |= b
            w |= c
        return q, r, w
    if isinstance(ins, Measurement):
        return {ins.qubit}, set(), {ins.clbit}
    return set(ins.qubits), set(), set()


def _split_terminal(ops: list[Instruction]) -> tuple[list[Instruction], list[tuple[int, int]]]:
    later_q: set[int] = set()
    later_r: set[int] = set()
    later_w: set[int] = set()
    terminal: list[tuple[int, int]] = []
    keep_rev: list[Instruction] = []
    for ins in reversed(ops):
        if isinstance(ins, (Barrier,)):
            keep_rev.append(ins)
            continue
        if isinstance(ins, Measurement) and ins.qubit not in later_q and ins.clbit not in later_r \
                and ins.clbit not in later_w:
            terminal.append((ins.qubit, ins.clbit))
            later_q.add(ins.qubit)
            later_w.add(ins.clbit)
            continue
        q, r, w = _touches(ins)
        later_q |= q
        later_r |= r
        later_w |= w
        keep_rev.append(ins)
    return list(reversed(keep_rev)), list(reversed(terminal))


def compile_circuit(circuit: QCircuit, *, defer_measurements: bool = True, dt: float = 0.222e-9) -> Program:
    """Compile ``circuit`` into a :class:`Program` (see module docstring).

    ``dt`` is the sample time used for delays written in ``dt`` units.
    """
    ops = _flatten_composites(circuit.data)
    final: list[tuple[int, int]] = []
    if defer_measurements:
        ops, final = _split_terminal(ops)
    slot_exprs: list[ParamExpr] = []
    owners: list[tuple[GateK, int]] = []

    def conv(seq) -> list:
        out = []
        for ins in seq:
            if isinstance(ins, GateOp):
                refs = []
                for p in ins.params:
                    if isinstance(p, ParamExpr) and not p.is_constant:
                        refs.append(("s", len(slot_exprs)))
                        slot_exprs.append(p)
                    else:
                        refs.append(("c", float(p)))
                k = GateK(ins.gate, tuple(ins.qubits), tuple(refs), noiseless="noiseless" in ins.annotations)
                for i, (kind, v) in enumerate(refs):
                    if kind == "s":
                        owners.append((k, i))
                out.append(k)
            elif isinstance(ins, Measurement):
                out.append(MeasureK(ins.qubit, ins.clbit))
            elif isinstance(ins, Reset):
                out.append(ResetK(ins.qubit))
            elif isinstance(ins, Delay):
                out.append(DelayK(tuple(ins.qubits), ins.duration.seconds(dt)))
            elif isinstance(ins, Barrier):
                continue
            elif isinstance(ins, IfElse):
                out.append(IfK(ins.condition, conv(ins.true_body), conv(ins.false_body or [])))
            else:  # pragma: no cover - defensive
                raise ProgramError(f"cannot compile instruction {ins!r}")
        return out

    prog_ops = conv(ops)
    return Program(
        num_qubits=circuit.num_qubits,
        num_clbits=circuit.num_clbits,
        ops=prog_ops,
        slot_exprs=slot_exprs,
        slot_owner=owners,
        parameters=list(circuit.parameters),
        final_measurements=final,
        global_phase=circuit.global_phase,
    )
