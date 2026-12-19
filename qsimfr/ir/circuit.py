"""Backend-agnostic hybrid circuit IR.

A :class:`QCircuit` is a flat list of instructions over integer-indexed qubits
and classical bits, grouped into named registers for OpenQASM 3 interchange.
Instructions:

* :class:`GateOp`       unitary gate application (params may be symbolic)
* :class:`Measurement`  measure a qubit into a classical bit (mid-circuit OK)
* :class:`Reset`        reset a qubit to ``|0>``
* :class:`Barrier`      scheduling/optimisation barrier
* :class:`Delay`        explicit idle time
* :class:`IfElse`       classical feed-forward on measured bits

Pulse calibrations (``defcal``) are attached at circuit level.
"""

from __future__ import annotations

import contextlib
import copy as _copy
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

from .gates import (
    CompositeGate,
    PauliExpGate,
    QGate,
    UnitaryGate,
    get_gate,
)
from .params import Param, ParamExpr, as_expr, free_params

__all__ = [
    "QuantumRegister",
    "ClassicalRegister",
    "Condition",
    "Duration",
    "Instruction",
    "GateOp",
    "Measurement",
    "Reset",
    "Barrier",
    "Delay",
    "IfElse",
    "Layout",
    "QCircuit",
    "CircuitError",
]


class CircuitError(ValueError):
    pass


# ---------------------------------------------------------------------------
# registers & conditions
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class QuantumRegister:
    name: str
    size: int
    start: int

    def __getitem__(self, i: int) -> int:
        if isinstance(i, slice):
            return list(range(self.start, self.start + self.size))[i]
        if not -self.size <= i < self.size:
            raise IndexError(f"qubit index {i} out of range for register {self.name}")
        return self.start + (i % self.size)

    def __len__(self) -> int:
        return self.size

    def __iter__(self):
        return iter(range(self.start, self.start + self.size))

    @property
    def indices(self) -> list[int]:
        return list(self)


@dataclass(frozen=True)
class ClassicalRegister(QuantumRegister):
    pass


@dataclass(frozen=True)
class Condition:
    """``value`` compared against the classical bits ``clbits``.

    The bits form an unsigned integer with ``clbits[i]`` weighted ``2**i``
    (register semantics of OpenQASM).  ``register`` names the register when the
    condition was written against a whole register.
    """

    clbits: tuple[int, ...]
    value: int
    register: str | None = None

    def evaluate(self, bits: Mapping[int, int] | Sequence[int]) -> bool:
        acc = 0
        for i, b in enumerate(self.clbits):
            acc |= (int(bits[b]) & 1) << i
        return acc == self.value

    def evaluate_array(self, bits: np.ndarray) -> np.ndarray:
        """Vectorised evaluation on an ``(n_shots, n_clbits)`` integer array."""
        acc = np.zeros(bits.shape[0], dtype=np.int64)
        for i, b in enumerate(self.clbits):
            acc |= (bits[:, b].astype(np.int64) & 1) << i
        return acc == self.value


@dataclass(frozen=True)
class Duration:
    value: float
    unit: str = "ns"

    _SCALE = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "ns": 1e-9}

    def seconds(self, dt: float | None = None) -> float:
        if self.unit == "dt":
            if dt is None:
                raise ValueError("duration in dt requires the sample time")
            return self.value * dt
        return self.value * self._SCALE[self.unit]

    def __str__(self) -> str:
        v = int(self.value) if float(self.value).is_integer() else self.value
        return f"{v}{self.unit}"


# ---------------------------------------------------------------------------
# instructions
# ---------------------------------------------------------------------------
class Instruction:
    """Base class.  Subclasses provide ``qubits`` and ``clbits``."""

    name = "instruction"

    @property
    def clbits(self) -> tuple[int, ...]:
        return ()

    def remap(self, qmap: Mapping[int, int], cmap: Mapping[int, int] | None = None) -> "Instruction":
        raise NotImplementedError

    def params_iter(self) -> Iterator[Any]:
        return iter(())


@dataclass(eq=False)
class GateOp(Instruction):
    gate: QGate
    qubits: tuple[int, ...]
    params: tuple[Any, ...] = ()
    annotations: tuple[str, ...] = ()

    @property
    def name(self) -> str:  # type: ignore[override]
        return self.gate.name

    def params_iter(self):
        return iter(self.params)

    def remap(self, qmap, cmap=None):
        return GateOp(self.gate, tuple(qmap[q] for q in self.qubits), self.params, self.annotations)

    def matrix(self, backend=None):
        return self.gate.matrix(self.params, backend)

    def inverse(self) -> "GateOp":
        g, ps = self.gate.inverse(self.params)
        return GateOp(g, self.qubits, ps, self.annotations)

    def __repr__(self):
        ps = f"({', '.join(map(_pstr, self.params))})" if self.params else ""
        return f"{self.gate.name}{ps} {list(self.qubits)}"


@dataclass(eq=False)
class Measurement(Instruction):
    qubit: int
    clbit: int
    name = "measure"

    @property
    def qubits(self):  # type: ignore[override]
        return (self.qubit,)

    @property
    def clbits(self):  # type: ignore[override]
        return (self.clbit,)

    def remap(self, qmap, cmap=None):
        return Measurement(qmap[self.qubit], (cmap or {}).get(self.clbit, self.clbit))

    def __repr__(self):
        return f"measure q[{self.qubit}] -> c[{self.clbit}]"


@dataclass(eq=False)
class Reset(Instruction):
    qubit: int
    name = "reset"

    @property
    def qubits(self):  # type: ignore[override]
        return (self.qubit,)

    def remap(self, qmap, cmap=None):
        return Reset(qmap[self.qubit])

    def __repr__(self):
        return f"reset q[{self.qubit}]"


@dataclass(eq=False)
class Barrier(Instruction):
    qubits: tuple[int, ...]
    name = "barrier"

    def remap(self, qmap, cmap=None):
        return Barrier(tuple(qmap[q] for q in self.qubits))

    def __repr__(self):
        return f"barrier {list(self.qubits)}"


@dataclass(eq=False)
class Delay(Instruction):
    qubits: tuple[int, ...]
    duration: Duration
    name = "delay"

    def remap(self, qmap, cmap=None):
        return Delay(tuple(qmap[q] for q in self.qubits), self.duration)

    def __repr__(self):
        return f"delay[{self.duration}] {list(self.qubits)}"


@dataclass(eq=False)
class IfElse(Instruction):
    condition: Condition
    true_body: list[Instruction]
    false_body: list[Instruction] | None = None
    name = "if_else"

    @property
    def qubits(self):  # type: ignore[override]
        qs: dict[int, None] = {}
        for body in (self.true_body, self.false_body or []):
            for ins in body:
                for q in ins.qubits:
                    qs[q] = None
        return tuple(qs)

    @property
    def clbits(self):  # type: ignore[override]
        cs: dict[int, None] = {c: None for c in self.condition.clbits}
        for body in (self.true_body, self.false_body or []):
            for ins in body:
                for c in ins.clbits:
                    cs[c] = None
        return tuple(cs)

    def params_iter(self):
        for body in (self.true_body, self.false_body or []):
            for ins in body:
                yield from ins.params_iter()

    def remap(self, qmap, cmap=None):
        cond = self.condition
        if cmap:
            cond = Condition(tuple(cmap.get(c, c) for c in cond.clbits), cond.value, cond.register)
        return IfElse(
            cond,
            [i.remap(qmap, cmap) for i in self.true_body],
            None if self.false_body is None else [i.remap(qmap, cmap) for i in self.false_body],
        )

    def __repr__(self):
        return f"if ({self.condition.clbits} == {self.condition.value}) {{{len(self.true_body)} ops}}"


def _pstr(p: Any) -> str:
    if isinstance(p, ParamExpr):
        return p.to_qasm()
    if isinstance(p, (float, int, np.floating)):
        return f"{float(p):.4g}"
    return str(p)


@dataclass
class Layout:
    """Logical-to-physical qubit maps recorded by the transpiler."""

    initial: dict[int, int]
    final: dict[int, int]
    num_physical: int

    def physical(self, logical: int, final: bool = True) -> int:
        return (self.final if final else self.initial)[logical]


# ---------------------------------------------------------------------------
# circuit
# ---------------------------------------------------------------------------
_GATE_SHORTCUTS_0 = ["id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "sxdg"]
_GATE_SHORTCUTS_2Q = ["cx", "cy", "cz", "ch", "swap", "iswap"]


class QCircuit:
    """A hybrid quantum circuit."""

    def __init__(self, num_qubits: int = 0, num_clbits: int = 0, *, name: str = "circuit"):
        self.name = name
        self.qregs: list[QuantumRegister] = []
        self.cregs: list[ClassicalRegister] = []
        self.data: list[Instruction] = []
        self.global_phase: Any = 0.0
        self.calibrations: list[Any] = []  # pulse Calibration objects / raw text
        self.cal_preamble: list[str] = []  # raw `cal {}` statements
        self.metadata: dict[str, Any] = {}
        self.layout: Layout | None = None
        self._scopes: list[list[Instruction]] = []
        self._num_qubits = 0
        self._num_clbits = 0
        if num_qubits:
            self.add_qreg("q", num_qubits)
        if num_clbits:
            self.add_creg("c", num_clbits)

    # ---- registers ----------------------------------------------------
    @property
    def num_qubits(self) -> int:
        return self._num_qubits

    @property
    def num_clbits(self) -> int:
        return self._num_clbits

    def add_qreg(self, name: str, size: int) -> QuantumRegister:
        if any(r.name == name for r in self.qregs + self.cregs):
            raise CircuitError(f"register name '{name}' already used")
        reg = QuantumRegister(name, size, self._num_qubits)
        self.qregs.append(reg)
        self._num_qubits += size
        return reg

    def add_creg(self, name: str, size: int) -> ClassicalRegister:
        if any(r.name == name for r in self.qregs + self.cregs):
            raise CircuitError(f"register name '{name}' already used")
        reg = ClassicalRegister(name, size, self._num_clbits)
        self.cregs.append(reg)
        self._num_clbits += size
        return reg

    def qreg(self, name: str) -> QuantumRegister:
        for r in self.qregs:
            if r.name == name:
                return r
        raise KeyError(name)

    def creg(self, name: str) -> ClassicalRegister:
        for r in self.cregs:
            if r.name == name:
                return r
        raise KeyError(name)

    def ensure_clbits(self, n: int) -> None:
        if n > self._num_clbits:
            name = "c" if not any(r.name == "c" for r in self.cregs) else f"c{len(self.cregs)}"
            self.add_creg(name, n - self._num_clbits)

    # ---- appending -----------------------------------------------------
    def _scope(self) -> list[Instruction]:
        return self._scopes[-1] if self._scopes else self.data

    def _check_qubits(self, qubits: Sequence[int]) -> tuple[int, ...]:
        qs = tuple(int(q) for q in qubits)
        for q in qs:
            if not 0 <= q < self._num_qubits:
                raise CircuitError(f"qubit {q} out of range (circuit has {self._num_qubits})")
        if len(set(qs)) != len(qs):
            raise CircuitError(f"duplicate qubits {qs}")
        return qs

    def _check_clbit(self, c: int) -> int:
        if not 0 <= c < self._num_clbits:
            raise CircuitError(f"clbit {c} out of range (circuit has {self._num_clbits})")
        return int(c)

    def append(self, gate: QGate | str | Instruction, qubits: Sequence[int] = (), params: Sequence[Any] = (),
               annotations: Sequence[str] = ()) -> "QCircuit":
        if isinstance(gate, Instruction):
            self._scope().append(gate)
            return self
        g = get_gate(gate) if isinstance(gate, str) else gate
        qs = self._check_qubits(qubits)
        if len(qs) != g.num_qubits:
            raise CircuitError(f"gate {g.name} acts on {g.num_qubits} qubits, got {len(qs)}")
        ps = tuple(_normalize_param(p) for p in params)
        if len(ps) != g.num_params:
            raise CircuitError(f"gate {g.name} takes {g.num_params} params, got {len(ps)}")
        self._scope().append(GateOp(g, qs, ps, tuple(annotations)))
        return self

    # shortcut helpers ---------------------------------------------------
    def rx(self, theta, q):
        return self.append("rx", [q], [theta])

    def ry(self, theta, q):
        return self.append("ry", [q], [theta])

    def rz(self, theta, q):
        return self.append("rz", [q], [theta])

    def p(self, lam, q):
        return self.append("p", [q], [lam])

    phase = p

    def u(self, theta, phi, lam, q):
        return self.append("u3", [q], [theta, phi, lam])

    u3 = u

    def u1(self, lam, q):
        return self.append("u1", [q], [lam])

    def u2(self, phi, lam, q):
        return self.append("u2", [q], [phi, lam])

    def cp(self, lam, c, t):
        return self.append("cp", [c, t], [lam])

    def crx(self, theta, c, t):
        return self.append("crx", [c, t], [theta])

    def cry(self, theta, c, t):
        return self.append("cry", [c, t], [theta])

    def crz(self, theta, c, t):
        return self.append("crz", [c, t], [theta])

    def cu(self, theta, phi, lam, gamma, c, t):
        return self.append("cu", [c, t], [theta, phi, lam, gamma])

    def rxx(self, theta, a, b):
        return self.append("rxx", [a, b], [theta])

    def ryy(self, theta, a, b):
        return self.append("ryy", [a, b], [theta])

    def rzz(self, theta, a, b):
        return self.append("rzz", [a, b], [theta])

    def ccx(self, a, b, c):
        return self.append("ccx", [a, b, c])

    toffoli = ccx

    def cswap(self, a, b, c):
        return self.append("cswap", [a, b, c])

    def cnot(self, c, t):
        return self.append("cx", [c, t])

    def gphase(self, gamma):
        return self.append("gphase", [], [gamma])

    def pauliexp(self, theta, pauli: str, qubits: Sequence[int]):
        """``exp(-i theta/2 P)`` with Pauli word ``pauli`` on ``qubits``."""
        return self.append(get_gate(f"pauliexp_{pauli.upper()}"), qubits, [theta])

    def unitary(self, matrix, qubits: Sequence[int], label: str | None = None):
        return self.append(UnitaryGate(matrix, label=label), qubits)

    def controlled(self, gate: QGate | str, controls: Sequence[int], targets: Sequence[int],
                   params: Sequence[Any] = (), ctrl_state: str | None = None):
        g = get_gate(gate) if isinstance(gate, str) else gate
        return self.append(g.control(len(controls), ctrl_state), list(controls) + list(targets), params)

    def measure(self, qubit: int, clbit: int):
        self._check_qubits([qubit])
        self._check_clbit(clbit)
        self._scope().append(Measurement(int(qubit), int(clbit)))
        return self

    def measure_all(self, add_bits: bool = True):
        if add_bits:
            reg = self.add_creg("meas" if not any(r.name == "meas" for r in self.cregs) else f"meas{len(self.cregs)}",
                                self._num_qubits)
            for q in range(self._num_qubits):
                self.measure(q, reg[q])
        else:
            self.ensure_clbits(self._num_qubits)
            for q in range(self._num_qubits):
                self.measure(q, q)
        return self

    def reset(self, qubit: int):
        self._check_qubits([qubit])
        self._scope().append(Reset(int(qubit)))
        return self

    def barrier(self, *qubits: int):
        qs = self._check_qubits(qubits) if qubits else tuple(range(self._num_qubits))
        self._scope().append(Barrier(qs))
        return self

    def delay(self, duration: float | Duration, *qubits: int, unit: str = "ns"):
        d = duration if isinstance(duration, Duration) else Duration(float(duration), unit)
        qs = self._check_qubits(qubits) if qubits else tuple(range(self._num_qubits))
        self._scope().append(Delay(qs, d))
        return self

    # ---- control flow ----------------------------------------------------
    def _make_condition(self, cond: Any) -> Condition:
        if isinstance(cond, Condition):
            return cond
        target, value = cond
        if isinstance(target, str):
            target = self.creg(target)
        if isinstance(target, ClassicalRegister):
            return Condition(tuple(target), int(value), target.name)
        if isinstance(target, (list, tuple)):
            return Condition(tuple(self._check_clbit(c) for c in target), int(value))
        return Condition((self._check_clbit(int(target)),), int(value))

    @contextlib.contextmanager
    def if_test(self, condition: Any):
        """Context manager: instructions in the block run if ``condition`` holds.

        ``condition`` is a :class:`Condition`, ``(clbit, value)``,
        ``(register_or_name, value)`` or ``(list_of_clbits, value)``.
        """
        cond = self._make_condition(condition)
        body: list[Instruction] = []
        self._scopes.append(body)
        try:
            yield body
        finally:
            self._scopes.pop()
        self._scope().append(IfElse(cond, body, None))

    @contextlib.contextmanager
    def else_(self):
        scope = self._scope()
        if not scope or not isinstance(scope[-1], IfElse) or scope[-1].false_body is not None:
            raise CircuitError("else_() must directly follow an if_test block")
        body: list[Instruction] = []
        self._scopes.append(body)
        try:
            yield body
        finally:
            self._scopes.pop()
        scope[-1].false_body = body

    def if_else(self, condition: Any, true_body: "QCircuit | Sequence[Instruction]",
                false_body: "QCircuit | Sequence[Instruction] | None" = None):
        cond = self._make_condition(condition)
        tb = list(true_body.data if isinstance(true_body, QCircuit) else true_body)
        fb = None if false_body is None else list(false_body.data if isinstance(false_body, QCircuit) else false_body)
        self._scope().append(IfElse(cond, tb, fb))
        return self

    # ---- inspection ------------------------------------------------------
    def __len__(self) -> int:
        return len(self.data)

    def __iter__(self) -> Iterator[Instruction]:
        return iter(self.data)

    def iter_ops(self, recursive: bool = True) -> Iterator[Instruction]:
        def walk(seq):
            for ins in seq:
                yield ins
                if recursive and isinstance(ins, IfElse):
                    yield from walk(ins.true_body)
                    if ins.false_body:
                        yield from walk(ins.false_body)

        return walk(self.data)

    @property
    def parameters(self) -> list[Param]:
        vals = []
        for ins in self.iter_ops():
            vals.extend(ins.params_iter() if not isinstance(ins, IfElse) else ())
        if isinstance(self.global_phase, ParamExpr):
            vals.append(self.global_phase)
        return free_params(vals)

    @property
    def num_parameters(self) -> int:
        return len(self.parameters)

    def count_ops(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for ins in self.iter_ops():
            out[ins.name] = out.get(ins.name, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def size(self) -> int:
        return sum(1 for ins in self.iter_ops() if not isinstance(ins, (Barrier, IfElse)))

    def num_nonlocal_gates(self) -> int:
        return sum(1 for ins in self.iter_ops() if isinstance(ins, GateOp) and len(ins.qubits) > 1)

    def depth(self, filter_fn=None) -> int:
        level = [0] * self._num_qubits
        clevel = [0] * max(self._num_clbits, 1)
        for ins in self.data:
            if isinstance(ins, Barrier):
                m = max((level[q] for q in ins.qubits), default=0)
                for q in ins.qubits:
                    level[q] = m
                continue
            if filter_fn is not None and not filter_fn(ins):
                continue
            qs, cs = ins.qubits, ins.clbits
            m = max([level[q] for q in qs] + [clevel[c] for c in cs] + [0]) + 1
            for q in qs:
                level[q] = m
            for c in cs:
                clevel[c] = m
        return max(level + clevel + [0])

    @property
    def is_unitary(self) -> bool:
        return all(isinstance(i, (GateOp, Barrier)) for i in self.iter_ops())

    def has_mid_circuit_measurement(self) -> bool:
        """True if some qubit is acted on after being measured, or there is feed-forward/reset."""
        measured: set[int] = set()
        for ins in self.iter_ops():
            if isinstance(ins, (IfElse, Reset)):
                return True
            if isinstance(ins, Measurement):
                measured.add(ins.qubit)
            elif isinstance(ins, (GateOp, Delay)) and measured & set(ins.qubits):
                return True
        return False

    # ---- transformations ---------------------------------------------------
    def copy(self, name: str | None = None) -> "QCircuit":
        new = QCircuit.__new__(QCircuit)
        new.__dict__.update(self.__dict__)
        new.name = name or self.name
        new.qregs = list(self.qregs)
        new.cregs = list(self.cregs)
        new.data = _copy_ops(self.data)
        new.calibrations = list(self.calibrations)
        new.cal_preamble = list(self.cal_preamble)
        new.metadata = dict(self.metadata)
        new._scopes = []
        return new

    def copy_empty(self) -> "QCircuit":
        new = self.copy()
        new.data = []
        return new

    def bind(self, values: Mapping[Any, Any], strict: bool = False) -> "QCircuit":
        """Substitute parameters (by :class:`Param` or name) with values/expressions."""
        params = {p.name for p in self.parameters}
        if strict:
            missing = params - {k.name if isinstance(k, Param) else k for k in values}
            if missing:
                raise CircuitError(f"unbound parameters {sorted(missing)}")

        def sub(v):
            if isinstance(v, ParamExpr):
                r = v.substitute(values)
                return float(r) if r.is_constant else r
            return v

        def walk(seq):
            out = []
            for ins in seq:
                if isinstance(ins, GateOp):
                    out.append(GateOp(ins.gate, ins.qubits, tuple(sub(p) for p in ins.params), ins.annotations))
                elif isinstance(ins, IfElse):
                    out.append(IfElse(ins.condition, walk(ins.true_body),
                                      None if ins.false_body is None else walk(ins.false_body)))
                else:
                    out.append(ins)
            return out

        new = self.copy()
        new.data = walk(self.data)
        new.global_phase = sub(self.global_phase)
        return new

    assign_parameters = bind

    def inverse(self) -> "QCircuit":
        if not self.is_unitary:
            raise CircuitError("only unitary circuits (gates and barriers) can be inverted")
        new = self.copy_empty()
        new.name = f"{self.name}_dg"
        for ins in reversed(self.data):
            new.data.append(ins.inverse() if isinstance(ins, GateOp) else ins)
        gp = self.global_phase
        new.global_phase = -gp if isinstance(gp, ParamExpr) else -float(gp)
        return new

    def compose(self, other: "QCircuit", qubits: Sequence[int] | None = None,
                clbits: Sequence[int] | None = None, inplace: bool = False) -> "QCircuit":
        qubits = list(range(other.num_qubits)) if qubits is None else list(qubits)
        clbits = list(range(other.num_clbits)) if clbits is None else list(clbits)
        if len(qubits) != other.num_qubits or len(clbits) != other.num_clbits:
            raise CircuitError("qubit/clbit mapping size mismatch in compose")
        target = self if inplace else self.copy()
        qmap = dict(enumerate(qubits))
        cmap = dict(enumerate(clbits))
        for ins in other.data:
            target._scope().append(ins.remap(qmap, cmap))
        gp = target.global_phase
        target.global_phase = gp + other.global_phase if (isinstance(gp, ParamExpr) or isinstance(
            other.global_phase, ParamExpr)) else float(gp) + float(other.global_phase)
        return target

    def remap_qubits(self, mapping: Mapping[int, int], num_qubits: int) -> "QCircuit":
        new = QCircuit(num_qubits, 0, name=self.name)
        for r in self.cregs:
            new.add_creg(r.name, r.size)
        new.data = [ins.remap(mapping) for ins in self.data]
        new.global_phase = self.global_phase
        new.calibrations = list(self.calibrations)
        new.cal_preamble = list(self.cal_preamble)
        new.metadata = dict(self.metadata)
        return new

    def decompose(self, names: Iterable[str] | None = None) -> "QCircuit":
        """Expand one level of gates that have a decomposition (optionally by name)."""
        names = None if names is None else set(names)

        def walk(seq):
            out = []
            for ins in seq:
                if isinstance(ins, GateOp) and (names is None or ins.gate.name in names):
                    dec = ins.gate.decompose(ins.params)
                    if dec is not None:
                        for g, q, ps in dec:
                            out.append(GateOp(g, tuple(ins.qubits[i] for i in q), ps))
                        continue
                if isinstance(ins, IfElse):
                    out.append(IfElse(ins.condition, walk(ins.true_body),
                                      None if ins.false_body is None else walk(ins.false_body)))
                else:
                    out.append(ins)
            return out

        new = self.copy()
        new.data = walk(self.data)
        return new

    # ---- numerics ---------------------------------------------------------
    def to_matrix(self, values: Mapping[Any, Any] | None = None) -> np.ndarray:
        """Dense unitary (qubit 0 most significant); requires a unitary circuit."""
        from .._backend import NumpyBackend
        from .._kernels import apply_diagonal, apply_matrix

        circ = self.bind(values) if values else self
        if not circ.is_unitary:
            raise CircuitError("to_matrix requires a circuit of gates and barriers only")
        if circ.parameters:
            raise CircuitError(f"unbound parameters: {[p.name for p in circ.parameters]}")
        B = NumpyBackend()
        n = circ.num_qubits
        d = 2**n
        st = np.eye(d, dtype=complex).reshape((d,) + (2,) * n)
        for ins in circ.data:
            if not isinstance(ins, GateOp):
                continue
            ps = [float(p) for p in ins.params]
            dg = ins.gate.diagonal(ps, B) if ins.gate.num_qubits else None
            if dg is not None:
                st = apply_diagonal(B, st, dg, ins.qubits, n)
            else:
                st = apply_matrix(B, st, ins.gate.matrix(ps, B), ins.qubits, n)
        u = st.reshape(d, d).T
        return u * np.exp(1j * float(circ.global_phase))

    # ---- equality -------------------------------------------------------------
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QCircuit):
            return NotImplemented
        if (self.num_qubits, self.num_clbits) != (other.num_qubits, other.num_clbits):
            return False
        if [(r.name, r.size) for r in self.qregs] != [(r.name, r.size) for r in other.qregs]:
            return False
        if [(r.name, r.size) for r in self.cregs] != [(r.name, r.size) for r in other.cregs]:
            return False
        if not _param_equal(self.global_phase, other.global_phase):
            return False
        return _ops_equal(self.data, other.data)

    __hash__ = None  # type: ignore[assignment]

    # ---- interchange ------------------------------------------------------------
    def to_openqasm3(self, **kwargs) -> str:
        from .qasm3 import to_openqasm3

        return to_openqasm3(self, **kwargs)

    @classmethod
    def from_openqasm3(cls, source: str) -> "QCircuit":
        from .qasm3 import from_openqasm3

        return from_openqasm3(source)

    def to_dict(self) -> dict:
        from .serialize import circuit_to_dict

        return circuit_to_dict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "QCircuit":
        from .serialize import circuit_from_dict

        return circuit_from_dict(data)

    def add_calibration(self, calibration: Any) -> None:
        self.calibrations.append(calibration)

    # ---- display -------------------------------------------------------------------
    def draw(self, max_width: int = 120) -> str:
        from .drawing import draw_text

        return draw_text(self, max_width=max_width)

    def __str__(self) -> str:
        return self.draw()

    def __repr__(self) -> str:
        return (f"QCircuit(name={self.name!r}, qubits={self.num_qubits}, clbits={self.num_clbits}, "
                f"ops={len(self.data)}, params={self.num_parameters})")


# attach parameter-free shortcuts
def _mk1(name):
    def f(self, q):
        return self.append(name, [q])

    f.__name__ = name
    f.__doc__ = f"Apply ``{name}`` to qubit ``q``."
    return f


def _mk2(name):
    def f(self, a, b):
        return self.append(name, [a, b])

    f.__name__ = name
    f.__doc__ = f"Apply ``{name}`` to qubits ``(a, b)``."
    return f


for _n in _GATE_SHORTCUTS_0:
    setattr(QCircuit, _n, _mk1(_n))
for _n in _GATE_SHORTCUTS_2Q:
    setattr(QCircuit, _n, _mk2(_n))
QCircuit.i = QCircuit.id  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _normalize_param(p: Any) -> Any:
    if isinstance(p, ParamExpr):
        return float(p) if p.is_constant else p
    if isinstance(p, np.ndarray) and p.dtype == object:
        if p.ndim == 0:
            return _normalize_param(p.item())
        raise CircuitError("symbolic gate parameters must be scalars")
    if isinstance(p, (int, float, np.integer, np.floating)):
        return float(p)
    return p  # arrays/tensors for batched numeric execution


def _copy_ops(seq: list[Instruction]) -> list[Instruction]:
    out = []
    for ins in seq:
        if isinstance(ins, IfElse):
            out.append(IfElse(ins.condition, _copy_ops(ins.true_body),
                              None if ins.false_body is None else _copy_ops(ins.false_body)))
        else:
            out.append(_copy.copy(ins))
    return out


def _param_equal(a: Any, b: Any) -> bool:
    if isinstance(a, ParamExpr) or isinstance(b, ParamExpr):
        ea, eb = as_expr(a) if not isinstance(a, ParamExpr) else a, b
        return ea.structurally_equal(eb)
    try:
        return bool(np.all(np.asarray(a) == np.asarray(b)))
    except Exception:  # pragma: no cover
        return a is b


def _ops_equal(xs: Sequence[Instruction], ys: Sequence[Instruction]) -> bool:
    if len(xs) != len(ys):
        return False
    for x, y in zip(xs, ys):
        if type(x) is not type(y):
            return False
        if isinstance(x, GateOp):
            if x.gate.name != y.gate.name or x.qubits != y.qubits or len(x.params) != len(y.params):
                return False
            if isinstance(x.gate, UnitaryGate) and x.gate != y.gate:
                return False
            if not all(_param_equal(a, b) for a, b in zip(x.params, y.params)):
                return False
            if tuple(x.annotations) != tuple(y.annotations):
                return False
        elif isinstance(x, Measurement):
            if (x.qubit, x.clbit) != (y.qubit, y.clbit):
                return False
        elif isinstance(x, Reset):
            if x.qubit != y.qubit:
                return False
        elif isinstance(x, Barrier):
            if x.qubits != y.qubits:
                return False
        elif isinstance(x, Delay):
            if x.qubits != y.qubits or x.duration != y.duration:
                return False
        elif isinstance(x, IfElse):
            if (x.condition.clbits, x.condition.value) != (y.condition.clbits, y.condition.value):
                return False
            if not _ops_equal(x.true_body, y.true_body):
                return False
            if (x.false_body is None) != (y.false_body is None):
                return False
            if x.false_body is not None and not _ops_equal(x.false_body, y.false_body):
                return False
    return True


# keep linters quiet about re-exported names used by submodules
_ = (CompositeGate, PauliExpGate)
