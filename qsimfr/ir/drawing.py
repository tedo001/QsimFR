"""Plain-text circuit drawings."""

from __future__ import annotations

from .circuit import Barrier, Delay, GateOp, IfElse, Measurement, QCircuit, Reset, _pstr
from .gates import ControlledGate

__all__ = ["draw_text"]

_SYMBOL_GATES = {"cx": ("●", "⊕"), "cz": ("●", "●"), "swap": ("x", "x"), "cy": ("●", "Y"), "ch": ("●", "H")}


def _label(op: GateOp) -> str:
    name = op.gate.name
    base = op.gate.base.name if isinstance(op.gate, ControlledGate) else name
    if base.startswith("pauliexp_"):
        base = "exp" + base[len("pauliexp_"):]
    ps = f"({','.join(_pstr(p) for p in op.params)})" if op.params else ""
    return f"{base.upper() if len(base) <= 2 else base}{ps}"


def _cells(ins) -> dict[int, str]:
    if isinstance(ins, GateOp):
        g = ins.gate
        if g.name in _SYMBOL_GATES:
            a, b = _SYMBOL_GATES[g.name]
            return {ins.qubits[0]: a, ins.qubits[1]: b}
        if g.name == "ccx":
            return {ins.qubits[0]: "●", ins.qubits[1]: "●", ins.qubits[2]: "⊕"}
        if isinstance(g, ControlledGate):
            cells = {q: ("●" if s == "1" else "○") for q, s in zip(ins.qubits, g.ctrl_state)}
            lab = _label(ins)
            for q in ins.qubits[g.num_ctrl:]:
                cells[q] = lab
            return cells
        lab = _label(ins)
        return {q: lab for q in ins.qubits}
    if isinstance(ins, Measurement):
        return {ins.qubit: f"M→{ins.clbit}"}
    if isinstance(ins, Reset):
        return {ins.qubit: "|0⟩"}
    if isinstance(ins, Barrier):
        return {q: "░" for q in ins.qubits}
    if isinstance(ins, Delay):
        return {q: f"delay({ins.duration})" for q in ins.qubits}
    if isinstance(ins, IfElse):
        tag = f"if c{list(ins.condition.clbits)}=={ins.condition.value}"
        return {q: tag for q in ins.qubits} or {}
    return {}


def draw_text(circuit: QCircuit, max_width: int = 120) -> str:
    n = circuit.num_qubits
    if n == 0:
        return "<empty circuit>"
    layers: list[list] = []
    level = [0] * n
    for ins in circuit.data:
        cells = _cells(ins)
        if not cells:
            continue
        lo, hi = min(cells), max(cells)
        span = range(lo, hi + 1)
        L = max(level[q] for q in span)
        if L == len(layers):
            layers.append([])
        layers[L].append((cells, lo, hi))
        for q in span:
            level[q] = L + 1
    names = [f"q{q}: " for q in range(n)]
    pad = max(len(s) for s in names)
    rows = [s.rjust(pad) for s in names]
    for layer in layers:
        width = max(len(c) for cells, _, _ in layer for c in cells.values()) + 2
        col = ["─" * width for _ in range(n)]
        for cells, lo, hi in layer:
            for q in range(lo, hi + 1):
                if q in cells:
                    col[q] = cells[q].center(width, "─")
                else:
                    col[q] = "│".center(width, "─")
        for q in range(n):
            rows[q] += col[q]
    out = []
    for chunk_start in range(0, max(len(r) for r in rows), max_width):
        for r in rows:
            out.append(r[chunk_start:chunk_start + max_width])
        out.append("")
    return "\n".join(out).rstrip() + "\n"
