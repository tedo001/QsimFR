"""OpenQASM 3 emitter for :class:`QCircuit`.

Design goals: the output is valid OpenQASM 3 using only ``stdgates.inc`` plus
``gate`` definitions it writes itself, and :func:`from_openqasm3` reproduces
the original IR exactly (gate names, symbolic parameters, registers, control
flow, annotations, pulse calibrations).  Extra information needed for that is
carried in standard OpenQASM annotations (``@qsimfr.*``).
"""

from __future__ import annotations

import base64
import re
from typing import Any

import numpy as np

from ..circuit import (
    Barrier,
    Condition,
    Delay,
    GateOp,
    IfElse,
    Instruction,
    Measurement,
    QCircuit,
    Reset,
)
from ..gates import (
    STD_GATE_NAMES,
    CompositeGate,
    ControlledGate,
    InverseGate,
    PowerGate,
    QGate,
    UnitaryGate,
)
from ..params import Param, ParamExpr, _fmt_number

__all__ = ["to_openqasm3"]

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RESERVED = {"pi", "tau", "euler", "measure", "reset", "barrier", "delay", "gate", "if", "else", "for",
             "in", "input", "output", "qubit", "bit", "int", "uint", "float", "angle", "bool", "const",
             "U", "gphase", "ctrl", "negctrl", "inv", "pow", "cal", "defcal", "box", "true", "false"}


class _Namer:
    def __init__(self):
        self.names: dict[Param, str] = {}
        self.used: set[str] = set()

    def __call__(self, p: Param) -> str:
        if p in self.names:
            return self.names[p]
        base = p.name if _IDENT.match(p.name) else re.sub(r"\W+", "_", p.name).strip("_") or "p"
        if not _IDENT.match(base):
            base = "p_" + base
        name = base
        k = 1
        while name in self.used or name in _RESERVED or name in STD_GATE_NAMES:
            name = f"{base}_{k}"
            k += 1
        self.used.add(name)
        self.names[p] = name
        return name


def _fmt(v: Any, namer: _Namer) -> str:
    if isinstance(v, ParamExpr):
        return v.to_qasm(namer)
    if hasattr(v, "shape") and np.ndim(v) > 0:
        raise ValueError("cannot emit batched (array-valued) gate parameters; bind scalars first")
    return _fmt_number(float(v))


def _base_gates(g: QGate):
    if isinstance(g, (ControlledGate, InverseGate, PowerGate)):
        yield from _base_gates(g.base)
    else:
        yield g


def _call_name(g: QGate, defs: dict[QGate, str]) -> str:
    if isinstance(g, ControlledGate):
        return g.name[: g.name.rfind("@") + 1] + " " + _call_name(g.base, defs)
    if isinstance(g, InverseGate):
        return "inv @ " + _call_name(g.base, defs)
    if isinstance(g, PowerGate):
        return g.name[: g.name.find("@") + 1] + " " + _call_name(g.base, defs)
    return defs.get(g, g.name)


def to_openqasm3(circuit: QCircuit, *, physical: bool | None = None, include_header: bool = True,
                 indent: str = "  ") -> str:
    """Serialize ``circuit`` to an OpenQASM 3 program string."""
    physical = bool(circuit.metadata.get("physical")) if physical is None else physical
    namer = _Namer()
    lines: list[str] = []
    if include_header:
        lines += ["OPENQASM 3.0;", 'include "stdgates.inc";']

    # ---- pulse preamble and calibrations ------------------------------------------
    if circuit.calibrations or circuit.cal_preamble:
        lines.append(f'defcalgrammar "{circuit.metadata.get("defcalgrammar", "openpulse")}";')
        for raw in circuit.cal_preamble:
            body = "\n".join(indent + ln.strip() for ln in raw.strip().splitlines())
            lines.append("cal {\n" + body + "\n}")
        for cal in circuit.calibrations:
            lines.append(cal.to_defcal() if hasattr(cal, "to_defcal") else str(cal))

    # ---- parameters --------------------------------------------------------------------
    for p in circuit.parameters:
        ident = namer(p)
        if ident != p.name:
            lines.append(f'@qsimfr.param_name "{p.name}"')
        lines.append(f"input float[64] {ident};")

    # ---- gate definitions ----------------------------------------------------------------
    defs: dict[QGate, str] = {}
    def_lines: list[str] = []
    counter = [0]

    def define(g: QGate):
        if g in defs or g.std:
            return
        if isinstance(g, UnitaryGate):
            counter[0] += 1
            name = f"{(g.label or 'unitary')}_{counter[0]}"
            name = re.sub(r"\W+", "_", name)
        else:
            name = g.name
        formals = [Param(n) for n in g.param_names]
        fnames = [n if _IDENT.match(n) and n not in _RESERVED else f"a{i}" for i, n in enumerate(g.param_names)]
        fnamer = {f: fn for f, fn in zip(formals, fnames)}
        qnames = [f"q{i}" for i in range(g.num_qubits)]
        if isinstance(g, UnitaryGate):
            from ..transpiler.synthesis import synthesize_unitary

            body = synthesize_unitary(g._const)
        elif isinstance(g, CompositeGate):
            body = g._bind(tuple(formals))
        else:
            body = g.decompose(tuple(formals))
            if body is None:
                raise ValueError(f"gate {g.name} has no decomposition and cannot be emitted")
        for sub, _, _ in body:
            for b in _base_gates(sub):
                define(b)
        defs[g] = name
        out = []
        if isinstance(g, UnitaryGate):
            payload = base64.b64encode(np.ascontiguousarray(g._const, dtype=np.complex128).tobytes()).decode()
            out.append(f"@qsimfr.unitary {payload}" + (f" {g.label}" if g.label else ""))
        ps = f"({', '.join(fnames)})" if fnames else ""
        out.append(f"gate {name}{ps} {', '.join(qnames)} {{")
        for sub, qs, sps in body:
            args = ", ".join(qnames[q] for q in qs)
            pstr = ""
            if sps:
                pstr = "(" + ", ".join(
                    v.to_qasm(lambda prm: fnamer.get(prm, prm.name)) if isinstance(v, ParamExpr)
                    else _fmt_number(float(v)) for v in sps) + ")"
            if sub.name == "gphase":
                out.append(f"{indent}gphase{pstr};")
            else:
                out.append(f"{indent}{_call_name(sub, defs)}{pstr} {args};")
        out.append("}")
        def_lines.extend(out)

    for ins in circuit.iter_ops():
        if isinstance(ins, GateOp):
            for b in _base_gates(ins.gate):
                define(b)
    lines += def_lines

    # ---- registers --------------------------------------------------------------------------
    qname: list[str] = []
    if physical:
        qname = [f"${i}" for i in range(circuit.num_qubits)]
    else:
        scalar_q = set(circuit.metadata.get("scalar_qubits", []))
        for r in circuit.qregs:
            if r.name in scalar_q and r.size == 1:
                lines.append(f"qubit {r.name};")
                qname.append(r.name)
            else:
                lines.append(f"qubit[{r.size}] {r.name};")
                qname.extend(f"{r.name}[{i}]" for i in range(r.size))
    cname: list[str] = []
    scalar_c = set(circuit.metadata.get("scalar_bits", []))
    for r in circuit.cregs:
        if r.name in scalar_c and r.size == 1:
            lines.append(f"bit {r.name};")
            cname.append(r.name)
        else:
            lines.append(f"bit[{r.size}] {r.name};")
            cname.extend(f"{r.name}[{i}]" for i in range(r.size))
    regs_by_bits = {tuple(r): r.name for r in circuit.cregs}

    gp = circuit.global_phase
    if isinstance(gp, ParamExpr) or float(gp) != 0.0:
        lines.append(f"gphase({_fmt(gp, namer)});")

    # ---- body ----------------------------------------------------------------------------------
    def cond_str(c: Condition) -> str:
        reg = regs_by_bits.get(tuple(c.clbits))
        if reg is not None and (c.register == reg or len(c.clbits) > 1):
            return f"{reg} == {c.value}"
        if len(c.clbits) == 1:
            return f"{cname[c.clbits[0]]} == {c.value & 1}"
        return " && ".join(f"{cname[b]} == {(c.value >> i) & 1}" for i, b in enumerate(c.clbits))

    def emit(seq: list[Instruction], depth: int):
        pad = indent * depth
        for ins in seq:
            if isinstance(ins, GateOp):
                for ann in ins.annotations:
                    lines.append(f"{pad}@{ann}")
                if ins.gate.name == "gphase":
                    lines.append(f"{pad}gphase({_fmt(ins.params[0], namer)});")
                    continue
                ps = f"({', '.join(_fmt(p, namer) for p in ins.params)})" if ins.params else ""
                args = ", ".join(qname[q] for q in ins.qubits)
                lines.append(f"{pad}{_call_name(ins.gate, defs)}{ps} {args};")
            elif isinstance(ins, Measurement):
                lines.append(f"{pad}{cname[ins.clbit]} = measure {qname[ins.qubit]};")
            elif isinstance(ins, Reset):
                lines.append(f"{pad}reset {qname[ins.qubit]};")
            elif isinstance(ins, Barrier):
                lines.append(f"{pad}barrier {', '.join(qname[q] for q in ins.qubits)};")
            elif isinstance(ins, Delay):
                lines.append(f"{pad}delay[{ins.duration}] {', '.join(qname[q] for q in ins.qubits)};")
            elif isinstance(ins, IfElse):
                lines.append(f"{pad}if ({cond_str(ins.condition)}) {{")
                emit(ins.true_body, depth + 1)
                if ins.false_body is not None:
                    lines.append(f"{pad}}} else {{")
                    emit(ins.false_body, depth + 1)
                lines.append(f"{pad}}}")
            else:  # pragma: no cover - future instruction kinds
                raise ValueError(f"cannot emit instruction {ins!r}")

    emit(circuit.data, 0)
    return "\n".join(lines) + "\n"
