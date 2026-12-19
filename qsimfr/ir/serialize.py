"""JSON-friendly (de)serialization of circuits (used by the studio REST API)."""

from __future__ import annotations

from typing import Any

import numpy as np

from .circuit import (
    Barrier,
    Condition,
    Delay,
    Duration,
    GateOp,
    IfElse,
    Measurement,
    QCircuit,
    Reset,
)
from .gates import ControlledGate, UnitaryGate, get_gate
from .params import Param, ParamExpr

__all__ = ["circuit_to_dict", "circuit_from_dict"]


def _param_out(v: Any, names: dict[Param, str]) -> Any:
    if isinstance(v, ParamExpr):
        def namer(p):
            names.setdefault(p, p.name)
            return f"{{{p.name}}}"
        return {"expr": v.to_qasm(namer)}
    return float(v)


def _ops_out(seq, names):
    out = []
    for ins in seq:
        if isinstance(ins, GateOp):
            d: dict[str, Any] = {"type": "gate", "name": ins.gate.name, "qubits": list(ins.qubits),
                                 "params": [_param_out(p, names) for p in ins.params]}
            if isinstance(ins.gate, UnitaryGate):
                m = ins.gate._const
                d["matrix"] = [[[float(z.real), float(z.imag)] for z in row] for row in m]
            if isinstance(ins.gate, ControlledGate):
                d["base"] = ins.gate.base.name
                d["ctrl_state"] = ins.gate.ctrl_state
            if ins.annotations:
                d["annotations"] = list(ins.annotations)
            out.append(d)
        elif isinstance(ins, Measurement):
            out.append({"type": "measure", "qubit": ins.qubit, "clbit": ins.clbit})
        elif isinstance(ins, Reset):
            out.append({"type": "reset", "qubit": ins.qubit})
        elif isinstance(ins, Barrier):
            out.append({"type": "barrier", "qubits": list(ins.qubits)})
        elif isinstance(ins, Delay):
            out.append({"type": "delay", "qubits": list(ins.qubits), "duration": ins.duration.value,
                        "unit": ins.duration.unit})
        elif isinstance(ins, IfElse):
            out.append({"type": "if_else", "clbits": list(ins.condition.clbits), "value": ins.condition.value,
                        "register": ins.condition.register, "true": _ops_out(ins.true_body, names),
                        "false": None if ins.false_body is None else _ops_out(ins.false_body, names)})
    return out


def circuit_to_dict(qc: QCircuit) -> dict:
    names: dict[Param, str] = {}
    return {
        "name": qc.name,
        "qregs": [[r.name, r.size] for r in qc.qregs],
        "cregs": [[r.name, r.size] for r in qc.cregs],
        "ops": _ops_out(qc.data, names),
        "global_phase": _param_out(qc.global_phase, names),
    }


def _param_in(v: Any, env: dict[str, Param]) -> Any:
    if isinstance(v, dict):
        text = v["expr"]
        import re

        from .qasm3.parser import parse_expression

        mapping: dict[str, str] = {}

        def repl(m):
            name = m.group(1)
            ident = mapping.setdefault(name, f"__p{len(mapping)}")
            return ident

        text = re.sub(r"\{([^}]*)\}", repl, text)
        local = {}
        for name, ident in mapping.items():
            local[ident] = env.setdefault(name, Param(name))
        return parse_expression(text, local)
    if isinstance(v, str):
        return env.setdefault(v, Param(v))
    return float(v)


def _ops_in(seq, env):
    out = []
    for d in seq:
        t = d["type"]
        if t == "gate":
            if "matrix" in d:
                m = np.array([[complex(a, b) for a, b in row] for row in d["matrix"]])
                gate = UnitaryGate(m, label=None if d["name"] == "unitary" else d["name"])
            elif "base" in d:
                gate = ControlledGate(get_gate(d["base"]), len(d["ctrl_state"]), d["ctrl_state"])
            else:
                gate = get_gate(d["name"])
            out.append(GateOp(gate, tuple(d["qubits"]), tuple(_param_in(p, env) for p in d.get("params", [])),
                              tuple(d.get("annotations", ()))))
        elif t == "measure":
            out.append(Measurement(d["qubit"], d["clbit"]))
        elif t == "reset":
            out.append(Reset(d["qubit"]))
        elif t == "barrier":
            out.append(Barrier(tuple(d["qubits"])))
        elif t == "delay":
            out.append(Delay(tuple(d["qubits"]), Duration(d["duration"], d.get("unit", "ns"))))
        elif t == "if_else":
            out.append(IfElse(Condition(tuple(d["clbits"]), int(d["value"]), d.get("register")),
                              _ops_in(d["true"], env), None if d.get("false") is None else _ops_in(d["false"], env)))
        else:
            raise ValueError(f"unknown op type {t}")
    return out


def circuit_from_dict(data: dict, params: dict[str, Param] | None = None) -> QCircuit:
    qc = QCircuit(0, 0, name=data.get("name", "circuit"))
    for name, size in data.get("qregs", []):
        qc.add_qreg(name, size)
    for name, size in data.get("cregs", []):
        qc.add_creg(name, size)
    env: dict[str, Param] = dict(params or {})
    ops = _ops_in(data.get("ops", []), env)
    for op in ops:
        qc.append(op)
    gp = data.get("global_phase", 0.0)
    qc.global_phase = _param_in(gp, env) if gp else 0.0
    return qc
