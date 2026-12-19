"""Recursive-descent OpenQASM 3 parser producing :class:`QCircuit` IR."""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from ..circuit import (
    Barrier,
    ClassicalRegister,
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
from ..gates import (
    CompositeGate,
    ControlledGate,
    InverseGate,
    PowerGate,
    QGate,
    UnitaryGate,
    get_gate,
)
from ..params import Param, ParamExpr, _add, _div, _func, _mul, _neg, _pow, arctan2, as_expr
from ..pulse import Calibration, parse_frames, parse_schedule
from .lexer import QASM3ParseError, Token, tokenize

__all__ = ["from_openqasm3", "parse_expression", "QASM3ParseError"]

_CONSTS = {"pi": math.pi, "π": math.pi, "tau": 2 * math.pi, "τ": 2 * math.pi, "euler": math.e, "ℇ": math.e}
_FUNCS = {"sin", "cos", "tan", "exp", "log", "ln", "sqrt", "arcsin", "arccos", "arctan"}
_TYPES = {"float", "int", "uint", "angle", "bool", "complex", "duration", "stretch"}


@dataclass
class _Ctx:
    circuit: QCircuit
    env: dict[str, Any] = field(default_factory=dict)  # classical names -> values / ParamExpr
    qmap: dict[str, tuple[int, int]] = field(default_factory=dict)  # reg -> (start, size)
    cmap: dict[str, tuple[int, int]] = field(default_factory=dict)
    gates: dict[str, QGate] = field(default_factory=dict)
    physical: bool = False
    pending_annotations: list[str] = field(default_factory=list)


class _Parser:
    def __init__(self, src: str):
        self.src = src
        self.toks = tokenize(src)
        self.i = 0
        self.stmt_line: int | None = None

    # -- token helpers --------------------------------------------------------
    @property
    def tok(self) -> Token:
        return self.toks[self.i]

    def peek(self, k: int = 1) -> Token:
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def advance(self) -> Token:
        t = self.toks[self.i]
        self.i += 1
        return t

    def at(self, kind: str, value: str | None = None) -> bool:
        t = self.tok
        return t.kind == kind and (value is None or t.value == value)

    def at_op(self, value: str) -> bool:
        return self.at("OP", value)

    def accept(self, kind: str, value: str | None = None) -> Token | None:
        if self.at(kind, value):
            return self.advance()
        return None

    def expect(self, kind: str, value: str | None = None) -> Token:
        if not self.at(kind, value):
            want = value or kind
            raise QASM3ParseError(f"line {self.tok.line}: expected {want!r}, found {self.tok.value!r}")
        return self.advance()

    def error(self, msg: str) -> QASM3ParseError:
        line = self.stmt_line if self.stmt_line is not None else self.tok.line
        return QASM3ParseError(f"line {line}: {msg}")

    # -- expressions -------------------------------------------------------------
    def expr(self, env: dict[str, Any]) -> Any:
        return self._or(env)

    def _or(self, env):
        left = self._and(env)
        while self.accept("OP", "||"):
            right = self._and(env)
            left = bool(left) or bool(right)
        return left

    def _and(self, env):
        left = self._cmp(env)
        while self.accept("OP", "&&"):
            right = self._cmp(env)
            left = bool(left) and bool(right)
        return left

    def _cmp(self, env):
        left = self._add(env)
        for op in ("==", "!=", "<=", ">=", "<", ">"):
            if self.accept("OP", op):
                right = self._add(env)
                a, b = float(left), float(right)
                return {"==": a == b, "!=": a != b, "<=": a <= b, ">=": a >= b, "<": a < b, ">": a > b}[op]
        return left

    def _add(self, env):
        left = self._mul(env)
        while self.at_op("+") or self.at_op("-"):
            op = self.advance().value
            right = self._mul(env)
            left = _arith(op, left, right)
        return left

    def _mul(self, env):
        left = self._unary(env)
        while self.at_op("*") or self.at_op("/") or self.at_op("%"):
            op = self.advance().value
            right = self._unary(env)
            left = _arith(op, left, right)
        return left

    def _unary(self, env):
        if self.accept("OP", "-"):
            v = self._unary(env)
            return _arith("neg", v, None)
        if self.accept("OP", "+"):
            return self._unary(env)
        if self.accept("OP", "!"):
            return not bool(self._unary(env))
        return self._pow(env)

    def _pow(self, env):
        base = self._primary(env)
        if self.accept("OP", "**"):
            exp = self._unary(env)  # right associative
            return _arith("**", base, exp)
        return base

    def _primary(self, env):
        t = self.tok
        if t.kind in ("INT", "FLOAT"):
            self.advance()
            return float(t.value) if t.kind == "FLOAT" else int(t.value)
        if t.kind == "IMAG":
            self.advance()
            return complex(0, float(t.value))
        if t.kind == "DURATION":
            self.advance()
            return _duration(t.value)
        if self.accept("OP", "("):
            v = self.expr(env)
            self.expect("OP", ")")
            return v
        if t.kind == "ID":
            name = t.value
            self.advance()
            if name in ("true", "false"):
                return name == "true"
            if self.at_op("(") and (name in _FUNCS or name in ("arctan2", "pow", "mod")):
                self.advance()
                args = [self.expr(env)]
                while self.accept("OP", ","):
                    args.append(self.expr(env))
                self.expect("OP", ")")
                return _call(name, args)
            if name in env:
                val = env[name]
                if self.at_op("["):
                    self.advance()
                    idx = int(self.expr(env))
                    self.expect("OP", "]")
                    return val[idx]
                return val
            if name in _CONSTS:
                return _CONSTS[name]
            raise QASM3ParseError(f"line {t.line}: unknown identifier {name!r}")
        raise QASM3ParseError(f"line {t.line}: unexpected token {t.value!r} in expression")

    # -- program ---------------------------------------------------------------------
    def parse(self) -> QCircuit:
        qc = QCircuit(0, 0, name="circuit")
        ctx = _Ctx(qc)
        ctx.env = {}
        if self.accept("ID", "OPENQASM"):
            v = self.advance()
            if not v.value.startswith("3") and v.value not in ("3", "3.0"):
                raise QASM3ParseError(f"unsupported OpenQASM version {v.value}")
            self.expect("OP", ";")
        body: list[Instruction] = []
        while not self.at("EOF"):
            self.statement(ctx, body, ctx.env)
        qc.data = body
        if ctx.physical:
            qc.metadata["physical"] = True
        return qc

    def block(self, ctx: _Ctx, env: dict) -> list[Instruction]:
        out: list[Instruction] = []
        if self.accept("OP", "{"):
            while not self.accept("OP", "}"):
                if self.at("EOF"):
                    raise self.error("unterminated block")
                self.statement(ctx, out, env)
        else:
            self.statement(ctx, out, env)
        return out

    def statement(self, ctx: _Ctx, out: list[Instruction], env: dict) -> None:
        t = self.tok
        self.stmt_line = t.line
        if t.kind == "ANNOTATION":
            self.advance()
            ctx.pending_annotations.append(t.value)
            return
        if t.kind == "PRAGMA":
            self.advance()
            ctx.circuit.metadata.setdefault("pragmas", []).append(t.value)
            return
        if t.kind == "OP" and t.value == ";":
            self.advance()
            return
        if t.kind == "OP" and t.value == "{":
            out.extend(self.block(ctx, env))
            return
        if t.kind != "ID":
            raise self.error(f"unexpected token {t.value!r}")
        kw = t.value
        handler: Callable | None = getattr(self, f"st_{kw}", None)
        if handler is not None and kw not in ctx.gates:
            handler(ctx, out, env)
            return
        if kw in _TYPES or kw == "const":
            self.st_classical(ctx, out, env)
            return
        if kw in ctx.cmap and (self.peek().value in ("=", "[")) and self._is_measure_assign():
            self.st_measure_assign(ctx, out, env)
            return
        if kw in env and self.peek().value in ("=", "+=", "-=", "*=", "/="):
            self.st_assign(ctx, out, env)
            return
        self.gate_call(ctx, out, env)

    def _is_measure_assign(self) -> bool:
        j = self.i + 1
        depth = 0
        while j < len(self.toks):
            tk = self.toks[j]
            if tk.value == "[":
                depth += 1
            elif tk.value == "]":
                depth -= 1
            elif tk.value == "=" and depth == 0:
                return self.toks[j + 1].value == "measure"
            elif tk.value == ";":
                return False
            j += 1
        return False

    # -- declarations ---------------------------------------------------------------
    def st_include(self, ctx, out, env):
        self.advance()
        self.expect("STRING")
        self.expect("OP", ";")

    def st_defcalgrammar(self, ctx, out, env):
        self.advance()
        g = self.expect("STRING").value
        self.expect("OP", ";")
        ctx.circuit.metadata["defcalgrammar"] = g

    def _declare_q(self, ctx, name, size):
        if ctx.physical:
            raise self.error("cannot mix virtual and physical qubits")
        reg = ctx.circuit.add_qreg(name, size)
        ctx.qmap[name] = (reg.start, size)

    def _declare_c(self, ctx, name, size):
        reg = ctx.circuit.add_creg(name, size)
        ctx.cmap[name] = (reg.start, size)
        return reg

    def st_qubit(self, ctx, out, env):
        self.advance()
        size = 1
        scalar = True
        if self.accept("OP", "["):
            size = int(self.expr(env))
            self.expect("OP", "]")
            scalar = False
        name = self.expect("ID").value
        self.expect("OP", ";")
        self._declare_q(ctx, name, size)
        if scalar:
            ctx.circuit.metadata.setdefault("scalar_qubits", []).append(name)

    def st_qreg(self, ctx, out, env):
        self.advance()
        name = self.expect("ID").value
        size = 1
        if self.accept("OP", "["):
            size = int(self.expr(env))
            self.expect("OP", "]")
        self.expect("OP", ";")
        self._declare_q(ctx, name, size)

    def st_bit(self, ctx, out, env):
        self.advance()
        size, scalar = 1, True
        if self.accept("OP", "["):
            size = int(self.expr(env))
            self.expect("OP", "]")
            scalar = False
        name = self.expect("ID").value
        reg = self._declare_c(ctx, name, size)
        if scalar:
            ctx.circuit.metadata.setdefault("scalar_bits", []).append(name)
        if self.accept("OP", "="):
            self.expect("ID", "measure")
            qs = self.qarg(ctx, env)
            if len(qs) != size:
                raise self.error("measure size mismatch")
            for q, c in zip(qs, reg):
                out.append(Measurement(q, c))
        self.expect("OP", ";")

    def st_creg(self, ctx, out, env):
        self.advance()
        name = self.expect("ID").value
        size = 1
        if self.accept("OP", "["):
            size = int(self.expr(env))
            self.expect("OP", "]")
        self.expect("OP", ";")
        self._declare_c(ctx, name, size)

    def _skip_type(self, env):
        tname = self.expect("ID").value
        if self.accept("OP", "["):
            self.expr(env)
            self.expect("OP", "]")
        return tname

    def st_input(self, ctx, out, env):
        self.advance()
        self._skip_type(env)
        name = self.expect("ID").value
        self.expect("OP", ";")
        label = name
        keep = []
        for ann in ctx.pending_annotations:
            if ann.startswith("qsimfr.param_name"):
                label = ann.split(None, 1)[1].strip().strip('"')
            else:
                keep.append(ann)
        ctx.pending_annotations = keep
        env[name] = Param(label)

    def st_output(self, ctx, out, env):
        self.advance()
        self._skip_type(env)
        self.expect("ID")
        self.expect("OP", ";")

    def st_classical(self, ctx, out, env):
        if self.accept("ID", "const"):
            pass
        self._skip_type(env)
        name = self.expect("ID").value
        val: Any = 0.0
        if self.accept("OP", "="):
            val = self.expr(env)
        self.expect("OP", ";")
        env[name] = val

    def st_assign(self, ctx, out, env):
        name = self.advance().value
        op = self.advance().value
        val = self.expr(env)
        self.expect("OP", ";")
        if op == "=":
            env[name] = val
        else:
            env[name] = _arith(op[0], env[name], val)

    # -- gates ---------------------------------------------------------------------------
    def st_gate(self, ctx, out, env):
        self.advance()
        name = self.expect("ID").value
        formals: list[str] = []
        if self.accept("OP", "("):
            if not self.at_op(")"):
                formals.append(self.expect("ID").value)
                while self.accept("OP", ","):
                    formals.append(self.expect("ID").value)
            self.expect("OP", ")")
        qformals = [self.expect("ID").value]
        while self.accept("OP", ","):
            qformals.append(self.expect("ID").value)
        anns, ctx.pending_annotations = ctx.pending_annotations, []
        fparams = [Param(f) for f in formals]
        local_env = dict(env)
        local_env.update(zip(formals, fparams))
        qlocal = {q: i for i, q in enumerate(qformals)}
        body = self._gate_body(ctx, local_env, qlocal)
        unitary_data = next((a for a in anns if a.startswith("qsimfr.unitary")), None)
        if unitary_data is not None:
            parts = unitary_data.split()
            raw = base64.b64decode(parts[1])
            k = len(qformals)
            m = np.frombuffer(raw, dtype=np.complex128).reshape(2**k, 2**k)
            label = parts[2] if len(parts) > 2 else None
            ctx.gates[name] = UnitaryGate(m, label=label, check=False)
            return
        try:
            known = get_gate(name)
        except KeyError:
            known = None
        if known is not None and known.num_qubits == len(qformals) and known.num_params == len(formals):
            ctx.gates[name] = known  # definition of a library gate: keep it lossless
            return
        ctx.gates[name] = CompositeGate(name, len(qformals), fparams, body)

    def _gate_body(self, ctx, env, qlocal):
        body = []
        self.expect("OP", "{")
        while not self.accept("OP", "}"):
            if self.at("ID", "gphase"):
                self.advance()
                self.expect("OP", "(")
                v = self.expr(env)
                self.expect("OP", ")")
                self.expect("OP", ";")
                body.append((get_gate("gphase"), (), (v,)))
                continue
            if self.at("ID", "barrier"):
                while not self.accept("OP", ";"):
                    self.advance()
                continue
            gate, params, args = self._gate_call_parts(ctx, env, local_qubits=qlocal)
            for qs in _broadcast(args):
                body.append((gate, tuple(qs), tuple(params)))
        return body

    def _modifiers(self, env):
        mods = []
        while self.at("ID") and self.tok.value in ("inv", "ctrl", "negctrl", "pow") and (
            self.peek().value in ("@", "(")):
            m = self.advance().value
            arg = None
            if self.accept("OP", "("):
                arg = self.expr(env)
                self.expect("OP", ")")
            self.expect("OP", "@")
            mods.append((m, arg))
        return mods

    def _resolve_gate(self, ctx, name: str) -> QGate:
        if name in ctx.gates:
            return ctx.gates[name]
        try:
            return get_gate(name)
        except KeyError:
            raise self.error(f"unknown gate {name!r}") from None

    def _gate_call_parts(self, ctx, env, local_qubits=None):
        mods = self._modifiers(env)
        name = self.expect("ID").value
        gate = self._resolve_gate(ctx, name)
        params: list[Any] = []
        if self.accept("OP", "("):
            if not self.at_op(")"):
                params.append(self.expr(env))
                while self.accept("OP", ","):
                    params.append(self.expr(env))
            self.expect("OP", ")")
        for m, arg in reversed(mods):
            if m == "inv":
                gate = InverseGate(gate) if not isinstance(gate, InverseGate) else gate.base
            elif m == "pow":
                gate = PowerGate(gate, float(arg))
            else:
                n = 1 if arg is None else int(arg)
                bit = "1" if m == "ctrl" else "0"
                if isinstance(gate, ControlledGate):
                    gate = ControlledGate(gate.base, gate.num_ctrl + n, bit * n + gate.ctrl_state)
                else:
                    gate = ControlledGate(gate, n, bit * n)
        args = []
        if local_qubits is not None:
            args.append([local_qubits[self.expect("ID").value]])
            while self.accept("OP", ","):
                args.append([local_qubits[self.expect("ID").value]])
        else:
            args.append(self.qarg(ctx, env))
            while self.accept("OP", ","):
                args.append(self.qarg(ctx, env))
        self.expect("OP", ";")
        if len(args) != gate.num_qubits:
            raise self.error(f"gate {gate.name} expects {gate.num_qubits} qubit args, got {len(args)}")
        if len(params) != gate.num_params:
            raise self.error(f"gate {gate.name} expects {gate.num_params} params, got {len(params)}")
        return gate, [_to_param(p) for p in params], args

    def gate_call(self, ctx, out, env):
        gate, params, args = self._gate_call_parts(ctx, env)
        anns, ctx.pending_annotations = tuple(ctx.pending_annotations), []
        for qs in _broadcast(args):
            out.append(GateOp(gate, tuple(qs), tuple(params), anns))

    def st_gphase(self, ctx, out, env):
        self.advance()
        self.expect("OP", "(")
        v = self.expr(env)
        self.expect("OP", ")")
        self.expect("OP", ";")
        out.append(GateOp(get_gate("gphase"), (), (_to_param(v),)))

    def st_U(self, ctx, out, env):
        self.gate_call(ctx, out, env)

    # -- operands --------------------------------------------------------------------------
    def qarg(self, ctx, env) -> list[int]:
        if self.at("HWQUBIT"):
            idx = int(self.advance().value)
            if ctx.qmap:
                raise self.error("cannot mix virtual and physical qubits")
            ctx.physical = True
            qc = ctx.circuit
            if idx >= qc.num_qubits:
                if qc.qregs:
                    # grow the single physical register
                    old = qc.qregs[0]
                    qc.qregs = [type(old)("q", idx + 1, 0)]
                    qc._num_qubits = idx + 1
                else:
                    qc.add_qreg("q", idx + 1)
            return [idx]
        name = self.expect("ID").value
        if name not in ctx.qmap:
            raise self.error(f"unknown qubit register {name!r}")
        start, size = ctx.qmap[name]
        return self._index(start, size, env)

    def carg(self, ctx, env) -> list[int]:
        name = self.expect("ID").value
        if name not in ctx.cmap:
            raise self.error(f"unknown classical register {name!r}")
        start, size = ctx.cmap[name]
        return self._index(start, size, env)

    def _index(self, start, size, env) -> list[int]:
        if not self.accept("OP", "["):
            return list(range(start, start + size))
        if self.accept("OP", "{"):
            idxs = [int(self.expr(env))]
            while self.accept("OP", ","):
                idxs.append(int(self.expr(env)))
            self.expect("OP", "}")
            self.expect("OP", "]")
            return [start + (i % size) for i in idxs]
        a = int(self.expr(env))
        if self.accept("OP", ":"):
            b = int(self.expr(env))
            step = 1
            if self.accept("OP", ":"):
                step, b = b, int(self.expr(env))
            self.expect("OP", "]")
            return [start + i for i in range(a, b + (1 if step > 0 else -1), step)]
        self.expect("OP", "]")
        if not -size <= a < size:
            raise self.error(f"index {a} out of range")
        return [start + (a % size)]

    # -- non-unitary ---------------------------------------------------------------------
    def st_measure(self, ctx, out, env):
        self.advance()
        qs = self.qarg(ctx, env)
        if self.accept("OP", "->"):
            cs = self.carg(ctx, env)
        else:
            raise self.error("bare 'measure' without a target is not supported")
        self.expect("OP", ";")
        if len(qs) != len(cs):
            raise self.error("measure size mismatch")
        out.extend(Measurement(q, c) for q, c in zip(qs, cs))

    def st_measure_assign(self, ctx, out, env):
        cs = self.carg(ctx, env)
        self.expect("OP", "=")
        self.expect("ID", "measure")
        qs = self.qarg(ctx, env)
        self.expect("OP", ";")
        if len(qs) != len(cs):
            raise self.error("measure size mismatch")
        out.extend(Measurement(q, c) for q, c in zip(qs, cs))

    def st_reset(self, ctx, out, env):
        self.advance()
        qs = self.qarg(ctx, env)
        self.expect("OP", ";")
        out.extend(Reset(q) for q in qs)

    def st_barrier(self, ctx, out, env):
        self.advance()
        qs: list[int] = []
        if not self.at_op(";"):
            qs.extend(self.qarg(ctx, env))
            while self.accept("OP", ","):
                qs.extend(self.qarg(ctx, env))
        else:
            qs = list(range(ctx.circuit.num_qubits))
        self.expect("OP", ";")
        out.append(Barrier(tuple(qs)))

    def st_delay(self, ctx, out, env):
        self.advance()
        self.expect("OP", "[")
        d = self.expr(env)
        self.expect("OP", "]")
        qs: list[int] = []
        if not self.at_op(";"):
            qs.extend(self.qarg(ctx, env))
            while self.accept("OP", ","):
                qs.extend(self.qarg(ctx, env))
        else:
            qs = list(range(ctx.circuit.num_qubits))
        self.expect("OP", ";")
        if not isinstance(d, Duration):
            raise self.error("delay requires a duration literal")
        out.append(Delay(tuple(qs), d))

    def st_box(self, ctx, out, env):
        self.advance()
        if self.accept("OP", "["):
            self.expr(env)
            self.expect("OP", "]")
        out.extend(self.block(ctx, env))

    # -- control flow ---------------------------------------------------------------------
    def st_if(self, ctx, out, env):
        self.advance()
        self.expect("OP", "(")
        cond = self.condition(ctx, env)
        self.expect("OP", ")")
        tb = self.block(ctx, env)
        fb = None
        if self.accept("ID", "else"):
            fb = self.block(ctx, env)
        out.append(IfElse(cond, tb, fb))

    def condition(self, ctx, env) -> Condition:
        terms = [self._cond_term(ctx, env)]
        while self.accept("OP", "&&"):
            terms.append(self._cond_term(ctx, env))
        if len(terms) == 1:
            return terms[0]
        bits: list[int] = []
        value = 0
        for c in terms:
            for i, b in enumerate(c.clbits):
                if b in bits:
                    raise self.error("repeated bit in condition")
                if (c.value >> i) & 1:
                    value |= 1 << len(bits)
                bits.append(b)
        return Condition(tuple(bits), value)

    def _cond_term(self, ctx, env) -> Condition:
        if self.accept("OP", "("):
            c = self.condition(ctx, env)
            self.expect("OP", ")")
            return c
        negate = bool(self.accept("OP", "!"))
        if self.at("INT"):
            value = int(self.advance().value)
            self.expect("OP", "==")
            bits, reg = self._cond_bits(ctx, env)
            return Condition(tuple(bits), value, reg)
        bits, reg = self._cond_bits(ctx, env)
        if self.at_op("==") or self.at_op("!="):
            op = self.advance().value
            v = self._add(env)  # stop before '&&' / '||' / comparisons
            value = int(v)
            if op == "!=":
                if len(bits) != 1:
                    raise self.error("'!=' is only supported on single bits")
                value = 1 - value
        else:
            if len(bits) != 1:
                raise self.error("bare register conditions are not supported")
            value = 1
        if negate:
            if len(bits) != 1:
                raise self.error("'!' is only supported on single bits")
            value = 1 - value
        return Condition(tuple(bits), value, reg)

    def _cond_bits(self, ctx, env):
        name = self.tok.value
        if name not in ctx.cmap:
            raise self.error(f"unknown classical register {name!r} in condition")
        whole = self.peek().value != "["
        bits = self.carg(ctx, env)
        return bits, (name if whole else None)

    def st_for(self, ctx, out, env):
        self.advance()
        if self.at("ID") and self.tok.value in _TYPES and self.peek().kind in ("ID", "OP"):
            if self.peek().kind == "ID" or self.peek().value == "[":
                self._skip_type(env)
        var = self.expect("ID").value
        self.expect("ID", "in")
        values: list[Any]
        if self.accept("OP", "["):
            a = int(self.expr(env))
            self.expect("OP", ":")
            b = int(self.expr(env))
            step = 1
            if self.accept("OP", ":"):
                step, b = b, int(self.expr(env))
            self.expect("OP", "]")
            values = list(range(a, b + (1 if step > 0 else -1), step))
        elif self.accept("OP", "{"):
            values = [self.expr(env)]
            while self.accept("OP", ","):
                values.append(self.expr(env))
            self.expect("OP", "}")
        else:
            raise self.error("for-loops need a literal range or set")
        start = self.i
        if not values:
            self._skip_block()
            return
        for v in values:
            self.i = start
            local = dict(env)
            local[var] = v
            out.extend(self.block(ctx, local))

    def _skip_block(self):
        if self.accept("OP", "{"):
            depth = 1
            while depth:
                t = self.advance()
                if t.value == "{":
                    depth += 1
                elif t.value == "}":
                    depth -= 1
        else:
            while not self.accept("OP", ";"):
                self.advance()

    # -- pulse -------------------------------------------------------------------------------
    def _raw_block(self) -> str:
        open_tok = self.expect("OP", "{")
        depth = 1
        while depth:
            t = self.advance()
            if t.kind == "EOF":
                raise self.error("unterminated block")
            if t.value == "{":
                depth += 1
            elif t.value == "}":
                depth -= 1
        return self.src[open_tok.pos + 1 : t.pos]

    def st_cal(self, ctx, out, env):
        self.advance()
        raw = self._raw_block()
        ctx.circuit.cal_preamble.append(raw.strip())
        ports, frames = parse_frames(raw)
        ctx.circuit.metadata.setdefault("ports", []).extend(ports)
        ctx.circuit.metadata.setdefault("frames", []).extend(frames)

    def st_defcal(self, ctx, out, env):
        self.advance()
        name = self.expect("ID").value
        params: list[float] = []
        if self.accept("OP", "("):
            if not self.at_op(")"):
                params.append(float(self.expr(env)))
                while self.accept("OP", ","):
                    params.append(float(self.expr(env)))
            self.expect("OP", ")")
        qubits = [int(self.expect("HWQUBIT").value)]
        while self.accept("OP", ","):
            qubits.append(int(self.expect("HWQUBIT").value))
        raw = self._raw_block()
        sched = parse_schedule(raw, name=f"{name}_{'_'.join(map(str, qubits))}")
        ctx.circuit.calibrations.append(Calibration(name, tuple(qubits), sched, tuple(params)))


# ---------------------------------------------------------------------------
def _duration(text: str) -> Duration:
    for u in ("ns", "us", "µs", "ms", "dt", "s"):
        if text.endswith(u):
            return Duration(float(text[: -len(u)]), "us" if u == "µs" else u)
    raise QASM3ParseError(f"bad duration {text}")


def _to_param(v: Any) -> Any:
    if isinstance(v, ParamExpr):
        return float(v) if v.is_constant else v
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, complex):
        raise QASM3ParseError("complex gate parameters are not supported")
    return float(v)


def _arith(op: str, a: Any, b: Any) -> Any:
    sym = isinstance(a, ParamExpr) or isinstance(b, ParamExpr)
    if op == "neg":
        return _neg(a) if isinstance(a, ParamExpr) else -a
    if not sym:
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "/":
            if isinstance(a, int) and isinstance(b, int) and not isinstance(a, bool) and a % b == 0:
                return a // b
            return a / b
        if op == "%":
            return a % b
        if op == "**":
            return a**b
    if op == "+":
        return _add(a, b)
    if op == "-":
        return _add(a, _neg(as_expr(b)))
    if op == "*":
        return _mul(a, b)
    if op == "/":
        return _div(a, b)
    if op == "**":
        return _pow(a, b)
    raise QASM3ParseError(f"operator {op} not supported on symbolic values")


def _call(name: str, args: list[Any]) -> Any:
    if name == "arctan2":
        return arctan2(args[0], args[1])
    if name == "pow":
        return _arith("**", args[0], args[1])
    if name == "mod":
        return args[0] % args[1]
    fname = "log" if name in ("ln", "log") else name
    a = args[0]
    if isinstance(a, ParamExpr):
        return _func(fname, a)
    return float(getattr(np, fname)(a))


def _broadcast(args: list[list[int]]) -> list[list[int]]:
    sizes = {len(a) for a in args if len(a) != 1}
    if len(sizes) > 1:
        raise QASM3ParseError("register size mismatch in gate broadcast")
    n = sizes.pop() if sizes else 1
    return [[a[0] if len(a) == 1 else a[i] for a in args] for i in range(n)]


def from_openqasm3(source: str) -> QCircuit:
    """Parse an OpenQASM 3 program into a :class:`QCircuit`."""
    return _Parser(source).parse()


def parse_expression(text: str, env: dict[str, Any] | None = None) -> Any:
    """Parse a stand-alone (possibly symbolic) expression.

    Unknown identifiers become fresh :class:`Param` objects.
    """
    env = dict(env or {})
    while True:
        p = _Parser(text)
        try:
            v = p.expr(env)
        except QASM3ParseError as exc:
            msg = str(exc)
            if "unknown identifier" in msg:
                name = msg.split("'")[1]
                env[name] = Param(name)
                continue
            raise
        if not p.at("EOF"):
            raise QASM3ParseError(f"trailing input in expression {text!r}")
        return v


_ = ClassicalRegister
