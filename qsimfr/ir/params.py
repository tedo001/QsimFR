"""Symbolic circuit parameters.

A :class:`Param` is a named free symbol.  Arithmetic and elementary functions on
params build small expression trees (:class:`ParamExpr`) which can be

* evaluated against bindings on NumPy or PyTorch (batched values welcome),
* differentiated symbolically (classical Jacobian for the chain rule),
* printed as OpenQASM 3 expressions.

NumPy ufuncs dispatch to the methods of the same name on object arrays, so
``np.sin(theta)`` or ``np.arctan(x_array_of_params)`` work out of the box.
"""

from __future__ import annotations

import itertools
import math
import numbers
from typing import Any, Callable, Iterable, Mapping

import numpy as np

__all__ = [
    "ParamExpr",
    "Param",
    "Const",
    "ParameterVector",
    "param_array",
    "as_expr",
    "is_symbolic",
    "free_params",
    "evaluate",
    "sin",
    "cos",
    "tan",
    "exp",
    "log",
    "sqrt",
    "arcsin",
    "arccos",
    "arctan",
    "arctan2",
]

_uid = itertools.count()


class _AutoArrayModule:
    """Picks NumPy or torch per call from the argument types."""

    def __getattr__(self, name):
        def fn(*args):
            if any(type(a).__module__.startswith("torch") for a in args):
                import torch

                return getattr(torch, name)(*(a if torch.is_tensor(a) else torch.as_tensor(a) for a in args))
            return getattr(np, name)(*args)

        return fn


_AUTO = _AutoArrayModule()


def _xp(backend):
    if backend is None:
        return _AUTO
    return backend


# function table: name -> (evaluator(xp, x), derivative builder(arg) -> ParamExpr)
def _d_sin(a):
    return cos(a)


def _d_cos(a):
    return -sin(a)


def _d_tan(a):
    return 1 / (cos(a) * cos(a))


def _d_exp(a):
    return exp(a)


def _d_log(a):
    return 1 / a


def _d_sqrt(a):
    return 0.5 / sqrt(a)


def _d_arcsin(a):
    return 1 / sqrt(1 - a * a)


def _d_arccos(a):
    return -1 / sqrt(1 - a * a)


def _d_arctan(a):
    return 1 / (1 + a * a)


_FUNCS: dict[str, tuple[Callable[[Any, Any], Any], Callable[["ParamExpr"], "ParamExpr"], str]] = {
    "sin": (lambda xp, x: xp.sin(x), _d_sin, "sin"),
    "cos": (lambda xp, x: xp.cos(x), _d_cos, "cos"),
    "tan": (lambda xp, x: xp.tan(x), _d_tan, "tan"),
    "exp": (lambda xp, x: xp.exp(x), _d_exp, "exp"),
    "log": (lambda xp, x: xp.log(x), _d_log, "log"),
    "sqrt": (lambda xp, x: xp.sqrt(x), _d_sqrt, "sqrt"),
    "arcsin": (lambda xp, x: xp.arcsin(x), _d_arcsin, "arcsin"),
    "arccos": (lambda xp, x: xp.arccos(x), _d_arccos, "arccos"),
    "arctan": (lambda xp, x: xp.arctan(x), _d_arctan, "arctan"),
}

_QASM_TO_FUNC = {v[2]: k for k, v in _FUNCS.items()}


def _fmt_number(v: float) -> str:
    v = float(v)
    if v == int(v) and abs(v) < 1e15:
        return f"{int(v)}.0" if v >= 0 else f"-{int(-v)}.0"
    # exact multiples of pi print symbolically (round-trips bit-exactly)
    for den in (1, 2, 3, 4, 6, 8, 16):
        for num in range(-16, 17):
            if num == 0:
                continue
            if v == num * math.pi / den:
                top = "pi" if num == 1 else ("-pi" if num == -1 else f"{num}*pi")
                return top if den == 1 else f"{top}/{den}"
    return repr(v)


class ParamExpr:
    """Base class of symbolic parameter expressions."""

    __slots__ = ()
    _prec = 100  # precedence for printing

    # ---- algebra --------------------------------------------------------
    def __add__(self, other):
        return _add(self, other)

    def __radd__(self, other):
        return _add(other, self)

    def __sub__(self, other):
        return _add(self, _neg(as_expr(other)))

    def __rsub__(self, other):
        return _add(other, _neg(self))

    def __mul__(self, other):
        return _mul(self, other)

    def __rmul__(self, other):
        return _mul(other, self)

    def __truediv__(self, other):
        return _div(self, other)

    def __rtruediv__(self, other):
        return _div(other, self)

    def __pow__(self, other):
        return _pow(self, other)

    def __rpow__(self, other):
        return _pow(other, self)

    def __neg__(self):
        return _neg(self)

    def __pos__(self):
        return self

    # numpy ufunc protocol on object arrays
    def sin(self):
        return _func("sin", self)

    def cos(self):
        return _func("cos", self)

    def tan(self):
        return _func("tan", self)

    def exp(self):
        return _func("exp", self)

    def log(self):
        return _func("log", self)

    def sqrt(self):
        return _func("sqrt", self)

    def arcsin(self):
        return _func("arcsin", self)

    def arccos(self):
        return _func("arccos", self)

    def arctan(self):
        return _func("arctan", self)

    def arctan2(self, other):
        return arctan2(self, other)

    def square(self):
        return self * self

    def conjugate(self):  # real-valued expressions
        return self

    # ---- interface -------------------------------------------------------
    def params(self) -> frozenset["Param"]:
        raise NotImplementedError

    def evaluate(self, bindings: Mapping[Any, Any] | None = None, backend=None):
        raise NotImplementedError

    def diff(self, p: "Param") -> "ParamExpr":
        raise NotImplementedError

    def substitute(self, mapping: Mapping[Any, Any]) -> "ParamExpr":
        raise NotImplementedError

    def to_qasm(self, namer: Callable[["Param"], str] | None = None) -> str:
        raise NotImplementedError

    @property
    def is_constant(self) -> bool:
        return not self.params()

    def __float__(self) -> float:
        if self.params():
            raise TypeError(f"expression {self} has unbound parameters {sorted(map(str, self.params()))}")
        return float(self.evaluate({}))

    def __str__(self) -> str:
        return self.to_qasm()

    def __repr__(self) -> str:
        return f"ParamExpr({self.to_qasm()})"

    def _paren(self, child: "ParamExpr", namer, strict: bool = False) -> str:
        s = child.to_qasm(namer)
        if child._prec < self._prec or (strict and child._prec == self._prec):
            return f"({s})"
        return s

    def structurally_equal(self, other: Any) -> bool:
        if not isinstance(other, ParamExpr):
            try:
                return self.is_constant and float(self) == float(other)
            except (TypeError, ValueError):
                return False
        return self.to_qasm() == other.to_qasm()


class Param(ParamExpr):
    """A named free parameter."""

    __slots__ = ("name", "_uid")
    _prec = 100

    def __init__(self, name: str):
        if not isinstance(name, str) or not name:
            raise ValueError("Param name must be a non-empty string")
        self.name = name
        self._uid = next(_uid)

    def __hash__(self) -> int:
        return hash(("Param", self._uid))

    def __eq__(self, other) -> bool:
        return self is other

    def params(self):
        return frozenset((self,))

    def evaluate(self, bindings=None, backend=None):
        if bindings is not None:
            if self in bindings:
                return bindings[self]
            if self.name in bindings:
                return bindings[self.name]
        raise KeyError(f"no value bound for parameter '{self.name}'")

    def diff(self, p):
        return Const(1.0 if p is self else 0.0)

    def substitute(self, mapping):
        if self in mapping:
            return as_expr(mapping[self])
        if self.name in mapping:
            return as_expr(mapping[self.name])
        return self

    def to_qasm(self, namer=None):
        return namer(self) if namer else self.name

    def __repr__(self):
        return f"Param({self.name!r})"


class Const(ParamExpr):
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = float(value)

    def __hash__(self):
        return hash(("Const", self.value))

    def __eq__(self, other):
        if isinstance(other, Const):
            return self.value == other.value
        if isinstance(other, numbers.Real):
            return self.value == float(other)
        return NotImplemented

    def params(self):
        return frozenset()

    def evaluate(self, bindings=None, backend=None):
        return self.value

    def diff(self, p):
        return Const(0.0)

    def substitute(self, mapping):
        return self

    def to_qasm(self, namer=None):
        return _fmt_number(self.value)

    @property
    def _prec(self):  # type: ignore[override]
        return 100 if self.value >= 0 and "/" not in _fmt_number(self.value) else 15


class _Binary(ParamExpr):
    __slots__ = ("a", "b", "_params")

    def __init__(self, a: ParamExpr, b: ParamExpr):
        self.a = a
        self.b = b
        self._params = a.params() | b.params()

    def params(self):
        return self._params

    def __hash__(self):
        return hash((type(self).__name__, self.to_qasm()))

    def __eq__(self, other):
        return type(self) is type(other) and self.to_qasm() == other.to_qasm()


class Add(_Binary):
    __slots__ = ()
    _prec = 10

    def evaluate(self, bindings=None, backend=None):
        return self.a.evaluate(bindings, backend) + self.b.evaluate(bindings, backend)

    def diff(self, p):
        return _add(self.a.diff(p), self.b.diff(p))

    def substitute(self, mapping):
        return _add(self.a.substitute(mapping), self.b.substitute(mapping))

    def to_qasm(self, namer=None):
        left = self._paren(self.a, namer)
        if isinstance(self.b, Neg):
            return f"{left} - {self._paren(self.b.a, namer, strict=True)}"
        right = self._paren(self.b, namer)
        if right.startswith("-"):
            return f"{left} + ({right})"
        return f"{left} + {right}"


class Mul(_Binary):
    __slots__ = ()
    _prec = 20

    def evaluate(self, bindings=None, backend=None):
        return self.a.evaluate(bindings, backend) * self.b.evaluate(bindings, backend)

    def diff(self, p):
        return _add(_mul(self.a.diff(p), self.b), _mul(self.a, self.b.diff(p)))

    def substitute(self, mapping):
        return _mul(self.a.substitute(mapping), self.b.substitute(mapping))

    def to_qasm(self, namer=None):
        return f"{self._paren(self.a, namer)}*{self._paren(self.b, namer, strict=True)}"


class Div(_Binary):
    __slots__ = ()
    _prec = 20

    def evaluate(self, bindings=None, backend=None):
        return self.a.evaluate(bindings, backend) / self.b.evaluate(bindings, backend)

    def diff(self, p):
        num = _add(_mul(self.a.diff(p), self.b), _neg(_mul(self.a, self.b.diff(p))))
        return _div(num, _mul(self.b, self.b))

    def substitute(self, mapping):
        return _div(self.a.substitute(mapping), self.b.substitute(mapping))

    def to_qasm(self, namer=None):
        return f"{self._paren(self.a, namer)}/{self._paren(self.b, namer, strict=True)}"


class Pow(_Binary):
    __slots__ = ()
    _prec = 30

    def evaluate(self, bindings=None, backend=None):
        return self.a.evaluate(bindings, backend) ** self.b.evaluate(bindings, backend)

    def diff(self, p):
        a, b = self.a, self.b
        da, db = a.diff(p), b.diff(p)
        terms = Const(0.0)
        if not (isinstance(da, Const) and da.value == 0.0):
            terms = _add(terms, _mul(_mul(b, _pow(a, _add(b, Const(-1.0)))), da))
        if not (isinstance(db, Const) and db.value == 0.0):
            terms = _add(terms, _mul(_mul(self, _func("log", a)), db))
        return terms

    def substitute(self, mapping):
        return _pow(self.a.substitute(mapping), self.b.substitute(mapping))

    def to_qasm(self, namer=None):
        return f"{self._paren(self.a, namer, strict=True)}**{self._paren(self.b, namer)}"


class Neg(ParamExpr):
    __slots__ = ("a",)
    _prec = 15

    def __init__(self, a: ParamExpr):
        self.a = a

    def params(self):
        return self.a.params()

    def evaluate(self, bindings=None, backend=None):
        return -self.a.evaluate(bindings, backend)

    def diff(self, p):
        return _neg(self.a.diff(p))

    def substitute(self, mapping):
        return _neg(self.a.substitute(mapping))

    def to_qasm(self, namer=None):
        return f"-{self._paren(self.a, namer, strict=True)}"

    def __hash__(self):
        return hash(("Neg", self.to_qasm()))

    def __eq__(self, other):
        return isinstance(other, Neg) and self.to_qasm() == other.to_qasm()


class Func(ParamExpr):
    __slots__ = ("fname", "a")
    _prec = 100

    def __init__(self, fname: str, a: ParamExpr):
        if fname not in _FUNCS:
            raise ValueError(f"unknown function {fname}")
        self.fname = fname
        self.a = a

    def params(self):
        return self.a.params()

    def evaluate(self, bindings=None, backend=None):
        return _FUNCS[self.fname][0](_xp(backend), self.a.evaluate(bindings, backend))

    def diff(self, p):
        inner = self.a.diff(p)
        if isinstance(inner, Const) and inner.value == 0.0:
            return Const(0.0)
        return _mul(_FUNCS[self.fname][1](self.a), inner)

    def substitute(self, mapping):
        return _func(self.fname, self.a.substitute(mapping))

    def to_qasm(self, namer=None):
        return f"{_FUNCS[self.fname][2]}({self.a.to_qasm(namer)})"

    def __hash__(self):
        return hash(("Func", self.to_qasm()))

    def __eq__(self, other):
        return isinstance(other, Func) and self.to_qasm() == other.to_qasm()


class Atan2(_Binary):
    __slots__ = ()
    _prec = 100

    def evaluate(self, bindings=None, backend=None):
        xp = _xp(backend)
        y, x = self.a.evaluate(bindings, backend), self.b.evaluate(bindings, backend)
        fn = getattr(xp, "arctan2", None) or getattr(xp, "atan2")
        return fn(y, x)

    def diff(self, p):
        y, x = self.a, self.b
        num = _add(_mul(x, y.diff(p)), _neg(_mul(y, x.diff(p))))
        return _div(num, _add(_mul(x, x), _mul(y, y)))

    def substitute(self, mapping):
        return arctan2(self.a.substitute(mapping), self.b.substitute(mapping))

    def to_qasm(self, namer=None):
        return f"arctan2({self.a.to_qasm(namer)}, {self.b.to_qasm(namer)})"


# ---------------------------------------------------------------------------
# constructors with light constant folding
# ---------------------------------------------------------------------------
def as_expr(x: Any) -> ParamExpr:
    if isinstance(x, ParamExpr):
        return x
    if isinstance(x, numbers.Real) or (isinstance(x, np.ndarray) and x.ndim == 0):
        return Const(float(x))
    raise TypeError(f"cannot convert {type(x).__name__} to a parameter expression")


def _is_const(e: ParamExpr, value: float | None = None) -> bool:
    return isinstance(e, Const) and (value is None or e.value == value)


def _add(a, b):
    a, b = as_expr(a), as_expr(b)
    if _is_const(a) and _is_const(b):
        return Const(a.value + b.value)
    if _is_const(a, 0.0):
        return b
    if _is_const(b, 0.0):
        return a
    return Add(a, b)


def _mul(a, b):
    a, b = as_expr(a), as_expr(b)
    if _is_const(a) and _is_const(b):
        return Const(a.value * b.value)
    if _is_const(a, 0.0) or _is_const(b, 0.0):
        return Const(0.0)
    if _is_const(a, 1.0):
        return b
    if _is_const(b, 1.0):
        return a
    if _is_const(a, -1.0):
        return _neg(b)
    if _is_const(b, -1.0):
        return _neg(a)
    if _is_const(b) and not _is_const(a):  # canonical: constant on the left
        return Mul(b, a)
    return Mul(a, b)


def _div(a, b):
    a, b = as_expr(a), as_expr(b)
    if _is_const(a) and _is_const(b):
        return Const(a.value / b.value)
    if _is_const(a, 0.0):
        return Const(0.0)
    if _is_const(b, 1.0):
        return a
    return Div(a, b)


def _pow(a, b):
    a, b = as_expr(a), as_expr(b)
    if _is_const(a) and _is_const(b):
        return Const(a.value**b.value)
    if _is_const(b, 1.0):
        return a
    if _is_const(b, 0.0):
        return Const(1.0)
    return Pow(a, b)


def _neg(a):
    a = as_expr(a)
    if _is_const(a):
        return Const(-a.value)
    if isinstance(a, Neg):
        return a.a
    return Neg(a)


def _func(name, a):
    a = as_expr(a)
    if _is_const(a):
        return Const(float(_FUNCS[name][0](np, np.float64(a.value))))
    return Func(name, a)


def _make_unary(name: str):
    def fn(x):
        if isinstance(x, ParamExpr):
            return _func(name, x)
        if isinstance(x, np.ndarray) and x.dtype == object:
            return np.vectorize(fn, otypes=[object])(x)
        from .._backend import get_backend

        return _FUNCS[name][0](get_backend(x) if not isinstance(x, (int, float)) else np, x)

    fn.__name__ = name
    fn.__doc__ = f"Symbolic-aware ``{name}`` (falls back to the array backend)."
    return fn


sin = _make_unary("sin")
cos = _make_unary("cos")
tan = _make_unary("tan")
exp = _make_unary("exp")
log = _make_unary("log")
sqrt = _make_unary("sqrt")
arcsin = _make_unary("arcsin")
arccos = _make_unary("arccos")
arctan = _make_unary("arctan")


def arctan2(y, x):
    if isinstance(y, ParamExpr) or isinstance(x, ParamExpr):
        ye, xe = as_expr(y), as_expr(x)
        if _is_const(ye) and _is_const(xe):
            return Const(math.atan2(ye.value, xe.value))
        return Atan2(ye, xe)
    return np.arctan2(y, x)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def is_symbolic(x: Any) -> bool:
    if isinstance(x, ParamExpr):
        return not x.is_constant
    if isinstance(x, np.ndarray) and x.dtype == object:
        return any(is_symbolic(v) for v in x.flat)
    return False


def free_params(values: Iterable[Any]) -> list[Param]:
    """Ordered (first-seen, then by name) unique free parameters of ``values``."""
    seen: dict[Param, None] = {}
    for v in values:
        if isinstance(v, ParamExpr):
            for p in sorted(v.params(), key=lambda q: (q.name, q._uid)):
                seen.setdefault(p, None)
    return list(seen)


def evaluate(x: Any, bindings: Mapping[Any, Any] | None = None, backend=None):
    """Evaluate a value that may or may not be symbolic."""
    if isinstance(x, ParamExpr):
        return x.evaluate(bindings, backend)
    return x


class ParameterVector:
    """A fixed-length list of parameters named ``name[0] ... name[n-1]``."""

    def __init__(self, name: str, length: int):
        self.name = name
        self._params = [Param(f"{name}[{i}]") for i in range(length)]

    def __len__(self):
        return len(self._params)

    def __getitem__(self, item):
        return self._params[item]

    def __iter__(self):
        return iter(self._params)

    def __repr__(self):
        return f"ParameterVector({self.name!r}, {len(self)})"

    def bind(self, values) -> dict:
        values = list(values)
        if len(values) != len(self):
            raise ValueError("length mismatch")
        return dict(zip(self._params, values))


def param_array(name: str, shape: tuple[int, ...] | int) -> np.ndarray:
    """An object ndarray of parameters ``name[i,j,...]`` with the given shape."""
    if isinstance(shape, int):
        shape = (shape,)
    arr = np.empty(shape, dtype=object)
    for idx in np.ndindex(*shape):
        label = ",".join(map(str, idx))
        arr[idx] = Param(f"{name}[{label}]" if shape else name)
    if arr.shape == ():
        arr = np.array(Param(name), dtype=object)
    return arr
