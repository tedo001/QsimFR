import math

import numpy as np
import pytest

from qsimfr.ir import Param, ParameterVector, arctan2, cos, exp, log, param_array, sin, sqrt
from qsimfr.ir.params import Const, as_expr, evaluate, free_params, is_symbolic


def test_arithmetic_and_evaluation():
    a, b = Param("a"), Param("b")
    e = 2 * a + b / 3 - a * b + a**2 - (-b)
    va, vb = 0.7, -1.3
    expected = 2 * va + vb / 3 - va * vb + va**2 + vb
    assert e.evaluate({a: va, b: vb}) == pytest.approx(expected)
    assert e.evaluate({"a": va, "b": vb}) == pytest.approx(expected)


def test_constant_folding():
    assert isinstance(as_expr(2) * 3 + 1, Const)
    a = Param("a")
    assert (a * 1) is a
    assert (a + 0) is a
    assert (0 * a).is_constant
    assert float(sin(as_expr(0.5))) == pytest.approx(math.sin(0.5))


def test_symbolic_derivative_matches_finite_difference():
    a, b = Param("a"), Param("b")
    e = sin(a * b) + exp(a) / (1 + b**2) + sqrt(a + 2) * log(b + 3) + arctan2(a, b) + cos(a) ** 3
    pt = {a: 0.4, b: 0.9}
    for p in (a, b):
        h = 1e-6
        up = dict(pt)
        dn = dict(pt)
        up[p] += h
        dn[p] -= h
        fd = (e.evaluate(up) - e.evaluate(dn)) / (2 * h)
        assert e.diff(p).evaluate(pt) == pytest.approx(fd, rel=1e-6, abs=1e-8)


def test_numpy_ufuncs_dispatch_to_expressions():
    x = param_array("x", 3)
    y = np.sin(x) * 2
    assert all(is_symbolic(v) for v in y)
    vals = {x[i]: 0.1 * (i + 1) for i in range(3)}
    assert [float(v.evaluate(vals)) for v in y] == pytest.approx([2 * math.sin(0.1 * (i + 1)) for i in range(3)])


def test_parameter_vector_and_free_params():
    v = ParameterVector("w", 4)
    assert len(v) == 4 and v[2].name == "w[2]"
    exprs = [v[0] + v[1], 3.0, v[1] * v[3]]
    names = [p.name for p in free_params(exprs)]
    assert sorted(names) == ["w[0]", "w[1]", "w[3]"]
    assert v.bind([1, 2, 3, 4])[v[3]] == 4


def test_param_identity_semantics():
    a1, a2 = Param("a"), Param("a")
    assert a1 != a2  # distinct symbols that share a display name
    assert a1 == a1
    assert len({a1, a2}) == 2


def test_qasm_printing_of_pi_multiples():
    a = Param("t")
    assert (a + math.pi / 2).to_qasm() in ("t + pi/2", "pi/2 + t")
    assert as_expr(-math.pi / 2).to_qasm() == "-pi/2"
    assert as_expr(3 * math.pi / 4).to_qasm() == "3*pi/4"


def test_backend_aware_evaluation_with_torch():
    torch = pytest.importorskip("torch")
    a = Param("a")
    e = sin(2 * a) + a**2
    t = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64, requires_grad=True)
    out = evaluate(e, {a: t})
    out.sum().backward()
    assert torch.allclose(t.grad, 2 * torch.cos(2 * t) + 2 * t)


def test_batched_numpy_evaluation():
    a = Param("a")
    vals = np.linspace(0, 1, 5)
    out = evaluate(cos(a) * 3, {a: vals})
    assert np.allclose(out, 3 * np.cos(vals))
