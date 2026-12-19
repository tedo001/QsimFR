import numpy as np
import pytest

from qsimfr._backend import NumpyBackend
from qsimfr.ir import GATES, ControlledGate, PauliExpGate, PowerGate, UnitaryGate, get_gate
from qsimfr.ir.transpiler.synthesis import ops_unitary

from ._util import assert_equiv_up_to_phase, haar_unitary

B = NumpyBackend()
NAMES = sorted({g.name for g in GATES.values()} - {"gphase"})


def _params(g, rng):
    return [float(v) for v in rng.uniform(-3, 3, size=g.num_params)]


@pytest.mark.parametrize("name", NAMES)
def test_gate_matrices_are_unitary(name, rng):
    g = get_gate(name)
    m = g.matrix(_params(g, rng))
    assert m.shape == (g.dim, g.dim)
    assert np.allclose(m.conj().T @ m, np.eye(g.dim), atol=1e-12)


@pytest.mark.parametrize("name", NAMES)
def test_inverse_gate(name, rng):
    g = get_gate(name)
    ps = _params(g, rng)
    ig, ips = g.inverse(ps)
    assert np.allclose(ig.matrix([float(p) for p in ips]) @ g.matrix(ps), np.eye(g.dim), atol=1e-12)


DECOMPOSABLE = [n for n in NAMES if get_gate(n).decompose([0.1] * get_gate(n).num_params) is not None]


@pytest.mark.parametrize("name", DECOMPOSABLE)
def test_decomposition_is_exact_up_to_phase(name, rng):
    g = get_gate(name)
    ps = _params(g, rng)
    dec = g.decompose(ps)
    ops = [(gg, qs, [float(p) for p in pp]) for gg, qs, pp in dec]
    assert_equiv_up_to_phase(ops_unitary(ops, g.num_qubits), g.matrix(ps), tol=1e-12)


@pytest.mark.parametrize("name", [n for n in NAMES if get_gate(n).num_params])
def test_analytic_derivative_and_shift_rule(name, rng):
    g = get_gate(name)
    ps = _params(g, rng)
    for k in range(g.num_params):
        h = 1e-6
        up, dn = list(ps), list(ps)
        up[k] += h
        dn[k] -= h
        fd = (g.matrix(up) - g.matrix(dn)) / (2 * h)
        assert np.allclose(g.matrix_derivative(ps, k), fd, atol=1e-7)

        # the shift rule reproduces the derivative of an arbitrary expectation value
        rule = g.shift_rule(k)
        if rule is None:
            continue
        psi = haar_unitary(g.dim, rng)[:, 0]
        obs = haar_unitary(g.dim, rng)
        obs = obs + obs.conj().T

        def f(vals, psi=psi, obs=obs):
            v = g.matrix(vals) @ psi
            return float(np.real(v.conj() @ obs @ v))

        grad = 0.0
        for shift, coeff in rule.recipe():
            sh = list(ps)
            sh[k] += shift
            grad += coeff * f(sh)
        up_f, dn_f = list(ps), list(ps)
        up_f[k] += h
        dn_f[k] -= h
        assert grad == pytest.approx((f(up_f) - f(dn_f)) / (2 * h), abs=1e-6)


def test_batched_parameters():
    g = get_gate("u3")
    thetas = np.linspace(0, 1, 7)
    m = g.matrix([thetas, 0.3, -0.2], B)
    assert m.shape == (7, 2, 2)
    for i, t in enumerate(thetas):
        assert np.allclose(m[i], g.matrix([t, 0.3, -0.2]))


def test_diagonal_gates_report_diagonals(rng):
    for name in ["rz", "p", "cz", "rzz", "crz", "cp", "s", "t", "z"]:
        g = get_gate(name)
        ps = _params(g, rng)
        assert g.is_diagonal
        assert np.allclose(np.diag(g.diagonal(ps)), g.matrix(ps))


def test_controlled_and_negated_controls(rng):
    base = get_gate("ry")
    cg = base.control(2, ctrl_state="10")
    assert isinstance(cg, ControlledGate) and cg.num_qubits == 3
    m = cg.matrix([0.7])
    ry = base.matrix([0.7])
    expected = np.eye(8, dtype=complex)
    expected[4:6, 4:6] = ry  # controls |10>
    assert np.allclose(m, expected)


def test_power_and_unitary_gates(rng):
    sx = get_gate("x").power(0.5)
    assert isinstance(sx, PowerGate)
    assert np.allclose(sx.matrix() @ sx.matrix(), get_gate("x").matrix())
    U = haar_unitary(4, rng)
    ug = UnitaryGate(U, label="blk")
    assert np.allclose(ug.matrix(), U)
    with pytest.raises(ValueError):
        UnitaryGate(np.ones((2, 2)))


def test_pauli_exponential(rng):
    g = PauliExpGate("XZY")
    theta = 0.83
    X = np.array([[0, 1], [1, 0]])
    Y = np.array([[0, -1j], [1j, 0]])
    Z = np.diag([1, -1])
    P = np.kron(np.kron(X, Z), Y)
    expected = np.cos(theta / 2) * np.eye(8) - 1j * np.sin(theta / 2) * P
    assert np.allclose(g.matrix([theta]), expected)
    assert get_gate("pauliexp_ZZ").is_diagonal


def test_torch_matrices_carry_gradients():
    torch = pytest.importorskip("torch")
    from qsimfr._backend import TorchBackend

    T = TorchBackend()
    t = torch.tensor([0.3, 0.5], dtype=torch.float64, requires_grad=True)
    m = get_gate("rx").matrix([t], T)
    assert m.shape == (2, 2, 2)
    m[:, 0, 0].real.sum().backward()
    assert torch.allclose(t.grad, -0.5 * torch.sin(t / 2))
