import numpy as np
import pytest

from qsimfr import Hermitian, Param, QCircuit, X, Y, Z, expval, probs, var
from qsimfr.autodiff import (
    GradientError,
    adjoint_jacobian,
    finite_diff_jacobian,
    param_shift_jacobian,
    select_method,
    spsa_jacobian,
)
from qsimfr.ir import ParameterVector
from qsimfr.runtime import get_device, qkernel
from qsimfr.simulators import NoiseModel, compile_circuit


def _rich_circuit():
    """Every parametric gate family, with shared and transformed parameters."""
    w = ParameterVector("w", 6)
    qc = QCircuit(3)
    qc.h(0).ry(w[0], 1).rx(2 * w[1], 2)
    qc.cx(0, 1).rz(w[2] - w[0], 1).crx(w[3], 1, 2).cry(w[4], 2, 0).crz(w[5], 0, 2)
    qc.rzz(w[0] * w[1], 0, 2).rxx(w[2], 1, 2).ryy(np.sin(w[3]), 0, 1)
    qc.u(w[4], w[5], w[0], 1).cp(w[1], 0, 1).pauliexp(w[2], "XYZ", [0, 1, 2])
    qc.cu(w[3], w[4], w[5], w[1], 2, 1).iswap(0, 2).p(w[5], 2)
    return qc, list(w)


OBS = 0.6 * Z(0) @ X(1) - 1.1 * Y(2) + 0.3 * X(0) @ Y(1) @ Z(2)


@pytest.fixture
def setup():
    qc, w = _rich_circuit()
    prog = compile_circuit(qc)
    vals = np.array([0.31, -0.72, 1.05, 0.44, -1.3, 0.66])
    bind = dict(zip(w, vals))
    theta = prog.slot_values(bind)
    return prog, theta, bind


@pytest.mark.parametrize("ms", [[expval(OBS)], [expval(OBS), var(Z(0) @ Z(2))],
                                [expval(Hermitian(np.array([[1, 2j], [-2j, -1]]), [1]))]])
def test_engines_agree(setup, ms):
    prog, theta, _ = setup
    dev = get_device("sim.statevector")
    fd = finite_diff_jacobian(dev, prog, theta, ms)
    ps = param_shift_jacobian(dev, prog, theta, ms)
    _, adj = adjoint_jacobian(dev, prog, theta, ms)
    assert np.allclose(ps, fd, atol=1e-6)
    assert np.allclose(adj, ps, atol=1e-9)


def test_parameter_shift_for_probabilities_and_density_device(setup):
    prog, theta, _ = setup
    ms = [probs([0, 2]), expval(OBS)]
    for name in ("sim.statevector", "sim.density"):
        dev = get_device(name)
        assert np.allclose(param_shift_jacobian(dev, prog, theta, ms), finite_diff_jacobian(dev, prog, theta, ms),
                           atol=1e-6)


def test_spsa_is_an_unbiased_estimate(setup):
    prog, theta, _ = setup
    dev = get_device("sim.statevector")
    ms = [expval(OBS)]
    exact = param_shift_jacobian(dev, prog, theta, ms)
    est = spsa_jacobian(dev, prog, theta, ms, epsilon=1e-3, num_directions=4000, rng=np.random.default_rng(0))
    assert np.allclose(est, exact, atol=0.15)
    assert np.corrcoef(est.ravel(), exact.ravel())[0, 1] > 0.98


def test_shot_based_parameter_shift_is_unbiased():
    t = Param("t")
    qc = QCircuit(1)
    qc.ry(t, 0)
    prog = compile_circuit(qc)
    dev = get_device("sim.statevector", shots=20000, seed=3)
    J = param_shift_jacobian(dev, prog, np.array([[0.7]]), [expval(Z(0))])
    assert J[0, 0, 0] == pytest.approx(-np.sin(0.7), abs=0.03)


def test_noisy_density_gradients():
    t = Param("t")
    qc = QCircuit(2)
    qc.ry(t, 0).cx(0, 1)
    prog = compile_circuit(qc)
    dev = get_device("sim.density", noise_model=NoiseModel.depolarizing(0.05, 0.1))
    ms = [expval(Z(0) @ Z(1) + X(0))]
    theta = np.array([[0.4]])
    assert np.allclose(param_shift_jacobian(dev, prog, theta, ms), finite_diff_jacobian(dev, prog, theta, ms),
                       atol=1e-6)
    with pytest.raises(GradientError):
        adjoint_jacobian(dev, prog, theta, ms)


def test_adjoint_rejects_non_unitary_programs():
    qc = QCircuit(1, 1)
    t = Param("t")
    qc.rx(t, 0).measure(0, 0)
    qc.ry(t, 0)
    prog = compile_circuit(qc)
    with pytest.raises(GradientError):
        adjoint_jacobian(get_device("sim.statevector"), prog, np.array([[0.2, 0.2]]), [expval(Z(0))])


def test_method_selection():
    qc, _ = _rich_circuit()
    prog = compile_circuit(qc)
    sv = get_device("sim.statevector")
    assert select_method("best", sv, prog, [expval(Z(0))], None, False) == "adjoint"
    assert select_method("best", sv, prog, [expval(Z(0))], None, True) == "backprop"
    assert select_method("best", sv, prog, [probs()], None, False) == "parameter-shift"
    assert select_method("best", sv, prog, [expval(Z(0))], 100, False) == "parameter-shift"
    qpu = get_device("qpu.mock")
    assert select_method("best", qpu, prog, [expval(Z(0))], 100, True) == "parameter-shift"


# ---------------------------------------------------------------------------
# torch autograd
# ---------------------------------------------------------------------------
def _hybrid_kernel(method):
    @qkernel(num_qubits=3, diff_method=method, batch_args=("x",))
    def k(qc, x, w):
        for i in range(3):
            qc.ry(x[i], i)
        qc.cx(0, 1).crz(w[0], 1, 2).rx(w[1] * x[0], 0).rzz(w[2], 0, 2).u(w[0], w[1], w[2], 1)
        return expval(Z(0) @ Z(1) + 0.5 * X(2)), expval(Y(1))

    return k


@pytest.mark.torch
@pytest.mark.parametrize("method", ["adjoint", "parameter-shift", "backprop", "finite-diff"])
def test_torch_autograd_through_quantum_engines(method):
    import torch

    torch.manual_seed(0)
    x = torch.rand(5, 3, dtype=torch.float64, requires_grad=True)
    w = torch.tensor([0.3, -0.6, 1.2], dtype=torch.float64, requires_grad=True)
    lin = torch.nn.Linear(3, 3).double()
    k = _hybrid_kernel(method)

    def loss_fn():
        a, b = k(torch.tanh(lin(x)) * np.pi, w)  # classical pre-processing feeds the circuit
        return (a**2).sum() + (b * a).mean()

    loss = loss_fn()
    loss.backward()
    grads = [w.grad.clone(), x.grad.clone(), lin.weight.grad.clone()]

    # reference: torch's own autograd through the differentiable simulator
    for t in (w, x, lin.weight):
        t.grad = None
    k_ref = _hybrid_kernel("backprop")
    a, b = k_ref(torch.tanh(lin(x)) * np.pi, w)
    ((a**2).sum() + (b * a).mean()).backward()
    ref = [w.grad, x.grad, lin.weight.grad]
    tol = 1e-6 if method == "finite-diff" else 1e-9
    for g, r in zip(grads, ref):
        assert torch.allclose(g, r, atol=tol)


@pytest.mark.torch
def test_torch_gradcheck_parameter_shift():
    import torch

    k = _hybrid_kernel("parameter-shift")
    x = torch.rand(2, 3, dtype=torch.float64)
    w = torch.tensor([0.3, -0.6, 1.2], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda ww: k(x, ww)[0], (w,), eps=1e-6, atol=1e-6)


@pytest.mark.torch
def test_torch_training_step_reduces_loss():
    import torch

    k = _hybrid_kernel("adjoint")
    w = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    x = torch.tensor([[0.2, 0.4, 0.6]], dtype=torch.float64)
    opt = torch.optim.Adam([w], lr=0.1)
    losses = []
    for _ in range(30):
        opt.zero_grad()
        loss = k(x, w)[0].sum()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] - 0.3
