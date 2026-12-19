import numpy as np
import pytest

from qsimfr import QCircuit, Z, expval, param_array
from qsimfr.ir import FermionOperator, jordan_wigner
from qsimfr.ir.fermion import excitation_generator, number_operator, uccsd_excitations
from qsimfr.nn import (
    QCNN,
    UCCSD,
    AmplitudeEncoding,
    AngleEncoding,
    HardwareEfficientAnsatz,
    IQPEncoding,
    QCNNLayer,
    StronglyEntanglingLayers,
    ZZFeatureMap,
    apply_pauli_rotation,
    entangling_pairs,
    multiplexed_rotation,
)
from qsimfr.simulators import StatevectorSimulator

SIM = StatevectorSimulator()


def _state(qc, bindings=None):
    return SIM.statevector(qc, bindings)


def _fid(a, b):
    return abs(np.vdot(a, b)) ** 2


# ---------------------------------------------------------------------------
# fermions
# ---------------------------------------------------------------------------
def test_jordan_wigner_anticommutation():
    n = 3
    for p in range(n):
        for q in range(n):
            ap = jordan_wigner(FermionOperator.from_string(f"{p}"))
            aqd = jordan_wigner(FermionOperator.from_string(f"{q}^"))
            anti = (ap @ aqd + aqd @ ap).to_matrix(n)
            assert np.allclose(anti, np.eye(2**n) * (p == q))
            aq = jordan_wigner(FermionOperator.from_string(f"{q}"))
            assert np.allclose((ap @ aq + aq @ ap).to_matrix(n), 0)


def test_number_operator_counts_ones():
    N = jordan_wigner(number_operator(3)).to_matrix(3)
    assert np.allclose(np.diag(N), [bin(i).count("1") for i in range(8)])


def test_fermion_algebra_and_adjoint():
    op = FermionOperator.from_string("2^ 0", 0.5j) + 1.0
    assert len(op) == 2 and op.num_modes == 3
    herm = op + op.adjoint()
    m = jordan_wigner(herm).to_matrix(3)
    assert np.allclose(m, m.conj().T)
    assert np.allclose(jordan_wigner(op * op.adjoint()).to_matrix(3),
                       jordan_wigner(op).to_matrix(3) @ jordan_wigner(op.adjoint()).to_matrix(3))


def test_excitations_and_generators_commute():
    ex = uccsd_excitations(4, 2)
    assert ex == [((2,), (0,)), ((3,), (1,)), ((2, 3), (0, 1))]
    for c, a in ex:
        K = excitation_generator(c, a)
        assert K.is_hermitian
        strings = list(K.terms)
        assert all(p.commutes_with(q) for p in strings for q in strings)


# ---------------------------------------------------------------------------
# encodings
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize("cplx", [False, True])
def test_amplitude_encoding_numeric(rng, n, cplx):
    v = rng.normal(size=2**n) + (1j * rng.normal(size=2**n) if cplx else 0)
    qc = QCircuit(n)
    AmplitudeEncoding()(qc, v)
    assert _fid(v / np.linalg.norm(v), _state(qc)) > 1 - 1e-10
    assert np.allclose(_state(qc), v / np.linalg.norm(v), atol=1e-10)  # global phase included


def test_amplitude_encoding_symbolic_batched_and_padded(rng):
    x = param_array("x", (5,))
    qc = QCircuit(3)
    AmplitudeEncoding(pad_with=0.0)(qc, x)
    B = rng.normal(size=(6, 5))
    psi = _state(qc, {x[i]: B[:, i] for i in range(5)})
    T = np.c_[B, np.zeros((6, 3))]
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    assert np.allclose(psi, T, atol=1e-10)


def test_amplitude_encoding_validation():
    with pytest.raises(ValueError):
        AmplitudeEncoding()(QCircuit(2), [1, 0, 0])
    with pytest.raises(ValueError):
        AmplitudeEncoding(normalize=False)(QCircuit(1), [1.0, 1.0])
    with pytest.raises(ValueError):
        AmplitudeEncoding()(QCircuit(1), [0.0, 0.0])
    qc = QCircuit(2)
    AmplitudeEncoding()(qc, [0.0, 0.0, 0.0, 1.0])
    assert abs(_state(qc)[3]) > 1 - 1e-12


def test_multiplexed_rotation_matches_block_diagonal(rng):
    angles = rng.uniform(-3, 3, 4)
    qc = QCircuit(3)
    multiplexed_rotation(qc, "Y", angles, [0, 1], 2)
    U = qc.to_matrix()
    for j, a in enumerate(angles):
        blk = U[2 * j:2 * j + 2, 2 * j:2 * j + 2]
        ry = np.array([[np.cos(a / 2), -np.sin(a / 2)], [np.sin(a / 2), np.cos(a / 2)]])
        assert np.allclose(blk, ry)
    off_block = 1 - np.kron(np.eye(4), np.ones((2, 2)))
    assert np.allclose(U * off_block, 0)


def test_angle_encoding_product_state():
    x = [0.3, 1.1, -0.7]
    qc = QCircuit(3)
    AngleEncoding("Y")(qc, x)
    ref = np.array([1.0])
    for a in x:
        ref = np.kron(ref, [np.cos(a / 2), np.sin(a / 2)])
    assert _fid(ref, _state(qc)) > 1 - 1e-12
    with pytest.raises(ValueError):
        AngleEncoding()(QCircuit(1), [1, 2])


def test_iqp_matches_definition():
    x = np.array([0.4, -0.9])
    qc = QCircuit(2)
    IQPEncoding(reps=1)(qc, x)
    hd = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    H = np.kron(hd, hd)
    z = np.array([1, -1])
    zz = np.kron(z, z)
    phase = np.exp(-0.5j * (x[0] * np.kron(z, [1, 1]) + x[1] * np.kron([1, 1], z) + x[0] * x[1] * zz))
    ref = phase * H[:, 0]
    assert _fid(ref, _state(qc)) > 1 - 1e-12


def test_zz_feature_map_kernel_symmetry(rng):
    fm = ZZFeatureMap(reps=2)
    a, b = rng.uniform(0, np.pi, 3), rng.uniform(0, np.pi, 3)
    sa, sb = (_state(fm(QCircuit(3), v)) for v in (a, b))
    assert np.isclose(_fid(sa, sb), _fid(sb, sa))
    assert np.isclose(np.linalg.norm(sa), 1)


def test_entangling_pairs():
    assert entangling_pairs([0, 1, 2], "linear") == [(0, 1), (1, 2)]
    assert entangling_pairs([0, 1, 2], "circular") == [(0, 1), (1, 2), (2, 0)]
    assert len(entangling_pairs(range(4), "full")) == 6
    assert entangling_pairs(range(4), "pairwise") == [(0, 1), (2, 3), (1, 2)]
    with pytest.raises(ValueError):
        entangling_pairs([0, 1], "star")


# ---------------------------------------------------------------------------
# ansatze
# ---------------------------------------------------------------------------
def test_template_shapes_and_validation():
    hea = HardwareEfficientAnsatz(2, final_rotation=True)
    assert hea.shape(4) == (3, 4, 2)
    sel = StronglyEntanglingLayers(3)
    assert sel.shape(5) == (3, 5, 3)
    with pytest.raises(ValueError):
        sel(QCircuit(5), np.zeros((2, 5, 3)))
    assert QCNN().shape(8) == (3, 8)
    assert QCNNLayer().shape(4) == (8,)


def test_strongly_entangling_ranges():
    sel = StronglyEntanglingLayers(3)
    qc = QCircuit(4)
    sel(qc, np.zeros(sel.shape(4)))
    pairs = [op.qubits for op in qc if op.name == "cx"]
    assert pairs[:4] == [(0, 1), (1, 2), (2, 3), (3, 0)]
    assert pairs[4:8] == [(0, 2), (1, 3), (2, 0), (3, 1)]
    assert pairs[8:] == [(0, 3), (1, 0), (2, 1), (3, 2)]


def test_qcnn_reduces_to_one_wire(rng):
    qcnn = QCNN()
    qc = QCircuit(8)
    out = qcnn(qc, rng.uniform(0, 2 * np.pi, qcnn.shape(8)))
    assert out == 7
    layer = QCNNLayer()
    assert layer(QCircuit(5), np.zeros(8)) == [1, 3, 4]


def test_symbolic_template_is_differentiable():
    from qsimfr.runtime import qkernel

    sel = StronglyEntanglingLayers(2)

    @qkernel(num_qubits=3, diff_method="adjoint")
    def model(qc, x, w):
        AngleEncoding()(qc, x)
        sel(qc, w)
        return expval(Z(0) @ Z(2))

    x = np.array([0.1, 0.5, -0.3])
    w = sel.init_params(3, seed=4)
    jac = model.jacobian(x, w)["w"][0]
    eps = 1e-6
    k = (1, 2, 1)
    wp, wm = w.copy(), w.copy()
    wp[k] += eps
    wm[k] -= eps
    assert np.isclose(jac[k], (model(x, wp) - model(x, wm)) / (2 * eps), atol=1e-7)


def test_uccsd_reaches_h2_ground_state():
    from scipy.optimize import minimize

    from qsimfr.algos import h2_minimal_basis

    prob = h2_minimal_basis()
    H = prob.qubit_hamiltonian()
    u = UCCSD(2)
    assert u.shape(4) == (1, 3)

    def energy(t):
        qc = QCircuit(4)
        u(qc, np.reshape(t, u.shape(4)))
        return float(SIM.expval(qc, H))

    assert np.isclose(energy(np.zeros(3)), prob.hartree_fock_energy())
    res = minimize(energy, np.zeros(3), method="BFGS")
    assert abs(res.fun - prob.exact_energy()) < 1e-8


def test_apply_pauli_rotation_matches_expm(rng):
    from scipy.linalg import expm

    K = excitation_generator((2, 3), (0, 1))
    qc = QCircuit(4)
    apply_pauli_rotation(qc, K, 0.37)
    assert np.allclose(qc.to_matrix(), expm(-1j * 0.37 * K.to_matrix(4)), atol=1e-12)


# ---------------------------------------------------------------------------
# HybridQNNLayer
# ---------------------------------------------------------------------------
def _layer(method, seed=0):
    from qsimfr.nn import HybridQNNLayer

    sel = StronglyEntanglingLayers(2)

    def circ(qc, x, w):
        AngleEncoding()(qc, x)
        sel(qc, w)
        return [expval(Z(i)) for i in range(3)]

    return HybridQNNLayer(circ, {"w": (2, 3, 3)}, num_qubits=3, diff_method=method, seed=seed)


@pytest.mark.torch
@pytest.mark.parametrize("method", ["adjoint", "parameter-shift"])
def test_hybrid_layer_gradients_match_backprop(method):
    import torch

    x = torch.randn(4, 3, generator=torch.Generator().manual_seed(1))
    ref = _layer("backprop")
    other = _layer(method)
    for lay in (ref, other):
        (lay(x) ** 2).sum().backward()
    assert torch.allclose(ref(x), other(x))
    assert torch.allclose(ref.w.grad, other.w.grad, atol=1e-10)


@pytest.mark.torch
def test_hybrid_layer_input_gradcheck_and_shapes():
    import torch

    layer = _layer("best")
    xi = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a: layer(a), (xi,))
    assert layer(torch.zeros(3)).shape == (3,)
    out = layer(torch.zeros(5, 3, dtype=torch.float32))
    assert out.shape == (5, 3) and out.dtype == torch.float32
    assert "num_qubits=3" in repr(layer)
    qc = layer.circuit(np.zeros(3))
    assert qc.num_parameters == 0


@pytest.mark.torch
def test_hybrid_layer_trains_in_sequential():
    import torch

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 3), _layer("best", seed=2), torch.nn.Linear(3, 1))
    X = torch.randn(32, 4)
    Y = (X[:, 0] * X[:, 1] > 0).float().unsqueeze(1)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    losses = []
    for _ in range(30):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(X), Y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.75 * losses[0]


@pytest.mark.torch
def test_hybrid_layer_errors():
    from qsimfr.nn import HybridQNNLayer

    def circ(qc, x, w):
        return expval(Z(0))

    with pytest.raises(ValueError):
        HybridQNNLayer(circ, {"w": 2})
    with pytest.raises(ValueError):
        HybridQNNLayer(circ, {"v": 2}, num_qubits=1)
    with pytest.raises(ValueError):
        HybridQNNLayer(circ, {"w": 2}, num_qubits=1, init="bogus")
