import numpy as np
import pytest

from qsimfr import QCircuit
from qsimfr.algos import (
    QAOA,
    QSVM,
    VQE,
    AdaptVQE,
    FidelityQuantumKernel,
    ProjectedQuantumKernel,
    TrainableQuantumKernel,
    barren_plateau_scan,
    brute_force_minimum,
    cut_value,
    entangling_capability,
    expressibility,
    fermionic_pool,
    gradient_variance,
    h2_minimal_basis,
    kernel_target_alignment,
    maxcut_hamiltonian,
    meyer_wallach,
    minimize,
    qubit_pool,
)
from qsimfr.nn import (
    UCCSD,
    HardwareEfficientAnsatz,
    IQPEncoding,
    StronglyEntanglingLayers,
    ZZFeatureMap,
)

H2 = h2_minimal_basis()
H2_QUBIT = H2.qubit_hamiltonian()
E_EXACT = H2.exact_energy()
RING = [(0, 1), (1, 2), (2, 3), (3, 0)]


# ---------------------------------------------------------------------------
# chemistry / VQE
# ---------------------------------------------------------------------------
def test_h2_reference_energies():
    assert abs(E_EXACT - (-1.1373)) < 2e-4
    assert abs(H2.hartree_fock_energy() - (-1.1167)) < 2e-4
    assert H2_QUBIT.num_terms == 15
    assert np.isclose(H2_QUBIT.ground_energy(4), E_EXACT)


@pytest.mark.parametrize("optimizer", ["L-BFGS-B", "adam", "COBYLA"])
def test_vqe_uccsd_h2(optimizer):
    opts = {"lr": 0.1} if optimizer == "adam" else {}
    res = VQE(H2_QUBIT, UCCSD(2), optimizer=optimizer, maxiter=200, optimizer_options=opts).run()
    assert abs(res.energy - E_EXACT) < (1e-6 if optimizer != "COBYLA" else 1e-5)
    assert res.params.shape == (1, 3)
    assert res.circuit.num_parameters == 0
    assert res.history


def test_vqe_hardware_efficient_and_plain_function():
    res = VQE(H2_QUBIT, HardwareEfficientAnsatz(2, final_rotation=True), seed=3).run()
    assert abs(res.energy - E_EXACT) < 1e-6

    def ansatz(qc, theta):
        for q in (0, 1):
            qc.x(q)
        qc.pauliexp(theta[0], "XXXY", [0, 1, 2, 3])

    res = VQE(H2_QUBIT, ansatz, num_params=1, initial_point=[0.0]).run()
    assert abs(res.energy - E_EXACT) < 1e-8
    with pytest.raises(ValueError):
        VQE(H2_QUBIT, ansatz)


def test_vqe_shot_based_spsa():
    res = VQE(H2_QUBIT, UCCSD(2), shots=20000, seed=1, optimizer="spsa", maxiter=80).run()
    assert abs(res.energy - E_EXACT) < 0.02


def test_vqe_gradient_matches_finite_difference():
    vqe = VQE(H2_QUBIT, UCCSD(2))
    t = np.array([0.1, -0.2, 0.3])
    g = vqe.gradient(t)
    eps = 1e-6
    fd = [(vqe.energy(t + eps * e) - vqe.energy(t - eps * e)) / (2 * eps) for e in np.eye(3)]
    assert np.allclose(g, fd, atol=1e-7)


@pytest.mark.parametrize("pool", ["fermionic", "qubit"])
def test_adapt_vqe_h2(pool):
    ops = fermionic_pool(4, 2) if pool == "fermionic" else qubit_pool(4, 2)
    res = AdaptVQE(H2_QUBIT, ops, reference=AdaptVQE.hartree_fock(4, 2)).run()
    assert res.converged
    assert abs(res.energy - E_EXACT) < 1e-8
    assert len(res.operators) >= 1
    assert res.max_gradients[0] > res.max_gradients[-1]


def test_adapt_gradients_match_finite_difference():
    pool = fermionic_pool(4, 2)
    ad = AdaptVQE(H2_QUBIT, pool, reference=[1, 1, 0, 0])
    g = ad.pool_gradients([], np.zeros(0))
    from qsimfr.nn.templates import apply_pauli_rotation
    from qsimfr.simulators import StatevectorSimulator

    sim = StatevectorSimulator()

    def e(k, t):
        qc = QCircuit(4)
        qc.x(0).x(1)
        apply_pauli_rotation(qc, pool[k], t)
        return float(sim.expval(qc, H2_QUBIT))

    eps = 1e-6
    fd = [(e(k, eps) - e(k, -eps)) / (2 * eps) for k in range(len(pool))]
    assert np.allclose(g, fd, atol=1e-7)


def test_minimize_wrappers():
    f = lambda x: float(np.sum((x - 1) ** 2))  # noqa: E731
    g = lambda x: 2 * (x - 1)  # noqa: E731
    for method in ("L-BFGS-B", "adam", "gd", "spsa", "Nelder-Mead"):
        opts = {"lr": 0.1} if method in ("adam", "gd") else {}
        r = minimize(f, np.zeros(2), jac=g, method=method, maxiter=300, seed=0, **opts)
        assert r.fun < 1e-3, method
    with pytest.raises(ValueError):
        minimize(f, np.zeros(2), method="adam")


# ---------------------------------------------------------------------------
# QAOA
# ---------------------------------------------------------------------------
def test_maxcut_hamiltonian_eigenvalues():
    H = maxcut_hamiltonian(RING)
    val, opt = brute_force_minimum(H)
    assert val == -4 and sorted(opt) == ["0101", "1010"]
    assert cut_value("0101", RING) == 4


def test_qaoa_ring_known_ratio_and_exact_depth_two():
    r1 = QAOA(maxcut_hamiltonian(RING), 1).run()
    assert abs(r1.approximation_ratio - 0.75) < 1e-6
    r2 = QAOA(maxcut_hamiltonian(RING), 2).run()
    assert r2.approximation_ratio > 1 - 1e-6
    assert r2.best_bitstring in ("0101", "1010")
    assert r2.success_probability(["0101", "1010"]) > 0.999
    assert np.isclose(sum(r2.probabilities.values()), 1)


def test_qaoa_six_node_graph_improves_with_depth():
    g = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 4), (3, 5), (4, 5)]
    H = maxcut_hamiltonian(g)
    r1 = QAOA(H, 1).run()
    r3 = QAOA(H, 3).run()
    assert r3.approximation_ratio > r1.approximation_ratio > 0.8
    assert cut_value(r3.best_bitstring, g) == 6


def test_qaoa_rejects_non_diagonal_cost():
    from qsimfr import X

    with pytest.raises(ValueError):
        QAOA(X(0), 1)


# ---------------------------------------------------------------------------
# kernels and QSVM
# ---------------------------------------------------------------------------
def _dataset(rng, n=40):
    X = rng.uniform(0, np.pi, (n, 2))
    y = (X[:, 0] + X[:, 1] > np.pi).astype(int)
    return X, y


def test_fidelity_kernel_properties_and_overlap_agreement(rng):
    X, _ = _dataset(rng, 12)
    fk = FidelityQuantumKernel(ZZFeatureMap(reps=2, alpha=1.0), 2)
    K = fk.evaluate(X)
    assert fk.method == "statevector"
    assert np.allclose(np.diag(K), 1) and np.allclose(K, K.T)
    assert np.linalg.eigvalsh(K).min() > -1e-10
    fo = FidelityQuantumKernel(ZZFeatureMap(reps=2, alpha=1.0), 2, method="overlap")
    assert np.allclose(fo.evaluate(X), K, atol=1e-12)
    assert np.allclose(fo.evaluate(X[:4], X[4:9]), K[:4, 4:9], atol=1e-12)
    fs = FidelityQuantumKernel(ZZFeatureMap(reps=2, alpha=1.0), 2, shots=20000, seed=1)
    assert fs.method == "overlap"
    assert np.abs(fs.evaluate(X[:5]) - K[:5, :5]).max() < 0.03


def test_kernel_on_emulated_qpu(rng):
    X, _ = _dataset(rng, 4)
    exact = FidelityQuantumKernel(IQPEncoding(), 2).evaluate(X)
    from qsimfr.runtime import get_device

    dev = get_device("qpu.mock", topology="linear", num_qubits=3, quality=0.0, shots=4000, seed=2)
    qpu = FidelityQuantumKernel(IQPEncoding(), 2, device=dev)
    assert qpu.method == "overlap"
    assert np.abs(qpu.evaluate(X) - exact).max() < 0.05


def test_qsvm_matches_reference_dual_and_generalises(rng):
    from scipy.optimize import minimize as sp_min

    X, y = _dataset(rng)
    fk = FidelityQuantumKernel(ZZFeatureMap(reps=2, alpha=1.0), 2)
    svm = QSVM(fk, C=10).fit(X, y)
    assert svm.converged_
    K = svm.train_gram_
    ypm = np.where(y == 1, 1.0, -1.0)
    Q = np.outer(ypm, ypm) * K
    ref = sp_min(lambda a: 0.5 * a @ Q @ a - a.sum(), np.zeros(len(y)), jac=lambda a: Q @ a - 1,
                 bounds=[(0, 10)] * len(y), method="SLSQP",
                 constraints=[{"type": "eq", "fun": lambda a: a @ ypm, "jac": lambda a: ypm}],
                 options={"maxiter": 1000, "ftol": 1e-12})
    a = svm.alpha_
    assert abs(a @ ypm) < 1e-9 and a.min() >= 0 and a.max() <= 10 + 1e-12
    assert 0.5 * a @ Q @ a - a.sum() <= ref.fun + 1e-5
    Xt, yt = _dataset(np.random.default_rng(99), 100)
    assert svm.score(X, y) > 0.85 and svm.score(Xt, yt) > 0.8
    # precomputed path gives identical predictions
    pre = QSVM("precomputed", C=10).fit(K, y)
    assert np.array_equal(pre.predict(fk.evaluate(Xt, X)), svm.predict(Xt))


def test_qsvm_rejects_multiclass():
    with pytest.raises(ValueError):
        QSVM("precomputed").fit(np.eye(3), [0, 1, 2])


def test_projected_kernel(rng):
    X, y = _dataset(rng)
    pk = ProjectedQuantumKernel(IQPEncoding(2), 2, gamma=0.5)
    K = pk.evaluate(X)
    assert np.allclose(np.diag(K), 1) and np.linalg.eigvalsh(K).min() > -1e-10
    assert pk.bloch_vectors(X[:3]).shape == (3, 2, 3)
    assert np.all(np.linalg.norm(pk.bloch_vectors(X), axis=-1) <= 1 + 1e-9)
    Xt, yt = _dataset(np.random.default_rng(5), 100)
    assert QSVM(pk, C=10).fit(X, y).score(Xt, yt) > 0.8


def test_kernel_target_alignment_bounds():
    y = np.array([1, 1, -1, -1])
    assert np.isclose(kernel_target_alignment(np.outer(y, y), y), 1)
    assert kernel_target_alignment(np.eye(4), y) == pytest.approx(0.5)


@pytest.mark.torch
def test_trainable_kernel_increases_alignment(rng):
    X, y = _dataset(rng, 30)

    def fm(qc, x, w):
        for q in range(2):
            qc.ry(w[0, q] * x[q] + w[1, q], q)
        qc.cz(0, 1)
        for q in range(2):
            qc.ry(w[2, q] * x[q], q)

    tk = TrainableQuantumKernel(fm, 2, (3, 2), seed=3)
    before = tk.alignment(X, y)
    tk.fit(X, y, steps=40, lr=0.1)
    assert tk.alignment(X, y) > before + 0.05
    assert tk.history[-1] > tk.history[0]


# ---------------------------------------------------------------------------
# QGAN, transfer learning, QRL
# ---------------------------------------------------------------------------
def _lognormal_bins(seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(np.round(rng.lognormal(1.0, 0.6, 2000)), 0, 7).astype(int)


@pytest.mark.torch
@pytest.mark.parametrize("mode", ["exact", "sampled"])
def test_qgan_reduces_relative_entropy(mode):
    from qsimfr.algos import HybridQGAN

    kw = {} if mode == "exact" else {"gen_lr": 0.01, "disc_lr": 0.02}
    gan = HybridQGAN(_lognormal_bins(), 3, seed=1 if mode == "exact" else 2, mode=mode, **kw)
    hist = gan.train(80)
    assert hist.relative_entropy[-1] < 0.35 * hist.relative_entropy[0]
    p = gan.generator_distribution()
    assert p.shape == (8,) and np.isclose(p.sum(), 1)


@pytest.mark.torch
def test_qgan_validates_data():
    from qsimfr.algos import HybridQGAN

    with pytest.raises(ValueError):
        HybridQGAN([0, 9], 3)


@pytest.mark.torch
def test_transfer_learning_trains_only_head():
    import torch

    from qsimfr.algos import QuantumTransferLearning

    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    ext = torch.nn.Sequential(torch.nn.Linear(6, 16), torch.nn.ReLU(), torch.nn.Linear(16, 8))
    frozen = [p.detach().clone() for p in ext.parameters()]
    X = np.r_[rng.normal(-1, 0.8, (30, 6)), rng.normal(1, 0.8, (30, 6))].astype(np.float32)
    y = np.r_[np.zeros(30), np.ones(30)].astype(int)
    model = QuantumTransferLearning(ext, 8, 2, num_qubits=3, seed=1)
    hist = model.fit(X, y, epochs=8, lr=0.05)
    assert hist[-1]["accuracy"] > 0.9
    assert all(torch.equal(a, b) for a, b in zip(frozen, ext.parameters()))
    assert model.predict(X[:3]).shape == (3,)


@pytest.mark.torch
def test_quantum_policy_learns_chain_walk():
    from qsimfr.algos import REINFORCE, ChainWalk, QuantumPolicy

    env = ChainWalk(4, max_steps=8)
    pol = QuantumPolicy(env.obs_dim, env.num_actions, layers=2, seed=3)
    agent = REINFORCE(pol, env, lr=0.1, episodes_per_update=8, seed=0)
    log = agent.train(60)
    assert np.mean(log.returns[-10:]) > np.mean(log.returns[:10])
    assert agent.evaluate(1, greedy=True) == 1.0
    probs = pol(np.array([[0.0, 0.0], [0.0, 1.0]])).detach().numpy()
    assert np.allclose(probs.sum(axis=1), 1) and np.all(probs[:, 1] > 0.5)


@pytest.mark.torch
def test_gridworld_dynamics():
    from qsimfr.algos import GridWorld

    env = GridWorld(2, 2, holes=[1])
    assert list(env.reset()) == [0.0, 0.0]
    _, r, done = env.step(1)  # right -> hole
    assert done and r == 0.0
    env.reset()
    env.step(2)  # down
    _, r, done = env.step(1)  # right -> goal
    assert done and r == 1.0


# ---------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------
def test_meyer_wallach_extremes():
    ghz = np.zeros(8)
    ghz[[0, 7]] = 2**-0.5
    assert np.isclose(meyer_wallach(ghz), 1)
    assert np.isclose(meyer_wallach(np.kron([1, 0], np.kron([0.6, 0.8], [1, 0]))), 0)
    bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
    assert np.allclose(meyer_wallach(np.stack([bell, [1, 0, 0, 0]])), [1, 0])


def test_expressibility_and_entanglement_ordering():
    def ry_only(qc, t):
        for q in range(qc.num_qubits):
            qc.ry(t[q], q)

    e_simple = expressibility(ry_only, 3, param_shape=lambda n: (n,), num_samples=800, seed=1)
    e_deep = expressibility(StronglyEntanglingLayers(3), 3, num_samples=800, seed=1)
    assert e_deep.kl_divergence < 0.1 < e_simple.kl_divergence
    assert np.isclose(e_deep.histogram.sum(), 1) and np.isclose(e_deep.haar.sum(), 1)
    assert entangling_capability(ry_only, 3, param_shape=(3,), num_samples=50, seed=0) < 1e-12
    assert entangling_capability(StronglyEntanglingLayers(3), 3, num_samples=200, seed=0) > 0.5


def test_barren_plateau_global_cost_decays_faster_than_local():
    def hea(qc, theta):
        HardwareEfficientAnsatz(layers=theta.shape[0], rotations=("ry", "rz"), entangler="cz")(qc, theta)

    deep = barren_plateau_scan(hea, [2, 4, 6], param_shape=lambda n: (2 * n, n, 2), num_samples=150, seed=0,
                               param_index=None)
    shallow = barren_plateau_scan(hea, [2, 4, 6], param_shape=lambda n: (2, n, 2), observable="local",
                                  num_samples=150, seed=0, param_index=None)
    assert deep.variances[0] > deep.variances[1] > deep.variances[2]
    assert deep.decay_rate < -0.4
    assert shallow.decay_rate > deep.decay_rate
    assert all(abs(m) < 0.05 for m in deep.means)
    assert set(deep.to_dict()) >= {"qubits", "variances", "decay_rate"}


def test_gradient_variance_single_parameter_matches_parameter_shift():
    a = gradient_variance(StronglyEntanglingLayers(2), 3, num_samples=40, seed=7, param_index=3)
    b = gradient_variance(StronglyEntanglingLayers(2), 3, num_samples=40, seed=7, param_index=3,
                          diff_method="parameter-shift")
    assert np.isclose(a["variance"], b["variance"])
    assert a["gradients"].shape == (40, 1)
