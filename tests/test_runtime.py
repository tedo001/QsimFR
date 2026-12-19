import numpy as np
import pytest

from qsimfr import QCircuit, X, Y, Z, expval, probs, state
from qsimfr.ir.measurements import counts
from qsimfr.runtime import (
    BudgetExceededError,
    HybridExecutor,
    Pipeline,
    ShotBudget,
    available_devices,
    get_device,
    project_to_simplex,
    qkernel,
)


def ansatz(qc, x, w, layers=1):
    for _ in range(layers):
        qc.ry(x[0], 0).ry(x[1], 1)
        qc.cx(0, 1)
        qc.rz(w[0] * x[0], 1).rx(np.cos(w[1]), 0)
        qc.crz(w[0] - w[1], 0, 1)
    return expval(Z(0) @ Z(1) + 0.4 * X(0)), expval(Y(1)), probs([1])


def _dense(x, w, layers=1):
    qc = QCircuit(2)
    for _ in range(layers):
        qc.ry(x[0], 0).ry(x[1], 1).cx(0, 1)
        qc.rz(w[0] * x[0], 1).rx(np.cos(w[1]), 0).crz(w[0] - w[1], 0, 1)
    psi = qc.to_matrix()[:, 0]
    o1 = (Z(0) @ Z(1) + 0.4 * X(0)).to_matrix(2)
    o2 = Y(1).to_matrix(2)
    p = np.abs(psi.reshape(2, 2)) ** 2
    return np.real(psi.conj() @ o1 @ psi), np.real(psi.conj() @ o2 @ psi), p.sum(0)


def test_kernel_matches_dense_reference():
    k = qkernel(ansatz, num_qubits=2)
    x, w = np.array([0.3, -0.8]), np.array([1.1, 0.4])
    a, b, p = k(x, w)
    ra, rb, rp = _dense(x, w)
    assert a == pytest.approx(ra) and b == pytest.approx(rb) and np.allclose(p, rp)
    a3, *_ = k(x, w, layers=3)
    assert a3 == pytest.approx(_dense(x, w, 3)[0])


def test_kernel_traces_once_per_shape():
    calls = []

    def f(qc, x):
        calls.append(1)
        qc.rx(x, 0)
        return expval(Z(0))

    k = qkernel(f, num_qubits=1)
    for v in np.linspace(0, 1, 5):
        assert k(float(v)) == pytest.approx(np.cos(v))
    assert len(calls) == 1


def test_batched_kernel_arguments():
    k = qkernel(ansatz, num_qubits=2, batch_args=("x",))
    xs = np.random.default_rng(0).uniform(-1, 1, (7, 2))
    w = np.array([0.2, -0.5])
    a, b, p = k(xs, w)
    assert a.shape == (7,) and p.shape == (7, 2)
    for i in range(7):
        assert a[i] == pytest.approx(_dense(xs[i], w)[0])


def test_kernel_jacobian_matches_finite_differences():
    k = qkernel(ansatz, num_qubits=2)
    x, w = np.array([0.3, -0.8]), np.array([1.1, 0.4])

    def flat(xx, ww):
        a, b, p = k(xx, ww)
        return np.concatenate([[a, b], p])

    J = k.jacobian(x, w)
    h = 1e-6
    for name, val in (("x", x), ("w", w)):
        fd = np.stack([(flat(*(((val + h * e) if name == "x" else x), ((val + h * e) if name == "w" else w)))
                        - flat(*(((val - h * e) if name == "x" else x), ((val - h * e) if name == "w" else w))))
                       / (2 * h) for e in np.eye(2)], axis=-1)
        assert np.allclose(J[name], fd, atol=1e-7)


def test_kernel_exports():
    k = qkernel(ansatz, num_qubits=2)
    x, w = np.array([0.3, -0.8]), np.array([1.1, 0.4])
    qasm = k.to_openqasm3(x, w)
    assert "OPENQASM 3" in qasm and "input" not in qasm
    sym = k.to_openqasm3(x, w, symbolic=True)
    assert "input float[64] x_0;" in sym or "x[0]" in sym
    assert "RY" in k.draw(x, w) or "ry" in k.draw(x, w).lower()


def test_executor_shots_and_state():
    ex = HybridExecutor("sim.statevector", shots=3000, seed=1)
    qc = QCircuit(2)
    qc.h(0).cx(0, 1)
    c = ex.run(qc, counts())
    assert sum(c.values()) == 3000 and set(c) <= {"00", "11"}
    exact = HybridExecutor("sim.statevector")
    psi = exact.run(qc, state())
    assert np.allclose(np.abs(psi) ** 2, [0.5, 0, 0, 0.5])
    assert exact.stats.executions == 1


def test_devices_registry():
    assert {"sim.statevector", "sim.density", "qpu.mock", "qpu.openqasm"} <= set(available_devices())
    with pytest.raises(ValueError):
        get_device("does.not.exist")
    d = get_device("sim.density")
    assert get_device(d) is d


def test_pipeline_partitions_classical_and_quantum_stages():
    k = qkernel(lambda qc, x: (qc.ry(x[0], 0).ry(x[1], 1).cz(0, 1), expval(Z(0) + Z(1)))[1], num_qubits=2)
    pipe = Pipeline([lambda v: np.tanh(v) * np.pi, k, lambda e: 2 * e], names=["scale", "circuit", "post"])
    out = pipe(np.array([0.2, 0.5]))
    a = np.tanh(np.array([0.2, 0.5])) * np.pi
    assert out == pytest.approx(2 * (np.cos(a[0]) + np.cos(a[1])))
    assert [k for _, k, _ in pipe.last_timings] == ["classical", "quantum", "classical"]


def test_shot_budget():
    b = ShotBudget(total=1000, per_circuit_max=600)
    b.consume(400)
    assert b.remaining == 600
    with pytest.raises(BudgetExceededError):
        b.consume(700)
    alloc = ShotBudget(min_shots=10).allocate([3.0, 1.0, 0.0], 400)
    assert sum(alloc) == 400 and alloc[0] > alloc[1] > alloc[2] >= 10


def test_simplex_projection():
    v = np.array([[0.7, 0.5, -0.1, -0.1], [0.25, 0.25, 0.25, 0.25]])
    p = project_to_simplex(v)
    assert np.allclose(p.sum(1), 1) and (p >= 0).all()
    assert np.allclose(p[1], v[1])
    # closest point: brute-force check on a grid for the first row
    best = min((np.linalg.norm(v[0] - q), tuple(q)) for q in
               (np.array([a, b, c, 1 - a - b - c]) for a in np.linspace(0, 1, 21) for b in np.linspace(0, 1, 21)
                for c in np.linspace(0, 1, 21) if a + b + c <= 1 + 1e-12))
    assert np.linalg.norm(v[0] - p[0]) <= best[0] + 1e-9
