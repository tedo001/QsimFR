import numpy as np
import pytest

from qsimfr import QCircuit, Z
from qsimfr.simulators import DensityMatrixSimulator, NoiseModel
from qsimfr.simulators.mitigation import (
    depolarizing_quasi_probabilities,
    exponential_extrapolate,
    fold_gates_at_random,
    fold_gates_from_left,
    fold_global,
    linear_extrapolate,
    pec,
    polynomial_extrapolate,
    richardson_extrapolate,
    zne,
)

from ._util import assert_equiv_up_to_phase, random_circuit


def _body_and_measure():
    qc = random_circuit(3, 12, seed=4)
    qc.measure_all()
    return qc


def _unitary_part(qc):
    u = QCircuit(qc.num_qubits)
    for ins in qc.data:
        if ins.name not in ("measure",):
            u.append(ins)
    return u


@pytest.mark.parametrize("scale", [1, 1.5, 3, 4.2, 5])
def test_folding_preserves_the_ideal_circuit(scale):
    qc = _body_and_measure()
    for folded in (fold_global(qc, scale), fold_gates_at_random(qc, scale, seed=1), fold_gates_from_left(qc, scale)):
        assert_equiv_up_to_phase(_unitary_part(folded).to_matrix(), _unitary_part(qc).to_matrix())
        assert folded.data[-1].name == "measure"
        n0 = sum(1 for i in qc.data if i.name != "measure")
        n1 = sum(1 for i in folded.data if i.name != "measure")
        assert abs(n1 / n0 - scale) <= 2 / n0 + 1e-9


def test_extrapolators():
    s = np.array([1.0, 2.0, 3.0, 4.0])
    poly = 0.3 - 0.2 * s + 0.05 * s**2 - 0.01 * s**3
    assert richardson_extrapolate(s, poly) == pytest.approx(0.3)
    assert polynomial_extrapolate(s, 0.3 - 0.2 * s + 0.05 * s**2, order=2) == pytest.approx(0.3)
    assert linear_extrapolate(s, 1 - 0.1 * s) == pytest.approx(1.0)
    expo = 0.1 + 0.8 * np.exp(-0.3 * s)
    assert exponential_extrapolate(s, expo) == pytest.approx(0.9, abs=1e-6)
    assert exponential_extrapolate(s, 0.8 * np.exp(-0.3 * s), asymptote=0.0) == pytest.approx(0.8)


def _noisy_executor(nm, obs):
    sim = DensityMatrixSimulator(noise_model=nm)
    return lambda c: sim.expval(c, obs)


def test_zne_reduces_error_under_depolarizing_noise():
    qc = QCircuit(2)
    qc.ry(0.6, 0).cx(0, 1).rx(0.3, 1).cx(0, 1).ry(-0.2, 0).cx(1, 0)
    obs = Z(0) @ Z(1)
    ideal = DensityMatrixSimulator().expval(qc, obs)
    nm = NoiseModel.depolarizing(0.01, 0.04)
    ex = _noisy_executor(nm, obs)
    noisy = ex(qc)
    for folding in ("global", "random", "left"):
        res = zne(ex, qc, scales=(1, 3, 5), folding=folding, extrapolation="richardson", seed=0)
        assert abs(res.value - ideal) < 0.35 * abs(noisy - ideal)
    res = zne(ex, qc, scales=(1, 2, 3, 4), extrapolation="exponential", asymptote=0.0)
    assert abs(res.value - ideal) < 0.2 * abs(noisy - ideal)


def test_depolarizing_inverse_quasi_probabilities():
    from qsimfr.simulators import depolarizing

    for n, p in [(1, 0.05), (2, 0.1)]:
        qp = depolarizing_quasi_probabilities(p, n)
        assert sum(qp.values()) == pytest.approx(1)
        # composing the channel with its quasi-inverse gives the identity map
        from qsimfr.simulators.channels import pauli_matrices

        P = pauli_matrices(n)
        ch = depolarizing(p, n)
        rng = np.random.default_rng(0)
        a = rng.normal(size=(2**n, 2**n)) + 1j * rng.normal(size=(2**n, 2**n))
        rho = a @ a.conj().T
        rho /= np.trace(rho)
        noisy = ch.apply(rho)
        undone = sum(q * P[w] @ noisy @ P[w].conj().T for w, q in qp.items())
        assert np.allclose(undone, rho, atol=1e-12)


def test_pec_is_unbiased():
    qc = QCircuit(2)
    qc.ry(0.9, 0).cx(0, 1).ry(0.4, 1)
    obs = Z(0) + Z(0) @ Z(1)
    ideal = DensityMatrixSimulator().expval(qc, obs)
    p1, p2 = 0.02, 0.06
    ex = _noisy_executor(NoiseModel.depolarizing(p1, p2), obs)
    noisy = ex(qc)
    res = pec(ex, qc, p1, p2, num_samples=1500, seed=3)
    assert res.gamma > 1
    assert abs(res.value - ideal) < 4 * res.std_error + 1e-3
    assert abs(res.value - ideal) < abs(noisy - ideal)


def test_folding_rejects_mid_circuit_measurements():
    qc = QCircuit(1, 1)
    qc.h(0).measure(0, 0).x(0)
    with pytest.raises(ValueError):
        fold_global(qc, 3)
