import numpy as np
import pytest

from qsimfr import Hermitian, Param, QCircuit, X, Y, Z, expval, state
from qsimfr.ir.measurements import BitCounts, counts, density_matrix, sample, var
from qsimfr.simulators import (
    DensityMatrixSimulator,
    StatevectorSimulator,
    compile_circuit,
    partial_trace,
)
from qsimfr.simulators._engine import BranchLimitError

from ._util import haar_unitary, random_circuit

FIDELITY_TOL = 1e-10


def _fidelity(a, b):
    return abs(np.vdot(a, b)) ** 2


@pytest.mark.parametrize("n", [1, 2, 3, 5, 7])
def test_statevector_matches_dense_unitary(n):
    for seed in range(3):
        qc = random_circuit(n, 12 * n, seed=seed)
        psi = StatevectorSimulator().statevector(qc)
        ref = qc.to_matrix()[:, 0]
        assert _fidelity(psi, ref) > 1 - FIDELITY_TOL
        assert np.allclose(psi, ref, atol=1e-10)  # including the global phase


@pytest.mark.torch
@pytest.mark.parametrize("n", [2, 4, 6])
def test_torch_backend_matches_numpy(n):
    qc = random_circuit(n, 10 * n, seed=n)
    a = StatevectorSimulator("numpy").statevector(qc)
    b = StatevectorSimulator("torch").statevector(qc).numpy()
    assert _fidelity(a, b) > 1 - FIDELITY_TOL


def test_global_phase_is_part_of_the_state():
    qc = QCircuit(1)
    qc.x(0)
    qc.global_phase = np.pi / 3
    psi = StatevectorSimulator().statevector(qc)
    assert np.allclose(psi, [0, np.exp(1j * np.pi / 3)])


def test_batched_parameters_equal_individual_runs():
    t, u = Param("t"), Param("u")
    qc = QCircuit(3)
    qc.h(0).ry(t, 1).cx(0, 2).crz(u * 2, 1, 2).rx(t - u, 0)
    ts = np.linspace(-1, 1, 6)
    us = np.linspace(0.3, 2, 6)
    sim = StatevectorSimulator()
    batch = sim.statevector(qc, {t: ts, u: us})
    assert batch.shape == (6, 8)
    for i in range(6):
        ref = qc.bind({t: ts[i], u: us[i]}).to_matrix()[:, 0]
        assert _fidelity(batch[i], ref) > 1 - FIDELITY_TOL
    # scalars broadcast against a batch
    mixed = sim.statevector(qc, {t: ts, u: 0.5})
    assert mixed.shape == (6, 8)


@pytest.mark.parametrize("sim_cls", [StatevectorSimulator, DensityMatrixSimulator])
def test_expectation_values_match_dense_algebra(sim_cls, rng):
    n = 4
    qc = random_circuit(n, 40, seed=5)
    psi = qc.to_matrix()[:, 0]
    obs = 0.7 * X(0) @ Y(2) - 1.3 * Z(1) @ Z(3) + 0.2 * Y(0) @ X(1) @ Z(2) + 0.5
    exact = float(np.real(psi.conj() @ obs.to_matrix(n) @ psi))
    sim = sim_cls()
    assert sim.expval(qc, obs) == pytest.approx(exact, abs=1e-10)
    H = haar_unitary(4, rng)
    H = H + H.conj().T
    herm = Hermitian(H, [3, 1])
    ref = float(np.real(psi.conj() @ herm.to_matrix(n) @ psi))
    assert sim.expval(qc, herm) == pytest.approx(ref, abs=1e-10)
    v = sim.run(qc, var(obs))
    ref_var = float(np.real(psi.conj() @ obs.to_matrix(n) @ obs.to_matrix(n) @ psi)) - exact**2
    assert v == pytest.approx(ref_var, abs=1e-9)


def test_probability_wire_order():
    qc = QCircuit(3)
    qc.x(2)
    sim = StatevectorSimulator()
    assert np.allclose(sim.probabilities(qc, [0, 2]), [0, 1, 0, 0])
    assert np.allclose(sim.probabilities(qc, [2, 0]), [0, 0, 1, 0])
    assert np.allclose(sim.probabilities(qc), np.eye(8)[1])


def test_density_matrix_of_pure_circuit_and_trace():
    qc = random_circuit(4, 30, seed=9)
    psi = qc.to_matrix()[:, 0]
    rho = DensityMatrixSimulator().density_matrix(qc)
    assert np.trace(rho).real == pytest.approx(1, abs=1e-12)
    assert np.allclose(rho, np.outer(psi, psi.conj()), atol=1e-10)
    red = DensityMatrixSimulator().density_matrix(qc, wires=[2, 0])
    assert np.allclose(red, partial_trace(np.outer(psi, psi.conj()), [2, 0], 4), atol=1e-10)
    red_sv = StatevectorSimulator().run(qc, density_matrix([2, 0]))
    assert np.allclose(red, red_sv, atol=1e-10)


def _teleport(theta, phi):
    qc = QCircuit(3, 2)
    qc.ry(theta, 0).rz(phi, 0)
    qc.h(1).cx(1, 2)
    qc.cx(0, 1).h(0)
    qc.measure(0, 0).measure(1, 1)
    with qc.if_test((1, 1)):
        qc.x(2)
    with qc.if_test((0, 1)):
        qc.z(2)
    return qc


@pytest.mark.parametrize("sim_cls", [StatevectorSimulator, DensityMatrixSimulator])
def test_teleportation_with_feed_forward(sim_cls):
    theta, phi = 1.1, -0.4
    qc = _teleport(theta, phi)
    target = QCircuit(1)
    target.ry(theta, 0).rz(phi, 0)
    psi = target.to_matrix()[:, 0]
    rho = sim_cls().run(qc, density_matrix([2]))
    assert np.trace(rho).real == pytest.approx(1, abs=1e-12)
    assert float(np.real(psi.conj() @ rho @ psi)) > 1 - FIDELITY_TOL
    # every measurement record is equally likely
    dist = sim_cls().bit_counts(qc)
    assert set(dist) == {"00", "01", "10", "11"}
    assert all(v == pytest.approx(0.25) for v in dist.values())


def test_state_requires_a_single_branch():
    qc = QCircuit(2, 1)
    qc.h(0).measure(0, 0)
    qc.cx(0, 1)
    with pytest.raises(ValueError):
        StatevectorSimulator().run(qc, state())


def test_reset_and_register_conditions():
    qc = QCircuit(2)
    c = qc.add_creg("c", 2)
    qc.h(0).h(1).measure(0, c[0]).measure(1, c[1])
    with qc.if_test(("c", 3)):
        qc.x(0)
    qc.reset(1)
    p = StatevectorSimulator().probabilities(qc)
    # q1 is reset to 0; q0 stays 1 only for the record (1, 0): "11" flips it back to 0
    assert p[1] == pytest.approx(0) and p[3] == pytest.approx(0)
    assert p[0] == pytest.approx(0.75) and p[2] == pytest.approx(0.25)
    dm = DensityMatrixSimulator().probabilities(qc)
    assert np.allclose(p, dm)


def test_terminal_measurements_are_deferred():
    qc = QCircuit(3, 3)
    qc.h(0).cx(0, 1).cx(1, 2).measure_all(add_bits=False)
    prog = compile_circuit(qc)
    assert prog.is_unitary and len(prog.final_measurements) == 3
    dist = StatevectorSimulator().bit_counts(qc)
    assert dist == pytest.approx({"000": 0.5, "111": 0.5})


def test_shot_sampling(rng):
    qc = QCircuit(2, 2)
    qc.h(0).cx(0, 1).measure_all(add_bits=False)
    sim = StatevectorSimulator(seed=1)
    cnt = sim.bit_counts(qc, shots=2000)
    assert sum(cnt.values()) == 2000 and set(cnt) <= {"00", "11"}
    smp = sim.run(qc, sample([0, 1]), shots=50)
    assert smp.shape == (50, 2) and np.all(smp[:, 0] == smp[:, 1])
    est = sim.run(qc, expval(X(0) @ X(1) + Z(0)), shots=4000)
    assert est == pytest.approx(1.0, abs=0.06)
    c = sim.run(qc, counts([1]), shots=100)
    assert sum(c.values()) == 100


def test_branch_limit_and_trajectory_fallback():
    n = 3
    qc = QCircuit(n, 12)
    for k in range(12):
        qc.h(k % n).measure(k % n, k)
    small = StatevectorSimulator(max_branches=64)
    with pytest.raises(BranchLimitError):
        small.bit_counts(qc)
    cnt = small.bit_counts(qc, shots=500)  # falls back to trajectories
    assert sum(cnt.values()) == 500


def test_initial_state(rng):
    qc = QCircuit(2)
    qc.cx(0, 1)
    psi0 = haar_unitary(4, rng)[:, 0]
    out = StatevectorSimulator().run(qc, state(), initial_state=psi0)
    assert np.allclose(out, qc.to_matrix() @ psi0)
    rho = DensityMatrixSimulator().run(qc, density_matrix(), initial_state=psi0)
    ref = qc.to_matrix() @ psi0
    assert np.allclose(rho, np.outer(ref, ref.conj()))


def test_probs_are_normalised_for_mixed_ensembles():
    qc = QCircuit(2, 1)
    qc.h(0).measure(0, 0)
    with qc.if_test((0, 1)):
        qc.ry(0.7, 1)
    for sim in (StatevectorSimulator(), DensityMatrixSimulator()):
        p = sim.probabilities(qc)
        assert p.sum() == pytest.approx(1)
        assert sim.run(qc, BitCounts()) == pytest.approx({"0": 0.5, "1": 0.5})
