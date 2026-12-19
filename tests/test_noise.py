import math

import numpy as np
import pytest

from qsimfr import QCircuit, X, Z
from qsimfr.simulators import (
    DensityMatrixSimulator,
    KrausChannel,
    LindbladSolver,
    NoiseModel,
    ReadoutError,
    StatevectorSimulator,
    amplitude_damping,
    apply_readout,
    bit_flip,
    depolarizing,
    generalized_amplitude_damping,
    pauli_channel,
    phase_damping,
    reset_channel,
    thermal_relaxation,
)

from ._util import random_circuit

CHANNELS = [
    depolarizing(0.1), depolarizing(0.2, 2), amplitude_damping(0.3), phase_damping(0.4),
    generalized_amplitude_damping(0.2, 0.1), thermal_relaxation(50e-6, 70e-6, 2e-6), bit_flip(0.05),
    pauli_channel({"X": 0.02, "Y": 0.03, "Z": 0.01}), reset_channel(0.9),
]


@pytest.mark.parametrize("ch", CHANNELS, ids=lambda c: c.name)
def test_channels_are_cptp(ch):
    d = 2**ch.num_qubits
    total = sum(k.conj().T @ k for k in ch.operators)
    assert np.allclose(total, np.eye(d))
    # Choi matrix is positive semidefinite
    choi = sum(np.outer(k.reshape(-1), k.reshape(-1).conj()) for k in ch.operators)
    assert np.linalg.eigvalsh(choi).min() > -1e-12


def test_non_trace_preserving_operators_are_rejected():
    with pytest.raises(ValueError):
        KrausChannel([np.diag([1.0, 0.5])])
    with pytest.raises(ValueError):
        thermal_relaxation(10e-6, 30e-6, 1e-6)  # T2 > 2 T1


def test_depolarizing_pauli_transfer_matrix():
    p = 0.12
    R = depolarizing(p).ptm()
    assert np.allclose(R, np.diag([1] + [1 - 4 * p / 3] * 3))
    R2 = depolarizing(p, 2).ptm()
    assert np.allclose(np.diag(R2)[1:], 1 - 16 * p / 15)


def test_thermal_relaxation_rates():
    t1, t2, t = 80e-6, 60e-6, 25e-6
    ch = thermal_relaxation(t1, t2, t)
    rho1 = ch.apply(np.diag([0, 1.0]).astype(complex))
    assert rho1[1, 1].real == pytest.approx(math.exp(-t / t1))
    plus = np.full((2, 2), 0.5, dtype=complex)
    out = ch.apply(plus)
    assert abs(out[0, 1]) == pytest.approx(0.5 * math.exp(-t / t2))


@pytest.mark.parametrize("ch", CHANNELS[:8], ids=lambda c: c.name)
def test_trace_is_preserved_in_noisy_simulation(ch):
    nm = NoiseModel()
    nm.add_gate_error(ch, None if ch.num_qubits == 1 else None)
    nm.add_relaxation(40e-6, 50e-6, range(4))
    nm.add_readout_error(ReadoutError(0.02, 0.05), range(4))
    qc = random_circuit(4, 30, seed=2)
    qc.measure_all()
    sim = DensityMatrixSimulator(noise_model=nm)
    from qsimfr.ir.measurements import density_matrix

    rho = sim.run(qc, density_matrix())
    assert np.trace(rho).real == pytest.approx(1, abs=1e-10)
    assert np.allclose(rho, rho.conj().T, atol=1e-12)
    assert np.linalg.eigvalsh(rho).min() > -1e-10
    assert sum(sim.bit_counts(qc).values()) == pytest.approx(1)


def test_trajectories_agree_with_exact_density():
    nm = NoiseModel.depolarizing(0.03, 0.08)
    nm.add_gate_error(amplitude_damping(0.05), ["h"])
    qc = QCircuit(3)
    qc.h(0).cx(0, 1).ry(0.4, 2).cx(1, 2).h(2)
    obs = Z(0) @ Z(1) + 0.5 * X(2) + Z(2)
    exact = DensityMatrixSimulator(noise_model=nm).expval(qc, obs)
    est = StatevectorSimulator(noise_model=nm, seed=4, trajectories=20000).expval(qc, obs)
    assert est == pytest.approx(exact, abs=0.03)


def test_readout_errors():
    p = np.array([1.0, 0.0])
    out = apply_readout(p, [ReadoutError(0.1, 0.2)])
    assert np.allclose(out, [0.9, 0.1])
    nm = NoiseModel().add_readout_error(ReadoutError(0.0, 0.25), [0])
    qc = QCircuit(1, 1)
    qc.x(0).measure(0, 0)
    assert DensityMatrixSimulator(noise_model=nm).bit_counts(qc) == pytest.approx({"0": 0.25, "1": 0.75})
    # a mid-circuit record with a readout error steers feed-forward
    qc2 = QCircuit(2, 1)
    qc2.x(0).measure(0, 0)
    with qc2.if_test((0, 1)):
        qc2.x(1)
    p1 = DensityMatrixSimulator(noise_model=nm).probabilities(qc2, [1])
    assert p1 == pytest.approx([0.25, 0.75])


def test_idle_relaxation_follows_the_schedule():
    t1 = 20e-6
    nm = NoiseModel(gate_durations={"sx": 1e-6})
    nm.add_relaxation(t1, 2 * t1, [0, 1])
    qc = QCircuit(2)
    qc.x(0)  # 35 ns default
    for _ in range(10):
        qc.sx(1)  # qubit 0 idles for 10 us while qubit 1 works
    p_excited = DensityMatrixSimulator(noise_model=nm).probabilities(qc, [0])[1]
    # 35 ns during the x gate, then idle until qubit 1 finishes at 10 us
    expected = math.exp(-10e-6 / t1)
    assert p_excited == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# Lindblad
# ---------------------------------------------------------------------------
SM = np.array([[0, 1], [0, 0]], dtype=complex)  # |0><1|: decay |1> -> |0>


def test_lindblad_decay_matches_amplitude_damping():
    gamma, t = 0.7, 1.3
    solver = LindbladSolver(np.zeros((2, 2)), [SM], rates=[gamma])
    rho0 = np.diag([0, 1.0]).astype(complex)
    res = solver.evolve(rho0, [0, t / 2, t], e_ops=[np.diag([0, 1.0])])
    assert res.expect[0, -1] == pytest.approx(math.exp(-gamma * t), rel=1e-7)
    kraus = amplitude_damping(1 - math.exp(-gamma * t)).apply(rho0)
    assert np.allclose(res.states[-1], kraus, atol=1e-8)
    assert all(np.trace(s).real == pytest.approx(1, abs=1e-9) for s in res.states)


def test_lindblad_rk45_vs_expm_and_steady_state():
    omega, gamma = 1.4, 0.5
    H = 0.5 * omega * np.array([[0, 1], [1, 0]], dtype=complex)
    solver = LindbladSolver(H, [SM], rates=[gamma])
    rho0 = np.diag([1.0, 0]).astype(complex)
    times = np.linspace(0, 6, 7)
    a = solver.evolve(rho0, times, method="rk45")
    b = solver.evolve(rho0, times, method="expm")
    for s1, s2 in zip(a.states, b.states):
        assert np.allclose(s1, s2, atol=1e-6)
    ss = solver.steady_state()
    late = solver.evolve(rho0, [0, 200], method="expm").states[-1]
    assert np.allclose(ss, late, atol=1e-8)
    # analytic steady-state excited population of a resonantly driven, damped qubit
    s = omega**2 / gamma**2
    assert ss[1, 1].real == pytest.approx(s / (1 + 2 * s), rel=1e-6)


def test_lindblad_time_dependent_hamiltonian():
    # a pi pulse with a time-dependent drive amplitude Omega(t) = pi/T * 2 sin^2(pi t / T)
    T = 2.0

    def H(t):
        amp = 2 * np.pi / T * np.sin(np.pi * t / T) ** 2
        return 0.5 * amp * np.array([[0, 1], [1, 0]], dtype=complex)

    res = LindbladSolver(H).evolve(np.diag([1.0, 0]), [0, T], e_ops=[np.diag([0.0, 1.0])])
    assert res.expect[0, -1] == pytest.approx(1.0, abs=1e-6)
