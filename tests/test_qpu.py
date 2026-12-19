import json
import math

import numpy as np
import pytest

from qsimfr import QCircuit, X, Z, expval, probs, state, to_openqasm3
from qsimfr.ir.measurements import BitCounts, counts, sample
from qsimfr.runtime import (
    BudgetExceededError,
    DeviceCalibration,
    HybridExecutor,
    JobQueue,
    MockQPUBackend,
    NoisyHardwareEmulator,
    QPUError,
    ShotBudget,
    get_device,
    qkernel,
    serve_rest,
)

from ._util import assert_on_coupling_map


def _ghz(n):
    qc = QCircuit(n, n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    for i in range(n):
        qc.measure(i, i)
    return qc


def _tv(p: dict, q: dict) -> float:
    keys = set(p) | set(q)
    sp, sq = sum(p.values()), sum(q.values())
    return 0.5 * sum(abs(p.get(k, 0) / sp - q.get(k, 0) / sq) for k in keys)


@pytest.mark.parametrize("topology,kw", [("linear", {"num_qubits": 5}), ("ring", {"num_qubits": 6}),
                                         ("grid", {"rows": 2, "cols": 3}), ("heavy_hex", {"rows": 1, "cols": 1})])
def test_ideal_emulator_reproduces_exact_distribution(topology, kw):
    cal = DeviceCalibration.synthetic(topology, quality=0.0, **kw)
    emu = NoisyHardwareEmulator(cal, seed=1)
    qc = _ghz(4)
    qc.data.insert(4, qc.data[0].__class__(qc.data[0].gate, (3,), ()))  # extra h on the last qubit
    res = emu.run(to_openqasm3(qc), shots=20000)
    from qsimfr.simulators import StatevectorSimulator

    exact = StatevectorSimulator().bit_counts(qc)
    assert _tv(res.counts, exact) < 0.02
    assert_on_coupling_map(res.compiled, cal.coupling_map)
    assert len(res.active_qubits) <= cal.num_qubits


def test_noise_lowers_ghz_fidelity_and_respects_quality():
    qc = _ghz(4)
    good = NoisyHardwareEmulator(DeviceCalibration.synthetic("linear", 5, quality=1.0), seed=2).run(qc, 8000)
    bad = NoisyHardwareEmulator(DeviceCalibration.synthetic("linear", 5, quality=6.0), seed=2).run(qc, 8000)

    def pop(c):
        return (c.get("0000", 0) + c.get("1111", 0)) / sum(c.values())

    assert 0.4 < pop(bad.counts) < pop(good.counts) < 1.0
    assert pop(good.counts) > 0.85
    assert good.method == "density"


def test_physical_programs_skip_compilation():
    cal = DeviceCalibration.synthetic("linear", 4, quality=0.0)
    src = "OPENQASM 3.0;\nbit[2] c;\nx $2;\ncx $2, $3;\nc[0] = measure $2;\nc[1] = measure $3;\n"
    res = NoisyHardwareEmulator(cal).run(src, 100)
    assert res.counts == {"11": 100}
    assert res.active_qubits == [2, 3]
    assert res.compiled.metadata.get("physical")


def test_calibration_round_trip():
    cal = DeviceCalibration.synthetic("heavy_hex", rows=1, cols=1, seed=3)
    back = DeviceCalibration.from_dict(cal.to_dict())
    assert back.to_dict() == cal.to_dict()
    nm = cal.noise_model()
    assert nm.readout and nm.relaxation and nm.rules


def _model(qc, x):
    qc.ry(x[0], 0).ry(x[1], 1).cx(0, 1).rx(x[0] * x[1], 2).cz(1, 2)
    return expval(Z(0) @ Z(1) + 0.5 * X(2) + 0.2), probs([0, 2]), counts([1])


@pytest.mark.parametrize("topology", ["linear", "grid", "heavy_hex"])
def test_qpu_device_estimates(topology):
    x = np.array([0.4, -1.1])
    exact_e, exact_p = qkernel(lambda qc, x: _model(qc, x)[:2], num_qubits=3)(x)
    k = qkernel(_model, num_qubits=3, device="qpu.mock", topology=topology, quality=0.0, shots=20000, seed=4)
    e, p, c = k(x)
    assert e == pytest.approx(exact_e, abs=0.03)
    assert np.allclose(p, exact_p, atol=0.02)
    assert sum(c.values()) == 20000


def test_qpu_device_batches_and_gradients():
    x = np.array([[0.4, -1.1], [1.0, 0.2], [-0.3, 0.5]])
    k_exact = qkernel(lambda qc, x: _model(qc, x)[0], num_qubits=3, batch_args=("x",))
    k = qkernel(lambda qc, x: _model(qc, x)[0], num_qubits=3, batch_args=("x",), device="qpu.mock", quality=0.0,
                shots=40000, seed=5)
    assert np.allclose(k(x), k_exact(x), atol=0.03)
    g = k.jacobian(x[:1])["x"]
    g_ref = k_exact.jacobian(x[:1])["x"]
    assert g.shape == (1, 1, 2)
    assert np.allclose(g, g_ref, atol=0.06)


def test_qpu_rejects_state_and_supports_samples():
    dev = get_device("qpu.mock", shots=64, seed=1)
    ex = HybridExecutor(dev)
    qc = QCircuit(2)
    qc.x(1)
    with pytest.raises(QPUError):
        ex.run(qc, state())
    s = ex.run(qc, sample())
    assert s.shape == (64, 2)


def test_readout_mitigation_improves_estimates():
    qc = QCircuit(3)
    qc.x(0).x(2)
    obs = Z(0) + Z(1) + Z(2)
    raw = HybridExecutor(get_device("qpu.mock", num_qubits=5, shots=30000, seed=5, quality=3.0)).run(qc, expval(obs))
    for mode in (True, "full"):
        dev = get_device("qpu.mock", num_qubits=5, shots=30000, seed=5, quality=3.0, mitigate_readout=mode)
        mit = HybridExecutor(dev).run(qc, expval(obs))
        assert abs(mit + 1) < 0.5 * abs(raw + 1)


def test_shot_budget_and_weighted_allocation():
    budget = ShotBudget(total=10_000)
    dev = get_device("qpu.mock", shots=1000, seed=1, budget=budget, shot_allocation="weighted", quality=0.0)
    qc = QCircuit(2)
    qc.h(0).cx(0, 1)
    obs = 3.0 * Z(0) @ Z(1) + 1.0 * X(0) @ X(1) + 0.1 * Z(0) @ X(1)
    val = HybridExecutor(dev).run(qc, expval(obs))
    assert val == pytest.approx(4.0, abs=0.25)
    assert budget.used == 3000
    shots_per_group = sorted(n for _, n in budget.history)
    assert shots_per_group[-1] > shots_per_group[0]
    with pytest.raises(BudgetExceededError):
        HybridExecutor(get_device("qpu.mock", shots=1000, budget=ShotBudget(total=1500))).run(qc, expval(obs))


def test_job_queue_retries_failures():
    backend = MockQPUBackend(failure_rate=0.4, seed=11)
    q = JobQueue(backend, retries=8, max_concurrency=4)
    progs = [(to_openqasm3(_ghz(2)), 100)] * 12
    jobs = q.run(progs)
    assert all(sum(j.counts.values()) == 100 for j in jobs)
    assert q.stats["retried"] > 0 and q.stats["completed"] == 12


def test_rest_transport_end_to_end():
    backend = MockQPUBackend(NoisyHardwareEmulator(DeviceCalibration.synthetic("grid", rows=2, cols=2, quality=0.0),
                                                   seed=1), seed=1)
    server, url = serve_rest(backend, token="secret")
    try:
        dev = get_device("qpu.openqasm", url=url, token="secret", shots=4000, seed=2)
        assert dev.target.coupling_map.num_qubits == 4
        qc = QCircuit(2)
        qc.h(0).cx(0, 1)
        e, c = HybridExecutor(dev).run(qc, [expval(Z(0) @ Z(1)), counts()])
        assert e == pytest.approx(1.0) and set(c) == {"00", "11"}
        bad = get_device("qpu.openqasm", url=url, token="wrong", shots=10)
        with pytest.raises(QPUError, match="401"):
            _ = bad.target
    finally:
        server.shutdown()


def test_grpc_transport_end_to_end():
    pytest.importorskip("grpc")
    from qsimfr.runtime import serve_grpc

    backend = MockQPUBackend(NoisyHardwareEmulator(DeviceCalibration.synthetic("linear", 3, quality=0.0)), seed=1)
    server, address = serve_grpc(backend)
    try:
        dev = get_device("qpu.openqasm", transport="grpc", address=address, shots=500)
        qc = _ghz(3)
        res = HybridExecutor(dev).run(qc, BitCounts())
        assert set(res) == {"000", "111"} and sum(res.values()) == 500
    finally:
        server.stop(0)


def test_emulator_with_feed_forward():
    qc = QCircuit(2, 2)
    qc.h(0).measure(0, 0)
    with qc.if_test((0, 1)):
        qc.x(1)
    qc.measure(1, 1)
    cal = DeviceCalibration.synthetic("linear", 3, quality=0.0)
    res = NoisyHardwareEmulator(cal, seed=3).run(to_openqasm3(qc), 4000)
    assert set(res.counts) == {"00", "11"}


def test_ideal_calibration_is_strict_json():
    cal = DeviceCalibration.synthetic("linear", 3, quality=0.0)
    assert all(math.isinf(t) for t in cal.t1)
    doc = json.loads(json.dumps(cal.to_dict(), allow_nan=False))
    assert doc["t1"] == [None, None, None]
    back = DeviceCalibration.from_dict(doc)
    assert all(math.isinf(t) for t in back.t1 + back.t2)
