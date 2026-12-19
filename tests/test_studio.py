"""Studio: service functions, HTTP API, the open QPU protocol and graph layouts."""

import socket
import threading
import time

import numpy as np
import pytest

from qsimfr import QCircuit
from qsimfr.studio import service
from qsimfr.studio.service import StudioError

BELL_THETA = {
    "qregs": [["q", 3]],
    "cregs": [],
    "ops": [
        {"type": "gate", "name": "h", "qubits": [0], "params": []},
        {"type": "gate", "name": "cx", "qubits": [0, 1], "params": []},
        {"type": "gate", "name": "ry", "qubits": [2], "params": ["theta"]},
        {"type": "gate", "name": "rx", "qubits": [0], "params": ["0.5*theta"]},
    ],
}

MID_CIRCUIT = """OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
h q[0];
c[0] = measure q[0];
if (c[0]) { x q[1]; }
c[1] = measure q[1];
"""


def _reference(theta):
    qc = QCircuit(3)
    qc.h(0).cx(0, 1).ry(theta, 2).rx(0.5 * theta, 0)
    return qc.to_matrix()[:, 0]


# ---------------------------------------------------------------------------------- service
def test_palette_and_info():
    names = {g["name"] for g in service.gate_palette()}
    assert {"h", "cx", "rzz", "ccx", "iswap"} <= names
    info = service.info()
    assert info["limits"]["qubits"] == service.MAX_QUBITS
    assert "sim.statevector" in info["devices"]


def test_simulate_ideal_matches_reference():
    theta = 0.6
    res = service.simulate({"circuit": BELL_THETA, "bindings": {"theta": theta}, "shots": 4000, "seed": 3,
                            "observables": ["Z0 Z1", "X2", "Z5"]})
    assert res["method"] == "statevector"
    psi = np.array([complex(re, im) for re, im in res["statevector"]])
    ref = _reference(theta)
    assert abs(np.vdot(ref, psi)) ** 2 > 1 - 1e-10
    assert sum(res["probabilities"]) == pytest.approx(1.0)
    assert res["purity"] == pytest.approx(1.0)
    rho = np.array(res["density_matrix"]["re"]) + 1j * np.array(res["density_matrix"]["im"])
    assert np.trace(rho).real == pytest.approx(1.0)
    assert res["parameters"] == [{"name": "theta", "value": theta}]
    bad = res["expectations"][2]
    assert bad["value"] is None and "outside" in bad["error"]
    assert sum(res["counts"].values()) == 4000
    # the q2 Bloch vector of RY(theta)|0> is (sin theta, 0, cos theta)
    assert res["bloch"][2] == pytest.approx([np.sin(theta), 0.0, np.cos(theta)], abs=1e-9)


def test_expectations_against_matrix():
    theta = 1.1
    res = service.simulate({"circuit": BELL_THETA, "bindings": {"theta": theta}, "observables": ["Z0 Z1", "X2"]})
    psi = _reference(theta)
    z = np.diag([1, -1])
    x = np.array([[0, 1], [1, 0]])
    zz = np.kron(np.kron(z, z), np.eye(2))
    x2 = np.kron(np.eye(4), x)
    vals = {e["observable"]: e["value"] for e in res["expectations"]}
    assert vals["Z0 Z1"] == pytest.approx(np.vdot(psi, zz @ psi).real, abs=1e-10)
    assert vals["X2"] == pytest.approx(np.vdot(psi, x2 @ psi).real, abs=1e-10)


def test_simulate_noisy_is_mixed_and_normalised():
    res = service.simulate({"circuit": BELL_THETA, "bindings": {"theta": 0.3},
                            "target": {"kind": "noisy", "p1": 0.01, "p2": 0.05, "readout": 0.02, "t1_us": 80,
                                       "t2_us": 60}, "shots": 1000, "seed": 1})
    assert res["method"] == "density_matrix"
    assert res["purity"] < 0.999
    rho = np.array(res["density_matrix"]["re"]) + 1j * np.array(res["density_matrix"]["im"])
    assert np.trace(rho).real == pytest.approx(1.0, abs=1e-10)
    assert np.allclose(rho, rho.conj().T, atol=1e-12)
    assert sum(res["ideal_probabilities"]) == pytest.approx(1.0)


def test_mid_circuit_program_uses_density_path():
    res = service.simulate({"qasm": MID_CIRCUIT, "shots": 2000, "seed": 4})
    assert res["method"] == "density_matrix"
    assert res["classical_distribution"] == pytest.approx({"00": 0.5, "11": 0.5})
    assert set(res["counts"]) <= {"00", "11"}


@pytest.mark.parametrize("target", [
    {"kind": "emulated", "topology": "heavy_hex", "rows": 1, "cols": 1, "quality": 0.5},
    {"kind": "emulated", "topology": "grid", "rows": 2, "cols": 3, "quality": 0.5},
    {"kind": "emulated", "topology": "linear", "device_qubits": 5, "quality": 0.5},
])
def test_simulate_emulated_qpu(target):
    res = service.simulate({"circuit": BELL_THETA, "bindings": {"theta": 0.4}, "target": target, "shots": 3000,
                            "seed": 5})
    assert res["reference_state"] is True
    assert sum(res["counts"].values()) == 3000
    assert 0.9 < res["hellinger_fidelity"] <= 1.0
    comp = res["compiled"]
    dev = res["device"]
    edges = {tuple(sorted(e)) for e in dev["edges"]}
    assert set(comp["ops"]) <= set(dev["basis_gates"]) | {"measure", "barrier", "delay", "reset"}
    assert comp["two_qubit_gates"] >= 1
    assert comp["duration_us"] > 1.0  # at least one measurement (1 us) plus gates
    from qsimfr.ir.qasm3 import from_openqasm3

    compiled = from_openqasm3(comp["qasm"])
    for ins in compiled.iter_ops():
        if len(ins.qubits) == 2 and getattr(ins, "name", "") != "barrier":
            assert tuple(sorted(ins.qubits)) in edges


def test_topology_views():
    hh = service.topology({"topology": "heavy_hex", "rows": 1, "cols": 1})
    assert hh["num_qubits"] == 12 and len(hh["edges"]) == 12
    assert len(hh["positions"]) == 12
    assert len(hh["error_2q"]) == len(hh["edges"])
    ring = service.topology({"topology": "ring", "device_qubits": 6})
    assert ring["num_qubits"] == 6 and len(ring["edges"]) == 6


@pytest.mark.parametrize("payload, message", [
    ({"circuit": {"qregs": [["q", 2]], "ops": [{"name": "nope", "qubits": [0]}]}}, "unknown gate"),
    ({"circuit": BELL_THETA, "shots": -5}, "shots"),
    ({"circuit": BELL_THETA, "target": {"kind": "teleporter"}}, "unknown target"),
    ({"circuit": BELL_THETA, "target": {"kind": "emulated", "topology": "moebius"}}, "topology"),
    ({"circuit": {"qregs": [["q", 5]], "ops": []}, "target": {"kind": "emulated", "topology": "linear",
                                                               "device_qubits": 3}}, "device has 3"),
    ({"qasm": "OPENQASM 3.0; qubit[1] q; frobnicate q[0];"}, "frobnicate"),
])
def test_simulate_rejects_bad_requests(payload, message):
    with pytest.raises(StudioError, match=message):
        service.simulate(payload)


def test_qasm_export_import_round_trip():
    out = service.export_qasm({"circuit": BELL_THETA})
    assert "input float[64] theta;" in out["qasm"]
    back = service.import_qasm({"qasm": out["qasm"]})
    assert back["composable"] is True
    assert back["num_qubits"] == 3 and back["parameters"] == ["theta"]
    a = service.simulate({"circuit": BELL_THETA, "bindings": {"theta": 0.7}})
    b = service.simulate({"circuit": back["circuit"], "bindings": {"theta": 0.7}})
    assert np.allclose(a["probabilities"], b["probabilities"], atol=1e-12)
    assert service.import_qasm({"qasm": MID_CIRCUIT})["composable"] is False


@pytest.mark.parametrize("payload", [{"circuit": BELL_THETA, "bindings": {"theta": 0.25}, "shots": 500},
                                     {"qasm": MID_CIRCUIT, "shots": 200}])
def test_exported_python_runs(payload, capsys):
    code = service.export_python(payload)["python"]
    namespace: dict = {}
    exec(compile(code, "<studio-export>", "exec"), namespace)
    assert "qc" in namespace
    printed = capsys.readouterr().out
    assert printed.strip()


def test_diagnostics_shapes():
    res = service.diagnostics({"ansatz": "hea", "layers": "scaled", "qubits": [2, 3, 4], "samples": 40, "seed": 2})
    assert res["qubits"] == [2, 3, 4]
    for kind in ("global", "local"):
        bp = res["barren_plateau"][kind]
        assert len(bp["variances"]) == 3 and all(v >= 0 for v in bp["variances"])
    assert [r["num_qubits"] for r in res["per_size"]] == [2, 3, 4]
    assert all(0 <= r["entangling_capability"] <= 1 for r in res["per_size"])
    with pytest.raises(StudioError):
        service.diagnostics({"qubits": [20]})


@pytest.mark.torch
def test_pipeline_trains():
    res = service.pipeline({"dataset": "blobs", "encoding": "angle", "ansatz": "sel", "layers": 2, "num_qubits": 2,
                            "epochs": 25, "lr": 0.1, "seed": 0})
    hist = res["history"]
    assert len(hist) == 25 and hist[-1]["loss"] < hist[0]["loss"]
    assert hist[-1]["train_accuracy"] >= 0.8
    g = np.array(res["grid"]["p"])
    assert g.shape == (len(res["grid"]["x"]), len(res["grid"]["y"]))
    assert np.all((g >= 0) & (g <= 1))
    assert [s["kind"] for s in res["stages"]] == ["classical", "quantum", "quantum", "quantum", "classical"]
    assert res["circuit_qasm"].startswith("OPENQASM 3.0;")


# ---------------------------------------------------------------------------------- HTTP API
fastapi = pytest.importorskip("fastapi")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from qsimfr.studio import create_app

    return TestClient(create_app(qpu_topology="heavy_hex", qpu_rows=1, qpu_cols=1, qpu_token="t0k"))


def test_static_assets(client):
    page = client.get("/")
    assert page.status_code == 200 and "QsimFR Studio" in page.text
    for asset in ("/static/app.js", "/static/styles.css"):
        assert client.get(asset).status_code == 200


def test_api_routes(client):
    assert client.get("/api/info").json()["name"] == "QsimFR Studio"
    assert any(g["name"] == "cx" for g in client.get("/api/gates").json())
    topo = client.get("/api/topology", params={"name": "grid", "rows": 2, "cols": 2}).json()
    assert topo["num_qubits"] == 4
    sim = client.post("/api/simulate", json={"circuit": BELL_THETA, "bindings": {"theta": 0.2}, "shots": 100})
    assert sim.status_code == 200 and sim.json()["method"] == "statevector"
    bad = client.post("/api/simulate", json={"circuit": {"qregs": [["q", 1]], "ops": [{"name": "zz", "qubits": [0]}]}})
    assert bad.status_code == 400 and "unknown gate" in bad.json()["error"]
    q = client.post("/api/qasm/export", json={"circuit": BELL_THETA}).json()["qasm"]
    assert client.post("/api/qasm/import", json={"qasm": q}).json()["composable"]
    assert "QCircuit" in client.post("/api/export/python", json={"circuit": BELL_THETA}).json()["python"]
    diag = client.post("/api/diagnostics", json={"qubits": [2, 3], "samples": 20})
    assert diag.status_code == 200


def test_qpu_protocol_over_http(client):
    auth = {"Authorization": "Bearer t0k"}
    assert client.get("/qpu/v1/target").status_code == 401
    target = client.get("/qpu/v1/target", headers=auth).json()
    assert target["num_qubits"] == 12
    prog = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nbit[2] c;\nh q[0];\ncx q[0], q[1];\nc = measure q;\n'
    sub = client.post("/qpu/v1/jobs", json={"program": prog, "shots": 800}, headers=auth)
    assert sub.status_code == 201
    jid = sub.json()["id"]
    for _ in range(200):
        doc = client.get(f"/qpu/v1/jobs/{jid}", headers=auth).json()
        if doc["status"] in ("completed", "failed"):
            break
        time.sleep(0.01)
    assert doc["status"] == "completed"
    assert sum(doc["counts"].values()) == 800
    assert doc["counts"].get("00", 0) + doc["counts"].get("11", 0) > 700
    assert client.get("/qpu/v1/jobs/unknown", headers=auth).status_code == 404
    assert client.post("/qpu/v1/jobs", json={"shots": 5}, headers=auth).status_code == 400
    assert client.post("/qpu/v1/jobs", json={"program": prog, "format": "binary"}, headers=auth).status_code == 400


def test_openqasm_device_against_live_studio():
    uvicorn = pytest.importorskip("uvicorn")
    from qsimfr import QCircuit, Z, counts, expval
    from qsimfr.runtime import HybridExecutor, get_device
    from qsimfr.studio import create_app

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    config = uvicorn.Config(create_app(qpu_topology="linear", qpu_qubits=4, qpu_quality=0.0), host="127.0.0.1",
                            port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(200):
            if server.started:
                break
            time.sleep(0.02)
        assert server.started
        dev = get_device("qpu.openqasm", url=f"http://127.0.0.1:{port}/qpu", shots=3000, seed=1)
        assert dev.target.coupling_map.num_qubits == 4
        qc = QCircuit(2)
        qc.h(0).cx(0, 1)
        zz, c = HybridExecutor(dev).run(qc, [expval(Z(0) @ Z(1)), counts()])
        assert zz == pytest.approx(1.0) and set(c) == {"00", "11"}
    finally:
        server.should_exit = True
        thread.join(timeout=5)

