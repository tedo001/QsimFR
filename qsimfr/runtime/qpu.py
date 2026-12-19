"""QPU bridge built on open standards.

Programs travel as **OpenQASM 3** text.  A backend implements the small
:class:`BaseQPUBackend` protocol::

    target()                       -> device description (qubits, couplers, native gates)
    submit(program, shots)         -> job id
    status(job_id)                 -> "queued" | "running" | "completed" | "failed" | "cancelled"
    result(job_id)                 -> counts {bitstring (classical bit 0 first): count}

The same protocol is exposed over the network by two transports:

REST (JSON over HTTP)::

    GET  /v1/target
    POST /v1/jobs        {"program": "...", "format": "openqasm3", "shots": 1000}  -> {"id": "..."}
    GET  /v1/jobs/{id}   -> {"id": "...", "status": "...", "counts": {...}, "error": "..."}

gRPC (service ``qsimfr.qpu.v1.QPU``; unary methods ``Target``, ``Submit``,
``Status`` and ``Result`` carrying the same JSON documents as UTF-8 bytes).

:class:`QPUDevice` turns measurement processes into measurement circuits
(one per qubit-wise-commuting group of an observable), compiles them once per
program with symbolic slots, binds every parameter set, submits the batch
through the asynchronous :class:`~qsimfr.runtime.jobs.JobQueue` and turns the
counts back into estimates, optionally correcting readout errors.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Sequence

import numpy as np

from .._backend import to_numpy
from ..ir.circuit import Measurement, QCircuit
from ..ir.gates import get_gate
from ..ir.measurements import BitCounts, Counts, DensityMatrix, ExpVal, Probs, Sample, State, Var
from ..ir.observables import Hermitian, PauliString
from ..ir.params import Param
from ..ir.qasm3 import to_openqasm3
from ..ir.transpiler import CouplingMap, Target, transpile
from ..simulators.program import Program
from .budget import ShotBudget
from .devices import Device, register_device
from .emulator import DeviceCalibration, MockQPUBackend, NoisyHardwareEmulator
from .jobs import JobQueue, JobStatus
from .readout import ReadoutMitigator

__all__ = [
    "BaseQPUBackend",
    "RESTTransport",
    "GRPCTransport",
    "OpenQASMBackend",
    "QPUDevice",
    "QPUError",
    "serve_rest",
    "serve_grpc",
    "target_from_description",
]


class QPUError(RuntimeError):
    pass


class BaseQPUBackend:
    """Protocol for QPU backends (subclass or duck-type)."""

    name = "qpu"

    def describe(self) -> dict:
        raise NotImplementedError

    @property
    def target(self) -> Target:
        return target_from_description(self.describe())

    def submit(self, program: str, shots: int) -> str:
        raise NotImplementedError

    def status(self, job_id: str) -> str:
        raise NotImplementedError

    def result(self, job_id: str) -> dict[str, int]:
        raise NotImplementedError


def target_from_description(d: dict) -> Target:
    edges = [tuple(e) for e in d.get("coupling_map", [])]
    n = int(d["num_qubits"])
    cm = CouplingMap(n, edges) if edges else CouplingMap.full(n)
    return Target(coupling_map=cm, basis_gates=tuple(d.get("basis_gates", ("rz", "sx", "x", "cx"))),
                  name=d.get("name", "qpu"))


# ---------------------------------------------------------------------------
# transports
# ---------------------------------------------------------------------------
class RESTTransport:
    def __init__(self, base_url: str, token: str | None = None, timeout: float = 30.0):
        self.base = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        host = urllib.parse.urlparse(self.base).hostname or ""
        handlers = [urllib.request.ProxyHandler({})] if host in ("localhost", "127.0.0.1", "::1") else []
        self._opener = urllib.request.build_opener(*handlers)

    def _call(self, method: str, path: str, body: dict | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method=method)
        req.add_header("Accept", "application/json")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        if self.token:
            req.add_header("Authorization", f"Bearer {self.token}")
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode() or "{}")
        except urllib.error.HTTPError as exc:
            raise QPUError(f"{method} {path} failed with HTTP {exc.code}: {exc.read().decode()[:200]}") from exc

    def describe(self) -> dict:
        return self._call("GET", "/v1/target")

    def submit(self, program: str, shots: int) -> str:
        return self._call("POST", "/v1/jobs", {"program": program, "format": "openqasm3", "shots": int(shots)})["id"]

    def job(self, job_id: str) -> dict:
        return self._call("GET", f"/v1/jobs/{urllib.parse.quote(job_id)}")


_GRPC_SERVICE = "qsimfr.qpu.v1.QPU"


def _enc(obj: Any) -> bytes:
    return json.dumps(obj).encode()


def _dec(b: bytes) -> Any:
    return json.loads(b.decode() or "{}")


class GRPCTransport:
    """gRPC transport (requires the optional ``grpcio`` package)."""

    def __init__(self, address: str, *, secure: bool = False, token: str | None = None, timeout: float = 30.0):
        try:
            import grpc
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError("the gRPC transport needs 'grpcio' (pip install qsimfr[grpc])") from exc
        self._grpc = grpc
        self.timeout = timeout
        self.channel = grpc.secure_channel(address, grpc.ssl_channel_credentials()) if secure else \
            grpc.insecure_channel(address)
        self._meta = [("authorization", f"Bearer {token}")] if token else None
        self._m = {name: self.channel.unary_unary(f"/{_GRPC_SERVICE}/{name}", request_serializer=_enc,
                                                  response_deserializer=_dec)
                   for name in ("Target", "Submit", "Status", "Result")}

    def _call(self, name: str, body: dict) -> dict:
        try:
            return self._m[name](body, timeout=self.timeout, metadata=self._meta)
        except self._grpc.RpcError as exc:
            raise QPUError(f"{name} failed: {exc.code()} {exc.details()}") from exc

    def describe(self) -> dict:
        return self._call("Target", {})

    def submit(self, program: str, shots: int) -> str:
        return self._call("Submit", {"program": program, "format": "openqasm3", "shots": int(shots)})["id"]

    def job(self, job_id: str) -> dict:
        return self._call("Result", {"id": job_id})

    def close(self):
        self.channel.close()


class OpenQASMBackend(BaseQPUBackend):
    """A remote QPU reached through :class:`RESTTransport` or :class:`GRPCTransport`."""

    name = "qpu.openqasm"

    def __init__(self, transport: RESTTransport | GRPCTransport):
        self.transport = transport
        self._desc: dict | None = None

    def describe(self) -> dict:
        if self._desc is None:
            self._desc = self.transport.describe()
        return self._desc

    def submit(self, program: str, shots: int) -> str:
        return self.transport.submit(program, shots)

    def status(self, job_id: str) -> str:
        return self.transport.job(job_id)["status"]

    def result(self, job_id: str) -> dict[str, int]:
        d = self.transport.job(job_id)
        if d.get("status") != JobStatus.COMPLETED.value:
            raise QPUError(d.get("error") or f"job {job_id} is {d.get('status')}")
        return {k: int(v) for k, v in d["counts"].items()}


# ---------------------------------------------------------------------------
# reference servers (wrap any backend implementing the protocol)
# ---------------------------------------------------------------------------
def _job_doc(backend, jid: str) -> dict:
    st = backend.status(jid)
    doc = {"id": jid, "status": st}
    if st == JobStatus.COMPLETED.value:
        doc["counts"] = backend.result(jid)
    elif st == JobStatus.FAILED.value and hasattr(backend, "error"):
        doc["error"] = backend.error(jid)
    return doc


def serve_rest(backend, host: str = "127.0.0.1", port: int = 0, token: str | None = None):
    """Serve ``backend`` over the REST protocol in a background thread.

    Returns ``(server, url)``; call ``server.shutdown()`` to stop.
    """

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # silence
            pass

        def _send(self, code: int, doc: dict):
            body = json.dumps(doc).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            if token and self.headers.get("Authorization") != f"Bearer {token}":
                self._send(401, {"error": "unauthorized"})
                return False
            return True

        def do_GET(self):  # noqa: N802
            if not self._authorized():
                return
            if self.path == "/v1/target":
                return self._send(200, backend.describe())
            if self.path.startswith("/v1/jobs/"):
                jid = urllib.parse.unquote(self.path[len("/v1/jobs/"):])
                try:
                    return self._send(200, _job_doc(backend, jid))
                except KeyError:
                    return self._send(404, {"error": f"unknown job {jid}"})
            self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if not self._authorized():
                return
            if self.path != "/v1/jobs":
                return self._send(404, {"error": "not found"})
            n = int(self.headers.get("Content-Length", "0"))
            try:
                doc = json.loads(self.rfile.read(n).decode())
                if doc.get("format", "openqasm3") != "openqasm3":
                    return self._send(400, {"error": "only openqasm3 programs are accepted"})
                jid = backend.submit(doc["program"], int(doc.get("shots", 1024)))
            except (ValueError, KeyError) as exc:
                return self._send(400, {"error": str(exc)})
            self._send(201, {"id": jid})

    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://{host}:{server.server_address[1]}"


def serve_grpc(backend, address: str = "127.0.0.1:0"):
    """Serve ``backend`` over gRPC; returns ``(server, bound_address)``."""
    from concurrent.futures import ThreadPoolExecutor

    import grpc

    def target(req, ctx):
        return backend.describe()

    def submit(req, ctx):
        return {"id": backend.submit(req["program"], int(req.get("shots", 1024)))}

    def status(req, ctx):
        return {"id": req["id"], "status": backend.status(req["id"])}

    def result(req, ctx):
        return _job_doc(backend, req["id"])

    handlers = {name: grpc.unary_unary_rpc_method_handler(fn, request_deserializer=_dec, response_serializer=_enc)
                for name, fn in (("Target", target), ("Submit", submit), ("Status", status), ("Result", result))}
    server = grpc.server(ThreadPoolExecutor(max_workers=8))
    server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(_GRPC_SERVICE, handlers),))
    port = server.add_insecure_port(address)
    server.start()
    host = address.rsplit(":", 1)[0]
    return server, f"{host}:{port}"


# ---------------------------------------------------------------------------
# QPU device
# ---------------------------------------------------------------------------
_H = get_gate("h")
_SDG = get_gate("sdg")


def _qwc_groups(obs) -> tuple[float, list[list[tuple[PauliString, float]]]]:
    ident = 0.0
    groups: list[list[tuple[PauliString, float]]] = []
    for s, c in obs:
        if s.is_identity:
            ident += c.real
            continue
        for g in groups:
            if all(s.qubitwise_commutes(t) for t, _ in g):
                g.append((s, c.real))
                break
        else:
            groups.append([(s, c.real)])
    return ident, groups


def _square(obs):
    return Hermitian(obs.matrix @ obs.matrix, obs.wires) if isinstance(obs, Hermitian) else obs * obs


def _hermitian_spec(obs: Hermitian) -> tuple:
    _, vecs = np.linalg.eigh(obs.matrix)
    return ("unitary", tuple(obs.wires), tuple(vecs.conj().T.ravel().round(15)))


def _group_spec(group: list[tuple[PauliString, float]]) -> tuple:
    basis: dict[int, str] = {}
    for s, _ in group:
        basis.update(s.as_dict)
    wires = tuple(sorted(basis))
    return ("pauli", wires, tuple((q, basis[q]) for q in wires))


class QPUDevice(Device):
    """Shot-based execution on a QPU backend (``qpu.mock`` or ``qpu.openqasm``)."""

    analytic = False

    def __init__(self, backend, *, shots: int = 1024, seed: int | None = None, optimization_level: int = 1,
                 compile_locally: bool = True, mitigate_readout: bool | str = False, budget: ShotBudget | None = None,
                 shot_allocation: str = "uniform", max_concurrency: int = 8, retries: int = 2, name: str = "qpu"):
        super().__init__(shots, seed)
        self.backend = backend
        self.name = name
        self.optimization_level = optimization_level
        self.compile_locally = compile_locally
        self.budget = budget
        self.shot_allocation = shot_allocation
        self.queue = JobQueue(backend, max_concurrency=max_concurrency, retries=retries)
        self.mitigator: ReadoutMitigator | None = None
        self._full_mitigators: dict[tuple[int, ...], ReadoutMitigator] = {}
        self._mitigate = mitigate_readout
        self._cache: dict[tuple, tuple[QCircuit, list[Param], list[int], list[int]]] = {}
        self._target: Target | None = None
        self._seed = 0 if seed is None else seed

    @property
    def target(self) -> Target:
        if self._target is None:
            self._target = self.backend.target
        return self._target

    # ---- readout calibration -----------------------------------------------------
    def _run_physical(self, circuits: list[QCircuit], shots: int) -> list[dict[str, int]]:
        programs = []
        for c in circuits:
            c.metadata["physical"] = True
            programs.append((to_openqasm3(c), shots))
        return [j.counts for j in self.queue.run(programs)]

    def calibrate_readout(self, qubits: Sequence[int] | None = None, shots: int = 4000,
                          method: str = "tensored", chunk: int = 6) -> ReadoutMitigator:
        """Calibrate readout on physical ``qubits`` (default: all).

        Tensored calibration runs independent chunks of ``chunk`` qubits; full
        calibration prepares all ``2^k`` basis states of exactly ``qubits``.
        """
        n = self.target.num_qubits
        qubits = list(range(n)) if qubits is None else list(qubits)
        if method == "full":
            mit = ReadoutMitigator("full").calibrate(self._run_physical, qubits, n, shots)
            self._full_mitigators[tuple(qubits)] = mit
            return mit
        if self.mitigator is None:
            self.mitigator = ReadoutMitigator("tensored")
        for i in range(0, len(qubits), chunk):
            part = ReadoutMitigator("tensored").calibrate(self._run_physical, qubits[i:i + chunk], n, shots)
            self.mitigator.qubit_matrices.update(part.qubit_matrices)
        return self.mitigator

    def _ensure_mitigation(self, phys_sets: list[tuple[int, ...]]) -> None:
        if not self._mitigate:
            return
        if self._mitigate == "full":
            for ps in phys_sets:
                if ps and ps not in self._full_mitigators:
                    self.calibrate_readout(ps, method="full")
            return
        have = set(self.mitigator.qubit_matrices) if self.mitigator is not None else set()
        missing = sorted({q for ps in phys_sets for q in ps} - have)
        if missing:
            self.calibrate_readout(missing)

    # ---- circuit construction -----------------------------------------------------
    def _template(self, program: Program, spec: tuple) -> tuple[QCircuit, list[Param], list[int], list[int]]:
        key = (id(program), spec)
        if key in self._cache:
            return self._cache[key]
        syms = [Param(f"_slot{i}") for i in range(program.num_slots)]
        base = program.to_circuit(slot_symbols=syms)
        kind = spec[0]
        obs_clbits: list[int] = []
        wires: list[int] = []
        if kind != "bits":
            wires = list(spec[1])
            creg = base.add_creg("obs", len(wires))
            if kind == "pauli":
                for q, p in spec[2]:
                    if p == "X":
                        base.append(_H, [q])
                    elif p == "Y":
                        base.append(_SDG, [q]).append(_H, [q])
            elif kind == "unitary":
                base.unitary(np.asarray(spec[2]).reshape(2 ** len(wires), -1), wires)
            for i, q in enumerate(wires):
                base.measure(q, creg[i])
            obs_clbits = list(creg)
        if self.compile_locally:
            compiled = transpile(base, self.target, optimization_level=self.optimization_level, seed=self._seed)
        else:
            compiled = base
        phys = []
        if obs_clbits:
            by_clbit = {ins.clbit: ins.qubit for ins in compiled.iter_ops() if isinstance(ins, Measurement)}
            phys = [by_clbit[c] for c in obs_clbits]
        entry = (compiled, syms, obs_clbits, phys)
        self._cache[key] = entry
        return entry

    def _specs(self, m) -> list[tuple]:
        if isinstance(m, (ExpVal, Var)):
            obs_list = [m.observable] + ([_square(m.observable)] if isinstance(m, Var) else [])
            specs = []
            for o in obs_list:
                if isinstance(o, Hermitian):
                    specs.append(_hermitian_spec(o))
                else:
                    _, groups = _qwc_groups(o)
                    specs.extend(_group_spec(g) for g in groups)
            return specs
        if isinstance(m, (Probs, Counts, Sample)):
            return [("z", m.wires, ())]
        if isinstance(m, BitCounts):
            return [("bits",)]
        if isinstance(m, (State, DensityMatrix)):
            raise QPUError(f"{m.kind}() is not observable on a QPU; use a simulator device")
        raise TypeError(f"unsupported measurement {m!r}")

    # ---- execution -----------------------------------------------------------------
    def execute(self, program: Program, theta, measurements, *, shots=None, bindings=None):
        shots = int(shots or self.shots or 1024)
        theta = to_numpy(theta).reshape(-1, program.num_slots) if program.num_slots else \
            np.zeros((int(np.shape(theta)[0]) if np.ndim(theta) else 1, 0))
        b = theta.shape[0]
        measurements = list(measurements)
        fixed = []
        for m in measurements:
            if isinstance(m, (Probs, Counts, Sample)) and m.wires is None:
                m = type(m)(tuple(range(program.num_qubits)))
            fixed.append(m)
        measurements = fixed
        specs: list[tuple] = []
        for m in measurements:
            for s in self._specs(m):
                if s not in specs:
                    specs.append(s)
        self._ensure_mitigation([tuple(self._template(program, sp)[3]) for sp in specs])
        shot_map = self._allocate(measurements, specs, shots)
        jobs, index = [], []
        for si, spec in enumerate(specs):
            compiled, syms, _, _ = self._template(program, spec)
            for bi in range(b):
                circ = compiled.bind({s: float(v) for s, v in zip(syms, theta[bi])}) if syms else compiled
                n = shot_map[spec]
                if self.budget is not None:
                    self.budget.consume(n, label=f"{spec[0]}")
                jobs.append((to_openqasm3(circ), n))
                index.append((si, bi))
        results = self.queue.run(jobs)
        raw: dict[tuple[int, int], dict[str, int]] = {k: j.counts for k, j in zip(index, results)}
        out = []
        for m in measurements:
            out.append(self._estimate(m, program, specs, raw, b))
        return out

    def _allocate(self, measurements, specs, shots) -> dict[tuple, int]:
        alloc = {s: shots for s in specs}
        if self.shot_allocation != "weighted":
            return alloc
        budget = self.budget or ShotBudget()
        for m in measurements:
            if isinstance(m, ExpVal) and not isinstance(m.observable, Hermitian):
                _, groups = _qwc_groups(m.observable)
                if len(groups) > 1:
                    weights = [sum(abs(c) for _, c in g) for g in groups]
                    split = budget.allocate(weights, shots * len(groups))
                    for g, n in zip(groups, split):
                        alloc[_group_spec(g)] = max(1, n)
        return alloc

    def _distribution(self, program, spec, counts: dict[str, int]) -> np.ndarray:
        """Probability vector over the spec's measured wires (mitigated if enabled)."""
        _, _, clbits, phys = self._template(program, spec)
        k = len(clbits)
        tot = sum(counts.values())
        vec = np.zeros(2**k)
        for key, v in counts.items():
            idx = 0
            for c in clbits:
                idx = (idx << 1) | (key[c] == "1")
            vec[idx] += v / tot
        if self._mitigate == "full" and tuple(phys) in self._full_mitigators:
            vec = self._full_mitigators[tuple(phys)].apply(vec, phys)
        elif self.mitigator is not None and phys:
            vec = self.mitigator.apply(vec, phys)
        return vec

    def _expval(self, program, specs, raw, b, obs) -> np.ndarray:
        if isinstance(obs, Hermitian):
            vals = np.linalg.eigvalsh(obs.matrix)
            spec = _hermitian_spec(obs)
            si = specs.index(spec)
            return np.array([self._distribution(program, spec, raw[(si, bi)]) @ vals for bi in range(b)])
        ident, groups = _qwc_groups(obs)
        est = np.full(b, ident)
        for g in groups:
            spec = _group_spec(g)
            wires = spec[1]
            si = specs.index(spec)
            k = len(wires)
            for bi in range(b):
                p = self._distribution(program, spec, raw[(si, bi)])
                for s, c in g:
                    pos = [wires.index(q) for q in s.wires]
                    par = np.array([(-1) ** sum((i >> (k - 1 - j)) & 1 for j in pos) for i in range(2**k)])
                    est[bi] += c * float(p @ par)
        return est

    def _estimate(self, m, program, specs, raw, b):
        if isinstance(m, ExpVal):
            return self._expval(program, specs, raw, b, m.observable)
        if isinstance(m, Var):
            e = self._expval(program, specs, raw, b, m.observable)
            return self._expval(program, specs, raw, b, _square(m.observable)) - e**2
        spec = self._specs(m)[0]
        si = specs.index(spec)
        if isinstance(m, Probs):
            return np.stack([self._distribution(program, spec, raw[(si, bi)]) for bi in range(b)])
        if isinstance(m, BitCounts):
            return [dict(raw[(si, bi)]) for bi in range(b)]
        _, _, clbits, _ = self._template(program, spec)
        per_b = []
        for bi in range(b):
            agg: dict[str, int] = {}
            for key, v in raw[(si, bi)].items():
                sub = "".join(key[c] for c in clbits)
                agg[sub] = agg.get(sub, 0) + v
            per_b.append(agg)
        if isinstance(m, Counts):
            return per_b
        k = len(clbits)
        samples = np.zeros((b, sum(per_b[0].values()), k), dtype=np.int8)
        for bi, agg in enumerate(per_b):
            rows = [np.array([int(ch) for ch in key], dtype=np.int8) for key, v in agg.items() for _ in range(v)]
            arr = np.array(rows)
            self.rng.shuffle(arr)
            samples[bi] = arr
        return samples


# ---------------------------------------------------------------------------
# device factories
# ---------------------------------------------------------------------------
def _mock_device(*, calibration: DeviceCalibration | dict | None = None, topology: str = "linear",
                 num_qubits: int | None = None, rows: int | None = None, cols: int | None = None,
                 quality: float = 1.0, shots: int = 1024, seed: int | None = None, latency: float = 0.0,
                 failure_rate: float = 0.0, noisy: bool = True, **kw) -> QPUDevice:
    if isinstance(calibration, dict):
        calibration = DeviceCalibration.from_dict(calibration)
    cal = calibration or DeviceCalibration.synthetic(topology, num_qubits, rows=rows, cols=cols, quality=quality,
                                                     seed=7 if seed is None else seed)
    emu = NoisyHardwareEmulator(cal, seed=seed, noisy=noisy)
    backend = MockQPUBackend(emu, latency=latency, failure_rate=failure_rate, seed=seed)
    return QPUDevice(backend, shots=shots, seed=seed, name="qpu.mock", **kw)


def _openqasm_device(*, url: str | None = None, address: str | None = None, transport: str = "rest",
                     token: str | None = None, shots: int = 1024, seed: int | None = None, **kw) -> QPUDevice:
    if transport == "rest":
        if not url:
            raise ValueError("qpu.openqasm over REST needs url=")
        tr: RESTTransport | GRPCTransport = RESTTransport(url, token=token)
    elif transport == "grpc":
        if not address:
            raise ValueError("qpu.openqasm over gRPC needs address=")
        tr = GRPCTransport(address, token=token)
    else:
        raise ValueError("transport must be 'rest' or 'grpc'")
    return QPUDevice(OpenQASMBackend(tr), shots=shots, seed=seed, name="qpu.openqasm", **kw)


register_device("qpu.mock", _mock_device)
register_device("qpu.openqasm", _openqasm_device)
