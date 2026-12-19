"""Noisy hardware emulator calibrated like a real device.

A :class:`DeviceCalibration` lists what a calibration run of a superconducting
or trapped-ion style device would report: coupling graph, native gates,
per-qubit ``T1``/``T2``, single- and two-qubit gate error rates, readout
assignment errors and gate durations.  :class:`NoisyHardwareEmulator` turns it
into a :class:`~qsimfr.ir.transpiler.Target` and a
:class:`~qsimfr.simulators.noise.NoiseModel` and executes OpenQASM 3 programs:

1. parse the program (OpenQASM 3 text or a circuit),
2. transpile it for the target unless it is already mapped to physical qubits,
3. restrict the simulation to the physical qubits the program touches,
4. simulate with depolarizing gate errors, thermal relaxation during gates and
   idle periods (ASAP schedule) and readout errors - exactly with density
   matrices for up to ``max_density_qubits`` active qubits, otherwise with
   state-vector trajectories,
5. return counts over the program's classical bits (bit 0 first).
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..ir.circuit import Barrier, Delay, GateOp, IfElse, QCircuit
from ..ir.measurements import BitCounts
from ..ir.qasm3 import from_openqasm3
from ..ir.transpiler import CouplingMap, Target, transpile
from ..simulators.channels import ReadoutError, depolarizing
from ..simulators.density_matrix import DensityMatrixSimulator
from ..simulators.noise import NoiseModel
from ..simulators.program import compile_circuit
from ..simulators.statevector import StatevectorSimulator
from .jobs import JobStatus

__all__ = ["DeviceCalibration", "NoisyHardwareEmulator", "EmulatorResult", "MockQPUBackend"]


def _finite_or_none(v) -> float | None:
    """Serialise a coherence time; an ideal (infinite) one becomes ``null`` so the JSON stays standard."""
    v = float(v)
    return v if math.isfinite(v) else None


def _none_to_inf(v) -> float:
    return math.inf if v is None else float(v)


@dataclass
class DeviceCalibration:
    name: str
    coupling_map: CouplingMap
    basis_gates: tuple[str, ...] = ("rz", "sx", "x", "cx")
    t1: list[float] = field(default_factory=list)  # seconds
    t2: list[float] = field(default_factory=list)
    error_1q: list[float] = field(default_factory=list)  # depolarizing probability per 1q gate
    error_2q: dict[tuple[int, int], float] = field(default_factory=dict)
    readout_p01: list[float] = field(default_factory=list)
    readout_p10: list[float] = field(default_factory=list)
    durations: dict[str, float] = field(default_factory=lambda: {"sx": 35e-9, "x": 35e-9, "cx": 300e-9,
                                                                   "cz": 250e-9, "iswap": 250e-9})
    measure_duration: float = 1.0e-6
    dt: float = 0.222e-9

    @property
    def num_qubits(self) -> int:
        return self.coupling_map.num_qubits

    @classmethod
    def synthetic(cls, topology: str = "linear", num_qubits: int | None = None, *, seed: int = 7,
                  rows: int | None = None, cols: int | None = None, quality: float = 1.0,
                  basis_gates: tuple[str, ...] = ("rz", "sx", "x", "cx"), name: str | None = None
                  ) -> "DeviceCalibration":
        """A plausible random calibration for a ``linear``/``ring``/``grid``/``heavy_hex``/``full`` device.

        ``quality`` scales every error rate (``0`` gives an ideal device with
        infinite coherence; ``2`` doubles the errors).
        """
        topo = topology.replace("-", "_")
        if topo == "grid":
            if rows is None or cols is None:
                n = num_qubits or 9
                rows = rows or int(np.floor(np.sqrt(n)))
                cols = cols or int(np.ceil(n / rows))
            cm = CouplingMap.grid(rows, cols)
        elif topo == "heavy_hex":
            cm = CouplingMap.heavy_hex(rows or 1, cols or 1)
        else:
            cm = CouplingMap.from_name(topo, num_qubits or 5)
        rng = np.random.default_rng(seed)
        n = cm.num_qubits
        if quality <= 0:
            return cls(name or f"emulated-{topo}-{n}", cm, tuple(basis_gates), [np.inf] * n, [np.inf] * n,
                       [0.0] * n, {e: 0.0 for e in cm.edges}, [0.0] * n, [0.0] * n)
        t1 = rng.uniform(80e-6, 220e-6, n) / quality
        t2 = np.minimum(rng.uniform(60e-6, 200e-6, n) / quality, 2 * t1)
        e1 = np.clip(rng.normal(3e-4, 1e-4, n), 5e-5, None) * quality
        e2 = {e: float(np.clip(rng.normal(8e-3, 2.5e-3), 2e-3, None) * quality) for e in cm.edges}
        p01 = np.clip(rng.normal(0.012, 0.005, n), 1e-3, None) * quality
        p10 = np.clip(rng.normal(0.025, 0.008, n), 2e-3, None) * quality
        return cls(name or f"emulated-{topo}-{n}", cm, tuple(basis_gates), t1.tolist(), t2.tolist(), e1.tolist(),
                   e2, np.clip(p01, 0, 0.5).tolist(), np.clip(p10, 0, 0.5).tolist())

    # ---- derived objects -------------------------------------------------------------
    def target(self) -> Target:
        return Target(coupling_map=self.coupling_map, basis_gates=self.basis_gates, name=self.name,
                      gate_durations=dict(self.durations))

    def noise_model(self) -> NoiseModel:
        nm = NoiseModel(gate_durations=dict(self.durations), measure_duration=self.measure_duration)
        one_q = [g for g in self.basis_gates if g in ("sx", "x", "ry", "rx", "u3", "u")]
        two_q = [g for g in self.basis_gates if g in ("cx", "cz", "iswap")]
        for q in range(self.num_qubits):
            if self.error_1q and self.error_1q[q] > 0:
                nm.add_gate_error(depolarizing(self.error_1q[q], 1), one_q, [q])
            if self.t1 and np.isfinite(self.t1[q]):
                nm.add_relaxation(self.t1[q], min(self.t2[q], 2 * self.t1[q]), [q])
            p01 = self.readout_p01[q] if self.readout_p01 else 0.0
            p10 = self.readout_p10[q] if self.readout_p10 else 0.0
            if p01 or p10:
                nm.add_readout_error(ReadoutError(p01, p10), [q])
        for (a, b), p in self.error_2q.items():
            if p > 0:
                nm.add_gate_error(depolarizing(p, 2), two_q, (a, b))
                nm.add_gate_error(depolarizing(p, 2), two_q, (b, a))
        return nm

    def restricted_noise_model(self, active: list[int]) -> NoiseModel:
        """Noise model on the active physical qubits relabelled ``0..k-1``."""
        full = self.noise_model()
        pos = {q: i for i, q in enumerate(active)}
        nm = NoiseModel(gate_durations=full.gate_durations, measure_duration=full.measure_duration)
        for r in full.rules:
            if r.qubits is None:
                nm.rules.append(r)
            elif all(q in pos for q in r.qubits):
                nm.add_gate_error(r.channel, r.gates, [pos[q] for q in r.qubits])
        nm.readout = {pos[q]: e for q, e in full.readout.items() if q in pos}
        nm.relaxation = {pos[q]: r for q, r in full.relaxation.items() if q in pos}
        return nm

    def to_dict(self) -> dict:
        return {"name": self.name, "coupling_map": self.coupling_map.to_dict(), "basis_gates": list(self.basis_gates),
                "t1": [_finite_or_none(v) for v in self.t1], "t2": [_finite_or_none(v) for v in self.t2],
                "error_1q": list(map(float, self.error_1q)),
                "error_2q": [[a, b, float(p)] for (a, b), p in self.error_2q.items()],
                "readout_p01": list(map(float, self.readout_p01)), "readout_p10": list(map(float, self.readout_p10)),
                "durations": dict(self.durations), "measure_duration": self.measure_duration, "dt": self.dt}

    @classmethod
    def from_dict(cls, d: dict) -> "DeviceCalibration":
        return cls(d["name"], CouplingMap.from_dict(d["coupling_map"]), tuple(d["basis_gates"]),
                   [_none_to_inf(v) for v in d["t1"]], [_none_to_inf(v) for v in d["t2"]], list(d["error_1q"]), {(a, b): p for a, b, p in d["error_2q"]},
                   list(d["readout_p01"]), list(d["readout_p10"]), dict(d["durations"]),
                   d.get("measure_duration", 1e-6), d.get("dt", 0.222e-9))


@dataclass
class EmulatorResult:
    counts: dict[str, int]
    compiled: QCircuit
    active_qubits: list[int]
    method: str
    duration: float


def _active_qubits(circuit: QCircuit) -> list[int]:
    act: set[int] = set()
    for ins in circuit.iter_ops():
        if isinstance(ins, (Barrier, Delay)) or (isinstance(ins, GateOp) and ins.gate.name == "gphase"):
            continue
        act.update(ins.qubits)
    return sorted(act)


def _localize(circuit: QCircuit, active: list[int]) -> QCircuit:
    """Relabel ``active`` physical qubits to ``0..k-1``, dropping barriers and idle-qubit delays."""
    pos = {q: i for i, q in enumerate(active)}

    def walk(seq):
        out = []
        for ins in seq:
            if isinstance(ins, Barrier):
                continue
            if isinstance(ins, Delay):
                qs = tuple(pos[q] for q in ins.qubits if q in pos)
                if qs:
                    out.append(Delay(qs, ins.duration))
                continue
            if isinstance(ins, IfElse):
                out.append(IfElse(ins.condition, walk(ins.true_body),
                                  None if ins.false_body is None else walk(ins.false_body)))
                continue
            out.append(ins.remap(pos))
        return out

    local = QCircuit(len(active), circuit.num_clbits, name=circuit.name)
    local.data = walk(circuit.data)
    local.global_phase = circuit.global_phase
    return local


def _is_mapped(circuit: QCircuit, cal: DeviceCalibration) -> bool:
    if not circuit.metadata.get("physical") or circuit.num_qubits > cal.num_qubits:
        return False
    basis = set(cal.basis_gates) | {"gphase", "id", "delay", "barrier"}
    for ins in circuit.iter_ops():
        if isinstance(ins, GateOp):
            if ins.gate.name not in basis:
                return False
            if len(ins.qubits) == 2 and not cal.coupling_map.is_adjacent(*ins.qubits):
                return False
            if len(ins.qubits) > 2:
                return False
    return True


class NoisyHardwareEmulator:
    def __init__(self, calibration: DeviceCalibration | None = None, *, seed: int | None = None,
                 optimization_level: int = 1, max_density_qubits: int = 10, noisy: bool = True):
        self.calibration = calibration or DeviceCalibration.synthetic("linear", 5)
        self.optimization_level = optimization_level
        self.max_density_qubits = max_density_qubits
        self.noisy = noisy
        self.rng = np.random.default_rng(seed)
        self._lock = threading.Lock()

    @property
    def target(self) -> Target:
        return self.calibration.target()

    def compile(self, circuit: QCircuit) -> QCircuit:
        if _is_mapped(circuit, self.calibration):
            return circuit
        return transpile(circuit, self.target, optimization_level=self.optimization_level,
                         seed=int(self.rng.integers(1 << 30)))

    def run(self, program: str | QCircuit, shots: int = 1024) -> EmulatorResult:
        t0 = time.perf_counter()
        circuit = from_openqasm3(program) if isinstance(program, str) else program
        if circuit.parameters:
            raise ValueError(f"program has unbound inputs: {[p.name for p in circuit.parameters]}")
        if circuit.num_clbits == 0:
            raise ValueError("program measures nothing")
        compiled = self.compile(circuit)
        active = _active_qubits(compiled)
        local = _localize(compiled, active)
        nm = self.calibration.restricted_noise_model(active) if self.noisy else None
        k = len(active)
        with self._lock:
            seed = int(self.rng.integers(1 << 31))
        if k <= self.max_density_qubits:
            sim = DensityMatrixSimulator(seed=seed, noise_model=nm)
            method = "density"
        else:
            sim = StatevectorSimulator(seed=seed, noise_model=nm, trajectories=shots)
            method = "trajectories"
        prog = compile_circuit(local, dt=self.calibration.dt)
        theta = np.zeros((1, 0))
        res = sim.execute(prog, theta, [BitCounts()], shots=shots)[0][0]
        return EmulatorResult(dict(res), compiled, active, method, time.perf_counter() - t0)

    def describe(self) -> dict:
        cal = self.calibration
        return {"name": cal.name, "num_qubits": cal.num_qubits, "basis_gates": list(cal.basis_gates),
                "coupling_map": [list(e) for e in cal.coupling_map.edges], "calibration": cal.to_dict()}


class MockQPUBackend:
    """In-process QPU backend: a job store in front of a :class:`NoisyHardwareEmulator`.

    Implements the :class:`~qsimfr.runtime.qpu.BaseQPUBackend` protocol with
    optional artificial queueing latency and failure injection (for testing
    retry logic).
    """

    name = "qpu.mock"

    def __init__(self, emulator: NoisyHardwareEmulator | None = None, *, latency: float = 0.0,
                 failure_rate: float = 0.0, workers: int = 4, seed: int | None = None):
        self.emulator = emulator or NoisyHardwareEmulator(seed=seed)
        self.latency = latency
        self.failure_rate = failure_rate
        self._jobs: dict[str, dict[str, Any]] = {}
        self._pool = ThreadPoolExecutor(max_workers=workers)
        self._rng = np.random.default_rng(seed)
        self._lock = threading.Lock()

    @property
    def target(self) -> Target:
        return self.emulator.target

    def describe(self) -> dict:
        return self.emulator.describe()

    def _work(self, jid: str):
        job = self._jobs[jid]
        job["status"] = JobStatus.RUNNING.value
        if self.latency:
            time.sleep(self.latency)
        try:
            with self._lock:
                fail = self._rng.random() < self.failure_rate
            if fail:
                raise RuntimeError("injected device failure")
            res = self.emulator.run(job["program"], job["shots"])
            job["counts"] = res.counts
            job["status"] = JobStatus.COMPLETED.value
        except Exception as exc:  # noqa: BLE001 - reported through the job status
            job["error"] = f"{type(exc).__name__}: {exc}"
            job["status"] = JobStatus.FAILED.value

    def submit(self, program: str, shots: int) -> str:
        jid = uuid.uuid4().hex
        self._jobs[jid] = {"program": program, "shots": int(shots), "status": JobStatus.QUEUED.value}
        self._pool.submit(self._work, jid)
        return jid

    def status(self, job_id: str) -> str:
        return self._jobs[job_id]["status"]

    def result(self, job_id: str) -> dict[str, int]:
        job = self._jobs[job_id]
        if job["status"] != JobStatus.COMPLETED.value:
            raise RuntimeError(job.get("error") or f"job {job_id} is {job['status']}")
        return job["counts"]

    def error(self, job_id: str) -> str | None:
        return self._jobs[job_id].get("error")

    def run(self, program: str, shots: int = 1024, timeout: float = 600.0) -> dict[str, int]:
        jid = self.submit(program, shots)
        start = time.perf_counter()
        while not JobStatus(self.status(jid)).done:
            if time.perf_counter() - start > timeout:
                raise TimeoutError(jid)
            time.sleep(0.001)
        return self.result(jid)

