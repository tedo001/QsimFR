"""Framework-independent studio operations.

Every public function takes and returns JSON-compatible data, so the web
server stays a thin routing layer and everything here is testable directly.
Circuits travel in the :func:`~qsimfr.ir.serialize.circuit_to_dict` format;
gate parameters may also be plain strings such as ``"2*theta + pi/4"``.
"""

from __future__ import annotations

import keyword
import math
import re
import time
from typing import Any

import numpy as np

from .._version import __version__
from ..ir.circuit import Barrier, Delay, GateOp, Measurement, QCircuit, Reset
from ..ir.gates import get_gate
from ..ir.measurements import BitCounts, density_matrix, expval, state
from ..ir.observables import Observable, X, Y, Z
from ..ir.params import Param, ParamExpr
from ..ir.qasm3 import from_openqasm3
from ..ir.serialize import circuit_from_dict, circuit_to_dict
from ..ir.transpiler import CouplingMap
from ..runtime.devices import available_devices
from ..runtime.emulator import DeviceCalibration, NoisyHardwareEmulator
from ..simulators import DensityMatrixSimulator, NoiseModel, StatevectorSimulator

__all__ = [
    "StudioError",
    "PALETTE",
    "gate_palette",
    "build_circuit",
    "simulate",
    "topology",
    "export_qasm",
    "import_qasm",
    "export_python",
    "diagnostics",
    "pipeline",
    "info",
]

MAX_QUBITS = 12
MAX_DENSITY_QUBITS = 6
MAX_STATE_QUBITS = 10
MAX_SHOTS = 1_000_000

PALETTE = [
    ("h", "single"), ("x", "single"), ("y", "single"), ("z", "single"), ("s", "single"), ("sdg", "single"),
    ("t", "single"), ("tdg", "single"), ("sx", "single"),
    ("rx", "rotation"), ("ry", "rotation"), ("rz", "rotation"), ("p", "rotation"), ("u3", "rotation"),
    ("cx", "two"), ("cy", "two"), ("cz", "two"), ("ch", "two"), ("swap", "two"), ("iswap", "two"),
    ("crx", "two"), ("cry", "two"), ("crz", "two"), ("cp", "two"), ("rxx", "two"), ("ryy", "two"), ("rzz", "two"),
    ("ccx", "three"), ("cswap", "three"),
]
_SHORTCUT = {name for name, _ in PALETTE}
_RESERVED = {"pi", "tau", "euler", "sin", "cos", "tan", "exp", "ln", "log", "sqrt", "arcsin", "arccos", "arctan"}
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class StudioError(ValueError):
    """A request the studio cannot honour (reported to the client as HTTP 400)."""


def info() -> dict:
    return {"name": "QsimFR Studio", "version": __version__, "devices": available_devices(),
            "limits": {"qubits": MAX_QUBITS, "density_qubits": MAX_DENSITY_QUBITS, "shots": MAX_SHOTS}}


def gate_palette() -> list[dict]:
    out = []
    for name, group in PALETTE:
        g = get_gate(name)
        out.append({"name": name, "group": group, "num_qubits": g.num_qubits, "num_params": g.num_params,
                    "param_names": list(getattr(g, "param_names", ()) or ())})
    return out


# ---------------------------------------------------------------------------
# circuits
# ---------------------------------------------------------------------------
def _normalize_param(v: Any) -> Any:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if not math.isfinite(v):
            raise StudioError("parameters must be finite")
        return float(v)
    if isinstance(v, dict):
        return v
    if isinstance(v, str):
        text = v.strip()
        if not text:
            raise StudioError("empty parameter")
        try:
            return float(text)
        except ValueError:
            pass
        if len(text) > 200:
            raise StudioError("parameter expression too long")

        def brace(m):
            word = m.group(0)
            return word if word in _RESERVED else "{" + word + "}"

        return {"expr": _IDENT.sub(brace, text)}
    raise StudioError(f"unsupported parameter {v!r}")


def _normalize_spec(spec: dict) -> dict:
    if not isinstance(spec, dict):
        raise StudioError("circuit must be an object")
    out = dict(spec)
    if "num_qubits" in out and "qregs" not in out:
        out["qregs"] = [["q", int(out.pop("num_qubits"))]]
        out["cregs"] = [["c", int(out.pop("num_clbits", 0))]] if out.get("num_clbits") else []
    ops = []
    for op in out.get("ops", []):
        op = dict(op)
        if op.get("type", "gate") == "gate":
            op["type"] = "gate"
            op["params"] = [_normalize_param(p) for p in op.get("params", [])]
        ops.append(op)
    out["ops"] = ops
    return out


def build_circuit(payload: dict) -> QCircuit:
    """A circuit from ``{"qasm": ...}`` or ``{"circuit": <dict>}``."""
    try:
        if payload.get("qasm"):
            qc = from_openqasm3(str(payload["qasm"]))
        elif payload.get("circuit") is not None:
            qc = circuit_from_dict(_normalize_spec(payload["circuit"]))
        else:
            raise StudioError("send either 'circuit' or 'qasm'")
    except StudioError:
        raise
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        raise StudioError(f"invalid circuit: {exc}") from exc
    if qc.num_qubits == 0:
        raise StudioError("the circuit has no qubits")
    if qc.num_qubits > MAX_QUBITS:
        raise StudioError(f"the studio simulates at most {MAX_QUBITS} qubits")
    return qc


def _bindings(qc: QCircuit, values: dict | None) -> tuple[dict[Param, float], list[dict]]:
    values = values or {}
    out, listing = {}, []
    for p in qc.parameters:
        v = values.get(p.name, 0.0)
        try:
            v = float(v)
        except (TypeError, ValueError) as exc:
            raise StudioError(f"binding for {p.name!r} is not a number") from exc
        out[p] = v
        listing.append({"name": p.name, "value": v})
    return out, listing


def _needs_density(qc: QCircuit) -> bool:
    """True for resets, feed-forward, delays or gates after a measurement (not a single pure branch)."""
    measured = False
    for ins in qc.data:
        if isinstance(ins, Measurement):
            measured = True
        elif isinstance(ins, Barrier):
            continue
        elif isinstance(ins, GateOp):
            if measured:
                return True
        else:
            return True
    return False


def _noise_model(target: dict, n: int) -> NoiseModel | None:
    p1 = float(target.get("p1", 0.001))
    p2 = float(target.get("p2", 0.01))
    ro = float(target.get("readout", 0.0))
    for v in (p1, p2, ro):
        if not 0 <= v <= 1:
            raise StudioError("error probabilities must lie in [0, 1]")
    nm = NoiseModel.depolarizing(p1, p2, ro, num_qubits=n)
    t1, t2 = target.get("t1_us"), target.get("t2_us")
    if t1 and t2:
        t1, t2 = float(t1) * 1e-6, float(t2) * 1e-6
        if t2 > 2 * t1:
            raise StudioError("T2 cannot exceed 2*T1")
        nm.add_relaxation(t1, t2, range(n))
    return nm


def _complex_pairs(a: np.ndarray) -> list:
    return np.stack([a.real, a.imag], axis=-1).round(12).tolist()


def _reduced(t: np.ndarray, q: int, n: int) -> np.ndarray:
    """One-qubit reduced density matrix from a ``(2,)*2n`` tensor."""
    idx = list(range(2 * n))
    for i in range(n):
        if i != q:
            idx[n + i] = i  # contract ket and bra indices of traced qubits
    return np.einsum(t, idx, [q, n + q])


def _bloch_from_rho(rho: np.ndarray, n: int) -> list[list[float]]:
    t = rho.reshape((2,) * (2 * n))
    out = []
    for q in range(n):
        r = _reduced(t, q, n)
        out.append([2 * float(np.real(r[0, 1])), 2 * float(np.imag(r[1, 0])), float(np.real(r[0, 0] - r[1, 1]))])
    return out


def _hellinger_fidelity(p: dict[str, float], q: dict[str, float]) -> float:
    keys = set(p) | set(q)
    sp, sq = sum(p.values()) or 1.0, sum(q.values()) or 1.0
    bc = sum(math.sqrt(p.get(k, 0) / sp * q.get(k, 0) / sq) for k in keys)
    return float(bc**2)


def _counts_from_probs(p: np.ndarray, n: int, shots: int, rng: np.random.Generator) -> dict[str, int]:
    p = np.clip(np.asarray(p, dtype=float), 0, None)
    draws = rng.multinomial(shots, p / p.sum())
    return {format(i, f"0{n}b"): int(c) for i, c in enumerate(draws) if c}


def _reference_views(qc: QCircuit, bound: QCircuit, noise: NoiseModel | None, observables, shots, seed) -> dict:
    n = qc.num_qubits
    mid = _needs_density(bound)
    use_dm = noise is not None or mid
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {"method": "density_matrix" if use_dm else "statevector"}
    if use_dm:
        if n > MAX_DENSITY_QUBITS + 4:
            raise StudioError(f"noisy or mid-circuit simulation is limited to {MAX_DENSITY_QUBITS + 4} qubits")
        sim = DensityMatrixSimulator(noise_model=noise, seed=seed)
        rho = np.asarray(sim.run(bound, density_matrix()))
        p = np.real(np.diag(rho)).clip(0)
        out["statevector"] = None
    else:
        sim = StatevectorSimulator(seed=seed)
        psi = np.asarray(sim.run(bound, state()))
        p = np.abs(psi) ** 2
        rho = np.outer(psi, psi.conj()) if n <= MAX_DENSITY_QUBITS else None
        out["statevector"] = _complex_pairs(psi) if n <= MAX_STATE_QUBITS else None
    out["probabilities"] = [float(v) for v in p]
    if rho is not None:
        out["bloch"] = _bloch_from_rho(rho, n)
        out["purity"] = float(np.real(np.trace(rho @ rho)))
        out["density_matrix"] = {"re": np.real(rho).round(12).tolist(), "im": np.imag(rho).round(12).tolist()} \
            if n <= MAX_DENSITY_QUBITS else None
    else:
        vals = sim.run(bound, [expval(P(q)) for q in range(n) for P in (X, Y, Z)])
        b = np.asarray([float(v) for v in vals]).reshape(n, 3)
        out["bloch"] = b.tolist()
        out["purity"] = 1.0
        out["density_matrix"] = None
    if observables:
        res = []
        for text in observables:
            try:
                obs = Observable.from_string(text)
            except (ValueError, TypeError) as exc:
                res.append({"observable": text, "value": None, "error": f"cannot parse: {exc}"})
                continue
            if obs.min_qubits() > n:
                res.append({"observable": text, "value": None, "error": "acts outside the register"})
                continue
            if rho is not None:
                v = float(np.real(np.trace(rho @ obs.to_matrix(n))))
            else:
                v = float(sim.run(bound, expval(obs)))
            res.append({"observable": text, "value": v})
        out["expectations"] = res
    if bound.num_clbits:
        exact = sim.run(bound, BitCounts())
        out["classical_distribution"] = {k: float(v) for k, v in exact.items()}
        if shots:
            out["counts"] = {k: int(v) for k, v in sim.run(bound, BitCounts(), shots=shots).items()}
    elif shots:
        out["counts"] = _counts_from_probs(p, n, shots, rng)
    return out


def simulate(payload: dict) -> dict:
    """Run a circuit on an ideal, noisy or emulated-QPU target and return every view."""
    t0 = time.perf_counter()
    qc = build_circuit(payload)
    binds, listing = _bindings(qc, payload.get("bindings"))
    bound = qc.bind(binds) if binds else qc
    target = dict(payload.get("target") or {"kind": "ideal"})
    kind = target.get("kind", "ideal")
    shots = payload.get("shots")
    shots = None if shots in (None, "", 0) else int(shots)
    if shots is not None and not 1 <= shots <= MAX_SHOTS:
        raise StudioError(f"shots must lie in [1, {MAX_SHOTS}]")
    seed = payload.get("seed")
    seed = None if seed is None else int(seed)
    observables = list(payload.get("observables") or [])
    n = qc.num_qubits
    result: dict[str, Any] = {"num_qubits": n, "num_clbits": qc.num_clbits, "parameters": listing,
                              "target": kind, "qasm": bound.to_openqasm3(), "depth": bound.depth(),
                              "ops": bound.count_ops()}
    if kind == "ideal":
        result.update(_reference_views(qc, bound, None, observables, shots, seed))
    elif kind == "noisy":
        result.update(_reference_views(qc, bound, _noise_model(target, n), observables, shots, seed))
        result["ideal_probabilities"] = _reference_views(qc, bound, None, [], None, seed)["probabilities"]
    elif kind == "emulated":
        result.update(_emulate(qc, bound, target, shots or 2048, seed, observables))
    else:
        raise StudioError(f"unknown target kind {kind!r}")
    result["elapsed_ms"] = round(1000 * (time.perf_counter() - t0), 3)
    return result


def _calibration(target: dict) -> DeviceCalibration:
    topo = str(target.get("topology", "linear")).replace("-", "_")
    if topo not in ("linear", "ring", "grid", "heavy_hex", "full"):
        raise StudioError(f"unknown topology {topo!r}")
    quality = float(target.get("quality", 1.0))
    if not 0 <= quality <= 10:
        raise StudioError("quality must lie in [0, 10]")
    rows, cols = target.get("rows"), target.get("cols")
    nq = target.get("device_qubits")
    cal = DeviceCalibration.synthetic(topo, None if nq is None else int(nq), seed=int(target.get("seed", 7)),
                                      rows=None if rows is None else int(rows),
                                      cols=None if cols is None else int(cols), quality=quality)
    if cal.num_qubits > 64:
        raise StudioError("emulated devices are limited to 64 physical qubits")
    return cal


def _schedule_seconds(circuit: QCircuit, cal: DeviceCalibration) -> float:
    """Length of the as-soon-as-possible schedule of a compiled circuit on ``cal``.

    Virtual ``rz``/phase gates take no time; other gates use the calibrated
    durations (unknown 1q/2q gates fall back to ``sx``/``cx``), and measurement
    and reset take the calibrated measurement time.
    """
    ready = np.zeros(max(circuit.num_qubits, 1))
    one_q, two_q = cal.durations.get("sx", 35e-9), cal.durations.get("cx", 300e-9)
    for ins in circuit.iter_ops():
        qs = list(ins.qubits)
        if not qs:
            continue
        if isinstance(ins, Barrier):
            ready[qs] = ready[qs].max()
            continue
        if isinstance(ins, GateOp):
            name = ins.gate.name
            if name in ("rz", "p", "gphase", "id", "z", "s", "sdg", "t", "tdg"):
                d = 0.0
            else:
                d = cal.durations.get(name, one_q if len(qs) == 1 else two_q)
        elif isinstance(ins, (Measurement, Reset)):
            d = cal.measure_duration
        elif isinstance(ins, Delay):
            d = ins.duration.seconds(cal.dt)
        else:
            d = 0.0
        start = ready[qs].max()
        ready[qs] = start + d
    return float(ready.max())


def _emulate(qc: QCircuit, bound: QCircuit, target: dict, shots: int, seed, observables) -> dict:
    cal = _calibration(target)
    n = qc.num_qubits
    if n > cal.num_qubits:
        raise StudioError(f"the circuit needs {n} qubits but the device has {cal.num_qubits}")
    measured = bound if bound.num_clbits else bound.copy().measure_all()
    level = int(target.get("optimization_level", 2))
    emu = NoisyHardwareEmulator(cal, seed=seed, optimization_level=level)
    try:
        res = emu.run(measured, shots=shots)
    except ValueError as exc:
        raise StudioError(str(exc)) from exc
    ideal = _reference_views(qc, measured, None, observables, None, seed)
    ideal_dist = ideal.get("classical_distribution", {})
    compiled = res.compiled
    ops = compiled.count_ops()
    two_q = sum(1 for i in compiled.iter_ops() if isinstance(i, GateOp) and len(i.qubits) == 2)
    out = {k: ideal[k] for k in ("probabilities", "statevector", "bloch", "purity", "density_matrix",
                                 "expectations") if k in ideal}
    out.update({
        "method": res.method,
        "reference_state": True,
        "counts": {k: int(v) for k, v in res.counts.items()},
        "classical_distribution": ideal_dist,
        "hellinger_fidelity": _hellinger_fidelity(ideal_dist, res.counts),
        "device": topology_from_calibration(cal),
        "compiled": {
            "qasm": compiled.to_openqasm3(),
            "depth": compiled.depth(),
            "ops": ops,
            "two_qubit_gates": int(two_q),
            "active_qubits": [int(q) for q in res.active_qubits],
            "duration_us": round(_schedule_seconds(compiled, cal) * 1e6, 4),
            "emulation_ms": round(float(res.duration) * 1e3, 3),
        },
    })
    return out


# ---------------------------------------------------------------------------
# devices
# ---------------------------------------------------------------------------
def topology_from_calibration(cal: DeviceCalibration) -> dict:
    cm: CouplingMap = cal.coupling_map
    pos = cm.layout()
    edges = sorted({tuple(sorted(e)) for e in cm.edges})

    def finite(v):
        v = float(v)
        return None if not math.isfinite(v) else v

    return {
        "name": cal.name,
        "num_qubits": cm.num_qubits,
        "edges": [list(e) for e in edges],
        "positions": [list(pos[q]) for q in range(cm.num_qubits)],
        "t1_us": [None if finite(v) is None else finite(v) * 1e6 for v in cal.t1],
        "t2_us": [None if finite(v) is None else finite(v) * 1e6 for v in cal.t2],
        "error_1q": [float(v) for v in cal.error_1q],
        "error_2q": [float(cal.error_2q.get(tuple(e), cal.error_2q.get((e[1], e[0]), 0.0))) for e in edges],
        "readout_error": [float((a + b) / 2) for a, b in zip(cal.readout_p01, cal.readout_p10)],
        "basis_gates": list(cal.basis_gates),
    }


def topology(target: dict) -> dict:
    return topology_from_calibration(_calibration(target))


# ---------------------------------------------------------------------------
# import / export
# ---------------------------------------------------------------------------
def export_qasm(payload: dict) -> dict:
    qc = build_circuit(payload)
    return {"qasm": qc.to_openqasm3(), "parameters": [p.name for p in qc.parameters]}


def import_qasm(payload: dict) -> dict:
    qc = build_circuit({"qasm": payload.get("qasm", "")})
    spec = circuit_to_dict(qc)
    composable = all(op["type"] in ("gate", "measure", "reset", "barrier") and
                     (op["type"] != "gate" or (op["name"] in _SHORTCUT and "matrix" not in op))
                     for op in spec["ops"])
    return {"circuit": spec, "composable": composable, "num_qubits": qc.num_qubits,
            "num_clbits": qc.num_clbits, "parameters": [p.name for p in qc.parameters]}


def _py_name(name: str, used: set[str]) -> str:
    base = re.sub(r"\W", "_", name).strip("_") or "p"
    if base[0].isdigit() or keyword.iskeyword(base) or base in _RESERVED:
        base = f"p_{base}"
    out, k = base, 1
    while out in used:
        k += 1
        out = f"{base}_{k}"
    used.add(out)
    return out


def export_python(payload: dict) -> dict:
    """A runnable script that rebuilds and simulates the circuit with the qsimfr API."""
    qc = build_circuit(payload)
    binds = payload.get("bindings") or {}
    shots = int(payload.get("shots") or 1024)
    used: set[str] = set()
    names = {p: _py_name(p.name, used) for p in qc.parameters}

    def pexpr(v):
        if isinstance(v, ParamExpr):
            return v.to_qasm(lambda p: names[p])
        return repr(float(v))

    simple = all(
        (isinstance(i, GateOp) and i.gate.name in _SHORTCUT) or isinstance(i, (Measurement, Reset, Barrier))
        for i in qc.data)
    lines = ["import numpy as np", "", "from qsimfr import Param, QCircuit"]
    funcs = sorted({f for f in ("sin", "cos", "tan", "exp", "log", "sqrt", "arcsin", "arccos", "arctan")
                    if any(f + "(" in pexpr(p) for i in qc.iter_ops() if isinstance(i, GateOp) for p in i.params)})
    if funcs:
        lines.append(f"from qsimfr.ir import {', '.join(funcs)}")
    lines += ["from qsimfr.simulators import StatevectorSimulator", "", "pi = np.pi", ""]
    for p, var in names.items():
        lines.append(f"{var} = Param({p.name!r})")
    if names:
        lines.append("")
    if simple:
        lines.append(f"qc = QCircuit({qc.num_qubits}, {qc.num_clbits})")
        for ins in qc.data:
            if isinstance(ins, GateOp):
                args = [pexpr(p) for p in ins.params] + [str(q) for q in ins.qubits]
                lines.append(f"qc.{ins.gate.name}({', '.join(args)})")
            elif isinstance(ins, Measurement):
                lines.append(f"qc.measure({ins.qubit}, {ins.clbit})")
            elif isinstance(ins, Reset):
                lines.append(f"qc.reset({ins.qubit})")
            elif isinstance(ins, Barrier):
                lines.append(f"qc.barrier({', '.join(str(q) for q in ins.qubits)})")
    else:
        src = qc.to_openqasm3().replace('"""', '\\"\\"\\"')
        lines.append(f'qc = QCircuit.from_openqasm3("""{src}""")')
        if names:
            lines.append("params = {p.name: p for p in qc.parameters}")
            for p, var in names.items():
                lines.append(f"{var} = params[{p.name!r}]")
    lines.append("")
    bind_items = ", ".join(f"{var}: {float(binds.get(p.name, 0.0))!r}" for p, var in names.items())
    lines.append(f"bindings = {{{bind_items}}}")
    lines.append("sim = StatevectorSimulator(seed=7)")
    lines.append("print(sim.probabilities(qc, bindings=bindings))")
    if qc.num_clbits:
        lines.append(f"print(sim.bit_counts(qc, shots={shots}, bindings=bindings))")
    return {"python": "\n".join(lines) + "\n"}


# ---------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------
def _ansatz(kind: str, layers: Any):
    from ..nn.templates import HardwareEfficientAnsatz, StronglyEntanglingLayers

    if kind not in ("hea", "sel"):
        raise StudioError("ansatz must be 'hea' or 'sel'")

    def n_layers(n):
        if layers in ("scaled", None):
            return 2 * n
        k = int(layers)
        if not 1 <= k <= 40:
            raise StudioError("layers must lie in [1, 40]")
        return k

    def fn(qc, theta):
        if kind == "hea":
            HardwareEfficientAnsatz(theta.shape[0], rotations=("ry", "rz"), entangler="cz")(qc, theta)
        else:
            StronglyEntanglingLayers(theta.shape[0])(qc, theta)

    def shape(n):
        return (n_layers(n), n, 2 if kind == "hea" else 3)

    return fn, shape


def diagnostics(payload: dict) -> dict:
    """Barren-plateau scan plus expressibility and entangling capability per register size."""
    from ..algos.diagnostics import barren_plateau_scan, entangling_capability, expressibility

    qubits = sorted({int(q) for q in payload.get("qubits", [2, 3, 4, 5, 6])})
    if not qubits or qubits[0] < 1 or qubits[-1] > 8 or len(qubits) > 8:
        raise StudioError("qubits must be 1-8 values in [1, 8]")
    samples = int(payload.get("samples", 150))
    if not 10 <= samples <= 500:
        raise StudioError("samples must lie in [10, 500]")
    seed = int(payload.get("seed", 0))
    fn, shape = _ansatz(str(payload.get("ansatz", "hea")), payload.get("layers", "scaled"))
    t0 = time.perf_counter()
    scans = {}
    for obs in ("global", "local"):
        r = barren_plateau_scan(fn, qubits, param_shape=shape, observable=obs, num_samples=samples, seed=seed,
                                param_index=None)
        scans[obs] = r.to_dict()
    rows = []
    for n in qubits:
        e = expressibility(fn, n, param_shape=shape, num_samples=samples, seed=seed)
        c = entangling_capability(fn, n, param_shape=shape, num_samples=min(samples, 200), seed=seed)
        rows.append({"num_qubits": n, "num_parameters": int(np.prod(shape(n))), "expressibility_kl": e.kl_divergence,
                     "entangling_capability": c})
    return {"qubits": qubits, "barren_plateau": scans, "per_size": rows,
            "elapsed_ms": round(1000 * (time.perf_counter() - t0), 1)}


# ---------------------------------------------------------------------------
# hybrid pipeline
# ---------------------------------------------------------------------------
def _dataset(name: str, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if name == "moons":
        t = rng.uniform(0, np.pi, n)
        lab = rng.integers(0, 2, n)
        x = np.where(lab == 0, np.cos(t), 1 - np.cos(t))
        y = np.where(lab == 0, np.sin(t), 0.5 - np.sin(t))
        X = np.c_[x, y] + rng.normal(0, 0.12, (n, 2))
    elif name == "circles":
        lab = rng.integers(0, 2, n)
        r = np.where(lab == 0, 1.0, 0.45) + rng.normal(0, 0.08, n)
        a = rng.uniform(0, 2 * np.pi, n)
        X = np.c_[r * np.cos(a), r * np.sin(a)]
    elif name == "xor":
        X = rng.uniform(-1, 1, (n, 2))
        lab = (X[:, 0] * X[:, 1] > 0).astype(int)
    elif name == "blobs":
        lab = rng.integers(0, 2, n)
        X = rng.normal(0, 0.45, (n, 2)) + np.where(lab[:, None] == 0, -0.8, 0.8)
    else:
        raise StudioError("dataset must be moons, circles, xor or blobs")
    return X, lab.astype(int)


def pipeline(payload: dict) -> dict:
    """Train ``scale -> encode -> ansatz -> <Z> -> linear`` on a toy dataset; return curves and a decision map."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise StudioError("the pipeline view needs torch installed") from exc
    from ..ir.observables import Z as Zop
    from ..nn.templates import (
        AngleEncoding,
        HardwareEfficientAnsatz,
        IQPEncoding,
        StronglyEntanglingLayers,
        ZZFeatureMap,
    )
    from ..nn.torch_layer import HybridQNNLayer

    seed = int(payload.get("seed", 0))
    rng = np.random.default_rng(seed)
    samples = int(payload.get("samples", 120))
    epochs = int(payload.get("epochs", 30))
    layers = int(payload.get("layers", 2))
    nq = int(payload.get("num_qubits", 2))
    lr = float(payload.get("lr", 0.1))
    if not 20 <= samples <= 400 or not 1 <= epochs <= 200 or not 1 <= layers <= 8 or not 2 <= nq <= 6:
        raise StudioError("samples in [20, 400], epochs in [1, 200], layers in [1, 8], qubits in [2, 6]")
    enc_name = str(payload.get("encoding", "angle"))
    anz_name = str(payload.get("ansatz", "sel"))
    encodings = {"angle": AngleEncoding("Y", hadamard=True), "iqp": IQPEncoding(1), "zz": ZZFeatureMap(1)}
    if enc_name not in encodings:
        raise StudioError("encoding must be angle, iqp or zz")
    if anz_name == "sel":
        ansatz = StronglyEntanglingLayers(layers)
    elif anz_name == "hea":
        ansatz = HardwareEfficientAnsatz(layers, rotations=("ry", "rz"), entangler="cz", final_rotation=True)
    else:
        raise StudioError("ansatz must be sel or hea")
    target = dict(payload.get("target") or {"kind": "ideal"})
    if target.get("kind", "ideal") == "ideal":
        dev_kw: dict[str, Any] = {"device": "sim.statevector"}
    elif target.get("kind") == "noisy":
        dev_kw = {"device": "sim.density", "noise_model": _noise_model(target, nq)}
    else:
        raise StudioError("pipelines train on ideal or noisy simulators")

    X, y = _dataset(str(payload.get("dataset", "moons")), samples, rng)
    lo, hi = X.min(axis=0), X.max(axis=0)

    def scale(A):
        return (A - lo) / np.where(hi - lo > 0, hi - lo, 1) * np.pi

    enc = encodings[enc_name]

    def circuit(qc, x, w):
        feats = [x[i % 2] for i in range(nq)]
        enc(qc, feats)
        ansatz(qc, w)
        return [expval(Zop(q)) for q in range(nq)]

    torch.manual_seed(seed)
    qlayer = HybridQNNLayer(circuit, {"w": ansatz.shape(nq)}, num_qubits=nq, seed=seed, init="normal",
                            init_scale=0.5, **dev_kw)
    head = torch.nn.Linear(nq, 1).double()
    model = torch.nn.Sequential(qlayer, head)
    split = int(0.75 * samples)
    Xs = torch.as_tensor(scale(X), dtype=torch.float64)
    yt = torch.as_tensor(y, dtype=torch.float64)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.functional.binary_cross_entropy_with_logits
    history = []
    t0 = time.perf_counter()
    for ep in range(epochs):
        opt.zero_grad()
        logits = model(Xs[:split]).reshape(-1)
        loss = loss_fn(logits, yt[:split])
        loss.backward()
        opt.step()
        with torch.no_grad():
            all_logits = model(Xs).reshape(-1)
            pred = (all_logits > 0).double()
            train_acc = float((pred[:split] == yt[:split]).double().mean())
            test_acc = float((pred[split:] == yt[split:]).double().mean())
        history.append({"epoch": ep + 1, "loss": float(loss.detach()), "train_accuracy": train_acc,
                        "test_accuracy": test_acc})
    res = 25
    gx = np.linspace(lo[0], hi[0], res)
    gy = np.linspace(lo[1], hi[1], res)
    G = np.array([[a, b] for b in gy for a in gx])
    with torch.no_grad():
        grid_p = torch.sigmoid(model(torch.as_tensor(scale(G), dtype=torch.float64)).reshape(-1)).numpy()
    return {
        "stages": [
            {"name": "scale", "kind": "classical", "detail": "min-max to [0, pi]"},
            {"name": enc_name, "kind": "quantum", "detail": type(enc).__name__},
            {"name": anz_name, "kind": "quantum", "detail": f"{type(ansatz).__name__} x{layers}"},
            {"name": "measure", "kind": "quantum", "detail": f"<Z_i>, i < {nq}"},
            {"name": "linear", "kind": "classical", "detail": f"Linear({nq} -> 1) + sigmoid"},
        ],
        "history": history,
        "points": [{"x": float(a), "y": float(b), "label": int(c), "split": "train" if i < split else "test"}
                   for i, ((a, b), c) in enumerate(zip(X, y))],
        "grid": {"x": gx.tolist(), "y": gy.tolist(), "p": grid_p.reshape(res, res).round(6).tolist()},
        "circuit_qasm": qlayer.circuit(scale(X[:1])[0]).to_openqasm3(),
        "elapsed_ms": round(1000 * (time.perf_counter() - t0), 1),
    }
