"""Shared helpers for the benchmark scripts: circuits, timing and result files."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path
from typing import Callable

import numpy as np

from qsimfr import Param, QCircuit, __version__

RESULTS = Path(__file__).with_name("results")


def layered_circuit(n: int, layers: int, *, symbolic: bool = False, seed: int = 0) -> tuple[QCircuit, dict]:
    """RY/RZ rotation layers with a CX ladder: the usual hardware-efficient shape.

    Returns the circuit and a binding for every parameter (empty when numeric).
    """
    rng = np.random.default_rng(seed)
    qc = QCircuit(n)
    bindings: dict = {}
    k = 0
    for _ in range(layers):
        for q in range(n):
            for gate in ("ry", "rz"):
                value = float(rng.uniform(-np.pi, np.pi))
                if symbolic:
                    p = Param(f"t{k}")
                    bindings[p] = value
                    getattr(qc, gate)(p, q)
                else:
                    getattr(qc, gate)(value, q)
                k += 1
        for q in range(n - 1):
            qc.cx(q, q + 1)
    return qc, bindings


def random_two_qubit_circuit(n: int, num_gates: int, *, seed: int = 0) -> QCircuit:
    """Random CX/CZ pairs over all qubits, interleaved with single-qubit gates."""
    rng = np.random.default_rng(seed)
    qc = QCircuit(n)
    for _ in range(num_gates):
        a, b = rng.choice(n, size=2, replace=False)
        qc.h(int(a))
        if rng.random() < 0.5:
            qc.cx(int(a), int(b))
        else:
            qc.cz(int(a), int(b))
        qc.rz(float(rng.uniform(0, 2 * np.pi)), int(b))
    return qc


def qft(n: int) -> QCircuit:
    qc = QCircuit(n)
    for j in range(n):
        qc.h(j)
        for k in range(j + 1, n):
            qc.cp(np.pi / 2 ** (k - j), k, j)
    for j in range(n // 2):
        qc.swap(j, n - 1 - j)
    return qc


def timeit(fn: Callable[[], object], *, repeat: int = 5, min_time: float = 0.05) -> dict:
    """Median and best wall time of ``fn`` (seconds), after one warm-up call."""
    fn()
    times = []
    t_start = time.perf_counter()
    for i in range(max(repeat, 1)):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
        if i >= 1 and time.perf_counter() - t_start > max(min_time, 0) * repeat * 20:
            break
    return {"median_s": statistics.median(times), "best_s": min(times), "runs": len(times)}


def parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--quick", action="store_true", help="small sizes, for a smoke run")
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--no-save", action="store_true", help="print only; do not write benchmarks/results/")
    return p


def environment() -> dict:
    return {"qsimfr": __version__, "python": platform.python_version(), "numpy": np.__version__,
            "machine": platform.machine(), "system": platform.system()}


def save(name: str, rows: list[dict], *, enabled: bool = True) -> Path | None:
    if not enabled:
        return None
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps({"benchmark": name, "environment": environment(), "rows": rows}, indent=2))
    return path


def table(rows: list[dict], columns: list[str]) -> str:
    def cell(v):
        if isinstance(v, bool):
            return "yes" if v else "NO"
        if isinstance(v, float):
            if v != v:  # NaN
                return ""
            if 100 <= abs(v) < 1e9:
                return f"{v:,.0f}"
            return f"{v:.3e}" if (v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e9)) else f"{v:.4f}"
        return str(v)

    data = [[cell(r.get(c, "")) for c in columns] for r in rows]
    widths = [max(len(c), *(len(d[i]) for d in data)) if data else len(c) for i, c in enumerate(columns)]
    lines = ["  ".join(c.rjust(w) for c, w in zip(columns, widths)),
             "  ".join("-" * w for w in widths)]
    lines += ["  ".join(v.rjust(w) for v, w in zip(d, widths)) for d in data]
    return "\n".join(lines)
