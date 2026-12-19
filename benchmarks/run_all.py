"""Run every benchmark in turn (pass ``--quick`` for a short smoke run)."""

from __future__ import annotations

import sys
import time

import bench_gradients
import bench_qasm
import bench_simulators
import bench_transpiler

SUITES = [("simulators", bench_simulators), ("gradients", bench_gradients), ("transpiler", bench_transpiler),
          ("qasm", bench_qasm)]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    for name, module in SUITES:
        print(f"\n=== {name} " + "=" * (60 - len(name)))
        t0 = time.perf_counter()
        module.main(argv)
        print(f"[{name}: {time.perf_counter() - t0:.1f} s]")


if __name__ == "__main__":
    main()
