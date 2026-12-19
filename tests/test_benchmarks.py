"""Smoke runs of the benchmark scripts: each one asserts its own correctness checks."""

import importlib
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks"


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH_DIR))

    def load(name):
        return importlib.import_module(name)

    return load


@pytest.mark.parametrize("name", ["bench_simulators", "bench_qasm",
                                  pytest.param("bench_gradients", marks=pytest.mark.torch),
                                  pytest.param("bench_transpiler", marks=pytest.mark.slow)])
def test_benchmark_quick_run(bench, name, capsys):
    bench(name).main(["--quick", "--repeat", "1", "--no-save"])
    out = capsys.readouterr().out
    assert out.strip()
    assert "wrote" not in out  # --no-save leaves benchmarks/results/ alone
