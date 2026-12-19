# Benchmarks

Timing scripts for the simulators, gradient engines, transpiler and OpenQASM 3
front end. Each script also asserts a correctness property, so a fast but wrong
result fails loudly instead of producing a flattering number.

| Script | Measures | Checks |
| --- | --- | --- |
| `bench_simulators.py` | state-vector width scaling, parameter broadcasting, density-matrix cost with and without noise | fidelity with the dense unitary > 1 − 1e−10, Tr ρ = 1 |
| `bench_gradients.py` | full Jacobians via adjoint, parameter-shift and SPSA; torch forward+backward through `QKernel` | adjoint = parameter-shift = backprop to 1e−8 |
| `bench_transpiler.py` | SABRE SWAP count, CX count, depth and compile time on linear, grid and heavy-hex couplings | every CX on a coupling edge; unchanged output distribution |
| `bench_qasm.py` | export and parse throughput for symbolic, numeric and dynamic (feed-forward) programs | lossless round trip |

Run from this directory:

```bash
python run_all.py --quick
```

```bash
python bench_transpiler.py --repeat 3
```

Results are written as JSON to `benchmarks/results/` (ignored by git) together
with the Python, NumPy and package versions; pass `--no-save` to print only.
