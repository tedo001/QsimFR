"""Cost of the gradient engines (adjoint, parameter-shift, SPSA, torch backprop).

For each register width the full Jacobian of a sum-of-Z cost is computed for a
layered ansatz; adjoint and parameter-shift results are cross-checked.
"""

from __future__ import annotations

import numpy as np
from _common import layered_circuit, parser, save, table, timeit

from qsimfr import Observable, expval
from qsimfr.runtime import HybridExecutor
from qsimfr.simulators.program import compile_circuit


def cost(n: int) -> Observable:
    return Observable.from_string(" + ".join(f"Z{q}" for q in range(n)))


def engines(widths, layers, repeat):
    ex = HybridExecutor("sim.statevector", seed=0)
    rows = []
    for n in widths:
        qc, bindings = layered_circuit(n, layers, symbolic=True, seed=n)
        program = compile_circuit(qc)
        ms = [expval(cost(n))]
        row = {"n": n, "params": len(bindings)}
        jac = {}
        for method in ("adjoint", "parameter-shift", "spsa"):
            res = timeit(lambda m=method, p=program, b=bindings, o=ms: ex.jacobian(p, b, o, diff_method=m),
                         repeat=repeat)
            row[f"{method}_s"] = res["median_s"]
            jac[method] = ex.jacobian(program, bindings, ms, diff_method=method)
        row["adjoint_vs_ps"] = float(np.max(np.abs(jac["adjoint"] - jac["parameter-shift"])))
        rows.append(row)
    return rows


def torch_backprop(widths, layers, repeat):
    try:
        import torch
    except ImportError:  # pragma: no cover - optional dependency
        return []
    from qsimfr.runtime import QKernel

    rows = []
    for n in widths:
        obs = cost(n)

        def circuit(qc, w, n=n, obs=obs):
            for layer in range(layers):
                for q in range(n):
                    qc.ry(w[layer, q, 0], q)
                    qc.rz(w[layer, q, 1], q)
                for q in range(n - 1):
                    qc.cx(q, q + 1)
            return expval(obs)

        row = {"n": n}
        grads = {}
        for method in ("backprop", "adjoint", "parameter-shift"):
            kernel = QKernel(circuit, num_qubits=n, diff_method=method)
            w = torch.tensor(np.random.default_rng(n).uniform(-np.pi, np.pi, (layers, n, 2)), requires_grad=True)

            def step(kernel=kernel, w=w):
                w.grad = None
                torch.as_tensor(kernel(w)).sum().backward()

            row[f"{method}_s"] = timeit(step, repeat=repeat)["median_s"]
            step()
            grads[method] = w.grad.detach().numpy().copy()
        row["max_grad_diff"] = float(max(np.max(np.abs(grads["backprop"] - g)) for g in grads.values()))
        rows.append(row)
    return rows


def main(argv=None):
    args = parser(__doc__.splitlines()[0]).parse_args(argv)
    widths = [2, 4, 6] if args.quick else [2, 4, 6, 8, 10, 12]
    layers = 2 if args.quick else 3
    rows = engines(widths, layers, args.repeat)
    print(f"Jacobian of sum_i <Z_i> for a {layers}-layer RY/RZ + CX ansatz")
    print(table(rows, ["n", "params", "adjoint_s", "parameter-shift_s", "spsa_s", "adjoint_vs_ps"]))
    assert all(r["adjoint_vs_ps"] < 1e-8 for r in rows), "adjoint and parameter-shift disagree"
    trows = torch_backprop(widths, layers, args.repeat)
    if trows:
        print("\ntorch: forward + backward through QKernel")
        print(table(trows, ["n", "backprop_s", "adjoint_s", "parameter-shift_s", "max_grad_diff"]))
        assert all(r["max_grad_diff"] < 1e-8 for r in trows), "torch gradients disagree between engines"
    path = save("gradients", [{"suite": "engines", **r} for r in rows] + [{"suite": "torch", **r} for r in trows],
                enabled=not args.no_save)
    if path:
        print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
