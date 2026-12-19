"""State-vector and density-matrix simulation cost as width and batch size grow.

Each row also records a correctness check: the state-vector result is
compared with the circuit's dense unitary (where that is affordable) and the
density matrix's trace is checked after a noisy run.
"""

from __future__ import annotations

import numpy as np
from _common import layered_circuit, parser, save, table, timeit

from qsimfr import Z, density_matrix, expval, param_array, state
from qsimfr.simulators import DensityMatrixSimulator, NoiseModel, StatevectorSimulator
from qsimfr.simulators.program import compile_circuit


def statevector_width(widths, layers, repeat):
    sim = StatevectorSimulator(seed=0)
    rows = []
    for n in widths:
        qc, _ = layered_circuit(n, layers, seed=n)
        res = timeit(lambda qc=qc: sim.run(qc, state()), repeat=repeat)
        row = {"n": n, "layers": layers, "gates": len(qc.data), **res}
        if n <= 10:
            psi = np.asarray(sim.run(qc, state()))
            ref = qc.to_matrix()[:, 0]
            row["fidelity"] = float(abs(np.vdot(ref, psi)) ** 2)
            row["infidelity"] = max(0.0, 1.0 - row["fidelity"])
        rows.append(row)
    return rows


def statevector_batch(n, layers, batches, repeat):
    """Parameter broadcasting: one compiled program, ``b`` parameter sets per call."""
    import qsimfr

    theta = param_array("theta", (layers, n))
    qc = qsimfr.QCircuit(n)
    for layer in range(layers):
        for q in range(n):
            qc.ry(theta[layer, q], q)
        for q in range(n - 1):
            qc.cx(q, q + 1)
    program = compile_circuit(qc)
    sim = StatevectorSimulator(seed=0)
    ms = [expval(Z(0) @ Z(n - 1))]
    rows = []
    rng = np.random.default_rng(1)
    for b in batches:
        values = rng.uniform(-np.pi, np.pi, size=(b, layers, n))
        slots = program.slot_values({theta[idx]: values[(slice(None), *idx)] for idx in np.ndindex(theta.shape)})
        res = timeit(lambda slots=slots: sim.execute(program, slots, ms), repeat=repeat)
        rows.append({"n": n, "batch": b, **res, "per_circuit_s": res["median_s"] / b})
    return rows


def density_width(widths, layers, repeat):
    rows = []
    for n in widths:
        qc, _ = layered_circuit(n, layers, seed=n)
        noise = NoiseModel.depolarizing(0.001, 0.01, readout=0.0, num_qubits=n)
        ideal = DensityMatrixSimulator(seed=0)
        noisy = DensityMatrixSimulator(seed=0, noise_model=noise)
        t_ideal = timeit(lambda s=ideal, c=qc: s.run(c, density_matrix()), repeat=repeat)
        t_noisy = timeit(lambda s=noisy, c=qc: s.run(c, density_matrix()), repeat=repeat)
        rho = np.asarray(noisy.run(qc, density_matrix()))
        rows.append({"n": n, "ideal_median_s": t_ideal["median_s"], "noisy_median_s": t_noisy["median_s"],
                     "trace_error": float(abs(np.trace(rho) - 1)),
                     "purity": float(np.real(np.trace(rho @ rho)))})
    return rows


def main(argv=None):
    args = parser(__doc__.splitlines()[0]).parse_args(argv)
    widths = [2, 4, 6, 8, 10, 12] if args.quick else [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
    dm_widths = [2, 3, 4, 5, 6] if args.quick else [2, 3, 4, 5, 6, 7, 8, 9, 10]
    batches = [1, 8, 64] if args.quick else [1, 4, 16, 64, 256, 1024]
    layers = 4

    sv = statevector_width(widths, layers, args.repeat)
    print("state vector, width scaling")
    print(table(sv, ["n", "gates", "median_s", "best_s", "infidelity"]))
    bt = statevector_batch(10 if not args.quick else 6, layers, batches, args.repeat)
    print("\nstate vector, parameter broadcasting")
    print(table(bt, ["n", "batch", "median_s", "per_circuit_s"]))
    dm = density_width(dm_widths, 2, args.repeat)
    print("\ndensity matrix, width scaling (depolarizing noise)")
    print(table(dm, ["n", "ideal_median_s", "noisy_median_s", "trace_error", "purity"]))

    assert all(r.get("fidelity", 1.0) > 1 - 1e-10 for r in sv), "state-vector fidelity check failed"
    assert all(r["trace_error"] < 1e-10 for r in dm), "trace check failed"
    path = save("simulators", [{"suite": "statevector_width", **r} for r in sv]
                + [{"suite": "statevector_batch", **r} for r in bt]
                + [{"suite": "density_width", **r} for r in dm], enabled=not args.no_save)
    if path:
        print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
