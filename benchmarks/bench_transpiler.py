"""SABRE routing quality and compile time on linear, grid and heavy-hex devices.

Every routed circuit is checked: two-qubit gates must sit on coupling edges,
and for small registers the compiled circuit must reproduce the original
output distribution.
"""

from __future__ import annotations

from _common import parser, qft, random_two_qubit_circuit, save, table, timeit

from qsimfr.ir.circuit import GateOp
from qsimfr.ir.measurements import BitCounts
from qsimfr.ir.transpiler import CouplingMap, transpile
from qsimfr.simulators import StatevectorSimulator

BASIS = ("rz", "sx", "x", "cx")


def devices(quick: bool):
    yield "linear-16", CouplingMap.linear(16)
    yield "grid-4x4", CouplingMap.grid(4, 4)
    yield "heavy-hex-1x2", CouplingMap.heavy_hex(1, 2)
    if not quick:
        yield "heavy-hex-2x2", CouplingMap.heavy_hex(2, 2)


def two_qubit_gates(qc):
    return [ins for ins in qc.iter_ops() if isinstance(ins, GateOp) and len(ins.qubits) == 2]


def check_mapped(compiled, cm: CouplingMap) -> bool:
    return all(cm.is_adjacent(*ins.qubits) for ins in two_qubit_gates(compiled))


def logical_distribution(qc, compiled, sim) -> float:
    """Total-variation distance between the original and compiled measurement distributions."""
    ref = qc.copy().measure_all()
    if not compiled.num_clbits:
        return float("nan")
    # simulate only the physical qubits the compiled program touches
    active = sorted({q for ins in compiled.iter_ops() for q in ins.qubits})
    out = compiled.remap_qubits({q: i for i, q in enumerate(active)}, len(active))
    p_ref = sim.run(ref, BitCounts())
    p_out = sim.run(out, BitCounts())
    keys = set(p_ref) | set(p_out)
    return 0.5 * sum(abs(p_ref.get(k, 0.0) - p_out.get(k, 0.0)) for k in keys)


def main(argv=None):
    args = parser(__doc__.splitlines()[0]).parse_args(argv)
    sizes = [5, 8] if args.quick else [5, 8, 10, 12]
    sim = StatevectorSimulator(seed=0)
    rows = []
    for dev_name, cm in devices(args.quick):
        for kind in ("qft", "random"):
            for n in sizes:
                if n > cm.num_qubits:
                    continue
                qc = qft(n) if kind == "qft" else random_two_qubit_circuit(n, 6 * n, seed=n)
                measured = qc.copy().measure_all()
                for level in (1, 2):
                    compiled = transpile(measured, coupling_map=cm, basis_gates=BASIS, optimization_level=level,
                                         seed=11)
                    t = timeit(lambda c=measured, m=cm, lv=level: transpile(c, coupling_map=m, basis_gates=BASIS,
                                                                            optimization_level=lv, seed=11),
                               repeat=args.repeat)
                    row = {"device": dev_name, "circuit": kind, "n": n, "level": level,
                           "twoq_in": len(two_qubit_gates(qc)),
                           "cx_out": sum(1 for ins in two_qubit_gates(compiled) if ins.gate.name == "cx"),
                           "swaps": int(compiled.metadata.get("num_swaps", 0)),
                           "depth_out": compiled.depth(), "compile_s": t["median_s"],
                           "mapped": check_mapped(compiled, cm)}
                    if n <= 8:
                        row["tvd"] = logical_distribution(qc, compiled, sim)
                    rows.append(row)
    print(table(rows, ["device", "circuit", "n", "level", "twoq_in", "cx_out", "swaps", "depth_out", "compile_s",
                       "mapped", "tvd"]))
    assert all(r["mapped"] for r in rows), "a routed circuit uses a pair that is not coupled"
    assert all(r.get("tvd", 0.0) < 1e-9 for r in rows), "compiled circuit changed the output distribution"
    path = save("transpiler", rows, enabled=not args.no_save)
    if path:
        print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
