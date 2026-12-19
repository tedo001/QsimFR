"""OpenQASM 3 export and parse throughput, with a lossless round-trip check.

Programs include symbolic parameters, mid-circuit measurement and classical
control flow, so the round trip covers more than straight-line gate lists.
"""

from __future__ import annotations

import numpy as np
from _common import layered_circuit, parser, random_two_qubit_circuit, save, table, timeit

from qsimfr import from_openqasm3, to_openqasm3
from qsimfr.ir.serialize import circuit_to_dict


def dynamic_circuit(n: int, rounds: int) -> str:
    """Repeated mid-circuit parity checks with feed-forward corrections."""
    lines = ["OPENQASM 3.0;", 'include "stdgates.inc";', "input float[64] phi;", f"qubit[{n + 1}] q;",
             f"bit[{rounds}] m;"]
    for r in range(rounds):
        lines += [f"ry(phi + {r}) q[{r % n}];", f"cx q[{r % n}], q[{n}];", f"m[{r}] = measure q[{n}];",
                  f"if (m[{r}]) {{ x q[{n}]; rz(phi / 2) q[{(r + 1) % n}]; }}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    args = parser(__doc__.splitlines()[0]).parse_args(argv)
    sizes = [(4, 4), (8, 8), (16, 8)] if args.quick else [(4, 4), (8, 8), (16, 16), (32, 16), (64, 16)]
    rows = []
    for n, layers in sizes:
        cases = {
            "layered-symbolic": layered_circuit(n, layers, symbolic=True, seed=n)[0],
            "random-numeric": random_two_qubit_circuit(n, 10 * n, seed=n),
            "dynamic": from_openqasm3(dynamic_circuit(n, 2 * layers)),
        }
        for name, qc in cases.items():
            text = to_openqasm3(qc)
            back = from_openqasm3(text)
            lossless = circuit_to_dict(back) == circuit_to_dict(qc) and to_openqasm3(back) == text
            t_out = timeit(lambda qc=qc: to_openqasm3(qc), repeat=args.repeat)
            t_in = timeit(lambda text=text: from_openqasm3(text), repeat=args.repeat)
            ops = len(circuit_to_dict(qc)["ops"])
            rows.append({"case": name, "n": n, "ops": ops, "chars": len(text), "export_s": t_out["median_s"],
                         "parse_s": t_in["median_s"], "parse_ops_per_s": ops / t_in["median_s"],
                         "lossless": lossless})
    print(table(rows, ["case", "n", "ops", "chars", "export_s", "parse_s", "parse_ops_per_s", "lossless"]))
    assert all(r["lossless"] for r in rows), "OpenQASM 3 round trip was not lossless"
    print(f"\nmedian parse throughput: {np.median([r['parse_ops_per_s'] for r in rows]):,.0f} ops/s")
    path = save("qasm", rows, enabled=not args.no_save)
    if path:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
