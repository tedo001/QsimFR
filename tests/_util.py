"""Shared numerical checks for the test-suite."""

from __future__ import annotations

import numpy as np

from qsimfr.ir import GateOp, QCircuit


def phase_fidelity(a: np.ndarray, b: np.ndarray) -> float:
    """|Tr(a^dag b)| / d: equals 1 iff a and b agree up to a global phase."""
    d = a.shape[0]
    return float(abs(np.trace(a.conj().T @ b)) / d)


def assert_equiv_up_to_phase(a: np.ndarray, b: np.ndarray, tol: float = 1e-9) -> None:
    f = phase_fidelity(np.asarray(a), np.asarray(b))
    assert f > 1 - tol, f"operators differ (|Tr(A^dag B)|/d = {f})"


def assert_routed_equivalent(original: QCircuit, routed: QCircuit, tol: float = 1e-9) -> None:
    """Check ``routed`` implements ``original`` given its initial/final layouts.

    Unused physical qubits start in |0> and must end in |0>.
    """
    n = original.num_qubits
    N = routed.num_qubits
    lay = routed.layout
    assert lay is not None
    U_in = original.to_matrix()
    U_out = routed.to_matrix()

    def embed(k: int, mapping: dict[int, int]) -> int:
        idx = 0
        for lq in range(n):
            if (k >> (n - 1 - lq)) & 1:
                idx |= 1 << (N - 1 - mapping[lq])
        return idx

    cols = U_out[:, [embed(k, lay.initial) for k in range(2**n)]]
    expected = np.zeros((2**N, 2**n), dtype=complex)
    for j in range(2**n):
        expected[embed(j, lay.final), :] = U_in[j, :]
    f = float(abs(np.trace(expected.conj().T @ cols)) / 2**n)
    assert f > 1 - tol, f"routed circuit is not equivalent (overlap {f})"


def assert_on_coupling_map(circuit: QCircuit, coupling) -> None:
    for ins in circuit.iter_ops():
        if isinstance(ins, GateOp) and len(ins.qubits) == 2:
            a, b = ins.qubits
            assert coupling.is_adjacent(a, b), f"{ins} acts on non-adjacent qubits"
        if isinstance(ins, GateOp):
            assert len(ins.qubits) <= 2


def random_circuit(n: int, depth: int, seed: int, two_qubit_fraction: float = 0.4) -> QCircuit:
    rng = np.random.default_rng(seed)
    qc = QCircuit(n)
    one = ["h", "x", "s", "t", "sx", "y"]
    rot = ["rx", "ry", "rz"]
    two = ["cx", "cz", "iswap", "swap", "cy"]
    for _ in range(depth):
        if n > 1 and rng.random() < two_qubit_fraction:
            a, b = (int(v) for v in rng.choice(n, 2, replace=False))
            if rng.random() < 0.3:
                qc.append(["rzz", "crx", "cp"][int(rng.integers(3))], [a, b], [float(rng.uniform(-3, 3))])
            else:
                qc.append(two[int(rng.integers(len(two)))], [a, b])
        else:
            q = int(rng.integers(n))
            if rng.random() < 0.5:
                qc.append(rot[int(rng.integers(3))], [q], [float(rng.uniform(-3, 3))])
            else:
                qc.append(one[int(rng.integers(len(one)))], [q])
    return qc


def haar_unitary(d: int, rng: np.random.Generator) -> np.ndarray:
    z = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))
