import numpy as np
import pytest

from qsimfr.ir import Hermitian, I, Observable, X, Y, Z, pauli_word, qwc_groups
from qsimfr.ir.measurements import ExpVal, Probs, expval, probs

PX = np.array([[0, 1], [1, 0]], dtype=complex)
PY = np.array([[0, -1j], [1j, 0]])
PZ = np.diag([1.0 + 0j, -1.0])


def test_pauli_algebra_matches_matrices():
    a = 0.5 * X(0) @ Z(1) + 2 * Y(1) - 0.25 * I()
    b = Z(0) + X(0) @ X(1)
    for expr, mat in [
        (a, 0.5 * np.kron(PX, PZ) + 2 * np.kron(np.eye(2), PY) - 0.25 * np.eye(4)),
        (a * b, (0.5 * np.kron(PX, PZ) + 2 * np.kron(np.eye(2), PY) - 0.25 * np.eye(4))
         @ (np.kron(PZ, np.eye(2)) + np.kron(PX, PX))),
    ]:
        assert np.allclose(expr.to_matrix(2), mat)


def test_commutator():
    c = (X(0) + Z(1)).commutator(Y(0))
    assert c == 2j * Z(0)
    assert (Z(0) @ Z(1)).commutator(X(0) @ X(1)) == Observable()


def test_from_string_and_hermiticity():
    h = Observable.from_string("0.5*Z0 Z1 - 1.2 * X0 + 1e-3*Y0 Y1 + 0.1")
    assert h.num_terms == 4
    assert h.is_hermitian
    assert np.allclose(h.to_matrix(2), h.to_matrix(2).conj().T)
    e = h.ground_energy()
    assert e == pytest.approx(np.linalg.eigvalsh(h.to_matrix(2))[0])


def test_qubitwise_commuting_groups():
    h = X(0) @ X(1) + Z(0) + Z(1) + Z(0) @ Z(1) + X(0) + Y(0) @ Y(1)
    groups = h.group_commuting()
    assert len(groups) == 3
    for g in groups:
        strings = [s for s, _ in g]
        for i, s in enumerate(strings):
            for t in strings[i + 1:]:
                assert s.qubitwise_commutes(t)
    total = sum(groups[1:], groups[0])
    assert total == h
    assert len(qwc_groups([s for s, _ in h])) == 3


def test_pauli_word_and_remap():
    p = pauli_word("XZ", [3, 1], coeff=2.0)
    assert p.wires == (1, 3)
    q = p.remap({3: 0, 1: 2})
    assert q == 2.0 * X(0) @ Z(2)


def test_hermitian_observable_embedding():
    m = np.array([[1, 2 - 1j], [2 + 1j, -3]])
    h = Hermitian(m, [1])
    full = h.to_matrix(2)
    assert np.allclose(full, np.kron(np.eye(2), m))
    with pytest.raises(ValueError):
        Hermitian(np.array([[0, 1], [0, 0]]), [0])


def test_measurement_processes():
    m = expval(Z(0) + X(1))
    assert isinstance(m, ExpVal) and m.wires == (0, 1)
    p = probs([2, 0])
    assert isinstance(p, Probs) and p.wires == (2, 0)
