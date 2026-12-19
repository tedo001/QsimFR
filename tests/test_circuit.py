import numpy as np
import pytest

from qsimfr.ir import (
    CircuitError,
    GateOp,
    IfElse,
    Measurement,
    Param,
    ParameterVector,
    QCircuit,
    get_gate,
)

from ._util import assert_equiv_up_to_phase, random_circuit


def bell():
    qc = QCircuit(2)
    qc.h(0).cx(0, 1)
    return qc


def test_builder_validation():
    qc = QCircuit(2)
    with pytest.raises(CircuitError):
        qc.cx(0, 2)
    with pytest.raises(CircuitError):
        qc.append("rx", [0], [])
    with pytest.raises(CircuitError):
        qc.append("cx", [0])


def test_to_matrix_bell_and_ordering():
    u = bell().to_matrix()
    psi = u[:, 0]
    assert np.allclose(psi, np.array([1, 0, 0, 1]) / np.sqrt(2))
    # qubit 0 is the most significant bit
    qc = QCircuit(2)
    qc.x(0)
    assert np.argmax(np.abs(qc.to_matrix()[:, 0])) == 2


def test_parameters_bind_and_symbolic_expressions():
    t = Param("t")
    w = ParameterVector("w", 2)
    qc = QCircuit(2)
    qc.rx(2 * t, 0).ry(w[0] + w[1], 1).rzz(np.sin(t), 0, 1)
    assert [p.name for p in qc.parameters] == ["t", "w[0]", "w[1]"]
    bound = qc.bind({t: 0.3, "w[0]": 0.1, w[1]: 0.2})
    assert bound.parameters == []
    ref = QCircuit(2)
    ref.rx(0.6, 0).ry(0.3, 1).rzz(np.sin(0.3), 0, 1)
    assert np.allclose(bound.to_matrix(), ref.to_matrix())
    partial = qc.bind({t: 1.0})
    assert [p.name for p in partial.parameters] == ["w[0]", "w[1]"]
    with pytest.raises(CircuitError):
        qc.bind({t: 1.0}, strict=True)


def test_inverse_and_compose(rng):
    qc = random_circuit(3, 40, seed=3)
    ident = qc.compose(qc.inverse())
    assert_equiv_up_to_phase(ident.to_matrix(), np.eye(8))
    sub = QCircuit(2)
    sub.h(0).cx(0, 1)
    big = QCircuit(3).compose(sub, qubits=[2, 0])
    assert [ins.qubits for ins in big.data] == [(2,), (2, 0)]


def test_decompose_preserves_unitary():
    qc = QCircuit(3)
    qc.ccx(0, 1, 2).cswap(2, 0, 1).cu(0.3, 0.2, -0.1, 0.4, 1, 2).iswap(0, 2).crx(0.7, 2, 0)
    qc.pauliexp(0.9, "XYZ", [0, 1, 2])
    qc.controlled("h", [0], [2], ctrl_state="0")
    dec = qc.decompose()
    assert_equiv_up_to_phase(dec.to_matrix(), qc.to_matrix())
    assert "cswap" not in dec.count_ops() and "cu" not in dec.count_ops()
    twice = dec.decompose()
    assert "ccx" not in twice.count_ops()
    assert_equiv_up_to_phase(twice.to_matrix(), qc.to_matrix())


def test_depth_size_and_counts():
    qc = QCircuit(3)
    qc.h(0).h(1).cx(0, 1).x(2).cx(1, 2).measure_all()
    assert qc.size() == 5 + 3
    assert qc.depth() == 4
    assert qc.count_ops()["cx"] == 2
    assert qc.num_clbits == 3


def test_mid_circuit_measurement_and_feed_forward():
    qc = QCircuit(2, 2)
    qc.h(0).measure(0, 0)
    with qc.if_test((0, 1)):
        qc.x(1)
    with qc.else_():
        qc.h(1)
    qc.measure(1, 1)
    assert qc.has_mid_circuit_measurement
    assert not qc.is_unitary
    ifelse = [ins for ins in qc.data if isinstance(ins, IfElse)]
    assert len(ifelse) == 1 and ifelse[0].false_body is not None
    assert ifelse[0].condition.evaluate([1, 0]) and not ifelse[0].condition.evaluate([0, 0])
    with pytest.raises(CircuitError):
        qc.inverse()
    with pytest.raises(CircuitError):
        with qc.else_():
            pass


def test_register_conditions():
    qc = QCircuit(2)
    c = qc.add_creg("syn", 2)
    qc.measure(0, c[0]).measure(1, c[1])
    with qc.if_test(("syn", 2)):
        qc.z(0)
    cond = qc.data[-1].condition
    assert cond.register == "syn"
    # value 2 = 0b10: first register bit is the least significant
    assert cond.evaluate({c[0]: 0, c[1]: 1})
    arr = np.array([[0, 1], [1, 0], [1, 1]])
    assert list(cond.evaluate_array(arr)) == [True, False, False]


def test_structural_equality_and_copy():
    a = random_circuit(3, 20, seed=1)
    b = a.copy()
    assert a == b
    b.x(0)
    assert a != b


def test_dict_round_trip():
    t = Param("t")
    qc = QCircuit(2, 1)
    qc.rx(t * 2 + 0.1, 0).unitary(get_gate("iswap").matrix(), [0, 1], label="blk").measure(1, 0)
    with qc.if_test((0, 1)):
        qc.rz(-t, 0)
    qc.delay(40, 0, unit="ns").barrier().reset(1)
    back = QCircuit.from_dict(qc.to_dict())
    assert back == qc


def test_draw_contains_gates():
    txt = bell().draw()
    assert "H" in txt or "h" in txt
    assert "●" in txt


def test_iter_ops_recurses_into_blocks():
    qc = QCircuit(2, 1)
    qc.measure(0, 0)
    with qc.if_test((0, 1)):
        qc.x(1).h(0)
    names = [ins.name for ins in qc.iter_ops()]
    assert "x" in names and "h" in names
    assert any(isinstance(ins, Measurement) for ins in qc.iter_ops())
    assert all(not isinstance(ins, GateOp) or ins.gate.num_qubits <= 2 for ins in qc.iter_ops())
