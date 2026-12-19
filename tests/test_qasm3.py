import math

import numpy as np
import pytest

from qsimfr.ir import (
    IfElse,
    Measurement,
    Param,
    QASM3ParseError,
    QCircuit,
    from_openqasm3,
    get_gate,
    param_array,
    to_openqasm3,
)
from qsimfr.ir.pulse import Calibration, default_calibrations

from ._util import assert_equiv_up_to_phase, haar_unitary, random_circuit


def _round_trip(qc):
    text = to_openqasm3(qc)
    back = from_openqasm3(text)
    assert back == qc, text
    # the emitted text is a fixed point
    assert to_openqasm3(back) == text
    return text


@pytest.mark.parametrize("seed", range(8))
def test_random_circuit_round_trip(seed):
    qc = random_circuit(4, 50, seed)
    _round_trip(qc)
    back = from_openqasm3(to_openqasm3(qc))
    assert_equiv_up_to_phase(back.to_matrix(), qc.to_matrix(), tol=1e-12)


def test_hybrid_program_round_trip(rng):
    theta = Param("theta")
    x = param_array("x", 2)
    qc = QCircuit(3, 2)
    qc.rx(2 * theta + 0.5, 0).ry(np.sin(x[0]), 1).rzz(x[1] / 3, 0, 2)
    qc.pauliexp(theta, "XYZ", [0, 1, 2])
    qc.unitary(haar_unitary(4, rng), [1, 2], label="blk")
    qc.controlled("ry", [0, 1], [2], params=[x[0] ** 2], ctrl_state="01")
    qc.append(get_gate("x").power(0.5), [1])
    qc.measure(0, 0)
    with qc.if_test((0, 1)):
        qc.x(1).rz(-theta, 2)
    with qc.else_():
        qc.h(1)
    qc.reset(0).barrier(0, 1).delay(120, 2, unit="ns").measure(1, 1)
    text = _round_trip(qc)
    assert "OPENQASM 3" in text
    assert "input float[64] theta;" in text
    assert "if (" in text and "else" in text
    back = from_openqasm3(text)
    assert [p.name for p in back.parameters] == ["theta", "x[0]", "x[1]"]


def test_named_register_conditions_round_trip():
    qc = QCircuit()
    q = qc.add_qreg("data", 2)
    a = qc.add_qreg("anc", 1)
    c = qc.add_creg("syn", 2)
    qc.cx(q[0], a[0]).cx(q[1], a[0]).measure(a[0], c[0]).reset(a[0])
    with qc.if_test(("syn", 1)):
        qc.x(q[0])
    _round_trip(qc)


def test_parse_external_program():
    src = """
    OPENQASM 3.0;
    include "stdgates.inc";
    const float[64] half = pi / 2;
    input angle[32] gamma;
    gate mix(a) p, r { rx(a) p; cx p, r; rz(-a / 2) r; }
    qubit[3] q;
    bit[3] c;
    h q;
    for int i in [0:1] {
        cx q[i], q[i + 1];
    }
    mix(gamma) q[0], q[2];
    ctrl @ rz(half) q[0], q[1];
    negctrl(2) @ x q[0], q[1], q[2];
    inv @ s q[2];
    pow(2) @ t q[1];
    c[0] = measure q[0];
    measure q[1] -> c[1];
    if (c[0] == 1 && c[1]) { x q[2]; } else { z q[2]; }
    c = measure q;
    """
    qc = from_openqasm3(src)
    assert qc.num_qubits == 3 and qc.num_clbits == 3
    assert [p.name for p in qc.parameters] == ["gamma"]
    ops = qc.count_ops()
    assert ops["h"] == 3 and ops["cx"] == 2 and ops["mix"] == 1
    assert sum(isinstance(i, Measurement) for i in qc.data) == 5
    assert any(isinstance(i, IfElse) for i in qc.data)
    # semantics of the unitary prefix
    pre = QCircuit(3)
    for ins in qc.data:
        if isinstance(ins, Measurement):
            break
        pre.append(ins)
    bound = pre.bind({"gamma": 0.37})
    ref = QCircuit(3)
    ref.h(0).h(1).h(2).cx(0, 1).cx(1, 2)
    ref.rx(0.37, 0).cx(0, 2).rz(-0.37 / 2, 2)
    ref.crz(math.pi / 2, 0, 1)
    ref.x(0).x(1).ccx(0, 1, 2).x(0).x(1)
    ref.sdg(2).s(1)
    assert_equiv_up_to_phase(bound.to_matrix(), ref.to_matrix(), tol=1e-12)


def test_physical_qubits():
    qc = from_openqasm3("OPENQASM 3; cx $0, $3; bit b = measure $3;")
    assert qc.num_qubits == 4 and qc.metadata.get("physical")
    text = to_openqasm3(qc)
    assert "$3" in text


def test_pulse_calibrations_round_trip():
    qc = QCircuit(2, 2)
    qc.sx(0).cx(0, 1).measure_all(add_bits=False)
    preamble, cals = default_calibrations(2, [(0, 1)])
    qc.cal_preamble.append(preamble)
    for cal in cals:
        qc.add_calibration(cal)
    text = to_openqasm3(qc)
    assert 'defcalgrammar "openpulse";' in text
    assert "defcal sx $0" in text
    back = from_openqasm3(text)
    assert len(back.calibrations) == len(qc.calibrations)
    assert all(isinstance(c, Calibration) for c in back.calibrations)
    assert back.calibrations[0] == qc.calibrations[0]
    assert to_openqasm3(back) == text


def test_parse_errors_are_reported_with_location():
    with pytest.raises(QASM3ParseError, match="line 2"):
        from_openqasm3("OPENQASM 3;\nqubit[2] q; cx q[0];\n")
    with pytest.raises(QASM3ParseError, match="unknown gate"):
        from_openqasm3("OPENQASM 3; qubit q; foo q;")
    with pytest.raises(QASM3ParseError, match="line 4: repeated bit"):
        from_openqasm3("OPENQASM 3;\nqubit q;\nbit b;\nif (b == 1 && b) { x q; }")
