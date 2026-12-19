"""Unified hybrid intermediate representation and compiler."""

from .circuit import (
    Barrier,
    CircuitError,
    ClassicalRegister,
    Condition,
    Delay,
    Duration,
    GateOp,
    IfElse,
    Instruction,
    Layout,
    Measurement,
    QCircuit,
    QuantumRegister,
    Reset,
)
from .fermion import FermionOperator, jordan_wigner, molecular_hamiltonian
from .gates import (
    GATES,
    CompositeGate,
    ControlledGate,
    InverseGate,
    PauliExpGate,
    PowerGate,
    QGate,
    ShiftRule,
    UnitaryGate,
    get_gate,
    register_gate,
)
from .measurements import (
    BitCounts,
    Counts,
    DensityMatrix,
    ExpVal,
    MeasurementProcess,
    Probs,
    Sample,
    State,
    Var,
    counts,
    density_matrix,
    expval,
    probs,
    sample,
    state,
    var,
)
from .observables import Hermitian, I, Observable, PauliString, X, Y, Z, pauli_word, qwc_groups
from .params import (
    Param,
    ParameterVector,
    ParamExpr,
    arccos,
    arcsin,
    arctan,
    arctan2,
    cos,
    exp,
    log,
    param_array,
    sin,
    sqrt,
    tan,
)
from .qasm3 import QASM3ParseError, from_openqasm3, to_openqasm3

__all__ = [
    "QCircuit", "QuantumRegister", "ClassicalRegister", "Condition", "Duration", "Instruction", "GateOp",
    "Measurement", "Reset", "Barrier", "Delay", "IfElse", "Layout", "CircuitError",
    "QGate", "ShiftRule", "ControlledGate", "InverseGate", "PowerGate", "UnitaryGate", "PauliExpGate",
    "CompositeGate", "GATES", "get_gate", "register_gate",
    "Param", "ParamExpr", "ParameterVector", "param_array", "sin", "cos", "tan", "exp", "log", "sqrt",
    "arcsin", "arccos", "arctan", "arctan2",
    "Observable", "PauliString", "Hermitian", "X", "Y", "Z", "I", "pauli_word", "qwc_groups",
    "MeasurementProcess", "ExpVal", "Var", "Probs", "Sample", "Counts", "BitCounts", "State", "DensityMatrix",
    "expval", "var", "probs", "sample", "counts", "state", "density_matrix",
    "to_openqasm3", "from_openqasm3", "QASM3ParseError",
    "FermionOperator", "jordan_wigner", "molecular_hamiltonian",
]
