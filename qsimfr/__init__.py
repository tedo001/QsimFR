"""qsimfr: hybrid classical-quantum machine learning SDK.

Sub-packages
------------
``qsimfr.ir``          circuit IR, observables, OpenQASM 3, pulse annotations, transpiler
``qsimfr.simulators``  batched state-vector, density-matrix/Lindblad, error mitigation
``qsimfr.runtime``     ``@qkernel``, hybrid executor, job queue, QPU backends and emulator
``qsimfr.autodiff``    adjoint, parameter-shift, SPSA and finite-difference gradients
``qsimfr.nn``          encodings, ansatze, PyTorch hybrid layers
``qsimfr.algos``       VQE/ADAPT, QAOA, kernels/QSVM, QGAN, transfer learning, QRL, diagnostics
``qsimfr.studio``      local researcher workbench (web UI)
"""

from ._version import __version__
from .ir import (
    Hermitian,
    I,
    Observable,
    Param,
    ParameterVector,
    QCircuit,
    X,
    Y,
    Z,
    counts,
    density_matrix,
    expval,
    from_openqasm3,
    param_array,
    probs,
    sample,
    state,
    to_openqasm3,
    var,
)

__all__ = [
    "__version__",
    "QCircuit",
    "Param",
    "ParameterVector",
    "param_array",
    "Observable",
    "Hermitian",
    "X",
    "Y",
    "Z",
    "I",
    "expval",
    "var",
    "probs",
    "sample",
    "counts",
    "state",
    "density_matrix",
    "to_openqasm3",
    "from_openqasm3",
]


def __getattr__(name):  # lazy access to heavier sub-packages
    import importlib

    lazy = {
        "qkernel": ("qsimfr.runtime", "qkernel"),
        "HybridExecutor": ("qsimfr.runtime", "HybridExecutor"),
        "get_device": ("qsimfr.runtime", "get_device"),
        "transpile": ("qsimfr.ir.transpiler", "transpile"),
        "CouplingMap": ("qsimfr.ir.transpiler", "CouplingMap"),
        "Target": ("qsimfr.ir.transpiler", "Target"),
    }
    if name in lazy:
        mod, attr = lazy[name]
        return getattr(importlib.import_module(mod), attr)
    if name in {"ir", "simulators", "runtime", "autodiff", "nn", "algos", "studio"}:
        return importlib.import_module(f"qsimfr.{name}")
    raise AttributeError(f"module 'qsimfr' has no attribute {name!r}")
