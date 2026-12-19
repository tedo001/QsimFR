"""Hybrid algorithms built on kernels, templates and gradient engines.

Torch-based algorithms (``HybridQGAN``, ``QuantumTransferLearning``,
``QuantumPolicy``/``REINFORCE``) are imported lazily so that the NumPy-only
algorithms work without torch installed.
"""

from .chemistry import ElectronicProblem, h2_minimal_basis
from .diagnostics import (
    BarrenPlateauResult,
    ExpressibilityResult,
    barren_plateau_scan,
    entangling_capability,
    expressibility,
    gradient_variance,
    meyer_wallach,
)
from .kernels import (
    QSVM,
    FidelityQuantumKernel,
    ProjectedQuantumKernel,
    TrainableQuantumKernel,
    kernel_target_alignment,
)
from .optimizers import OptimizeResult, minimize
from .qaoa import QAOA, QAOAResult, brute_force_minimum, cut_value, maxcut_hamiltonian
from .vqe import VQE, AdaptResult, AdaptVQE, VQEResult, fermionic_pool, qubit_pool

_LAZY = {
    "BornMachine": "qgan",
    "HybridQGAN": "qgan",
    "relative_entropy": "qgan",
    "QuantumTransferLearning": "transfer",
    "DressedQuantumCircuit": "transfer",
    "QuantumPolicy": "qrl",
    "REINFORCE": "qrl",
    "ChainWalk": "qrl",
    "GridWorld": "qrl",
}

__all__ = [
    "minimize", "OptimizeResult",
    "ElectronicProblem", "h2_minimal_basis",
    "VQE", "VQEResult", "AdaptVQE", "AdaptResult", "fermionic_pool", "qubit_pool",
    "QAOA", "QAOAResult", "maxcut_hamiltonian", "cut_value", "brute_force_minimum",
    "FidelityQuantumKernel", "ProjectedQuantumKernel", "TrainableQuantumKernel", "kernel_target_alignment",
    "QSVM",
    "meyer_wallach", "entangling_capability", "expressibility", "gradient_variance", "barren_plateau_scan",
    "BarrenPlateauResult", "ExpressibilityResult",
] + list(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(f"qsimfr.algos.{_LAZY[name]}"), name)
    raise AttributeError(f"module 'qsimfr.algos' has no attribute {name!r}")
