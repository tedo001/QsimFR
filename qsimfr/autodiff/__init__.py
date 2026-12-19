"""Gradients of quantum programs: adjoint, parameter-shift, SPSA, finite differences, torch bridge."""

from .engines import (
    METHODS,
    GradientError,
    adjoint_jacobian,
    differentiable,
    finite_diff_jacobian,
    flatten_outputs,
    output_sizes,
    param_shift_jacobian,
    select_method,
    slot_jacobian,
    spsa_jacobian,
    unflatten_outputs,
)
from .torch_bridge import quantum_apply

__all__ = [
    "METHODS",
    "GradientError",
    "adjoint_jacobian",
    "param_shift_jacobian",
    "spsa_jacobian",
    "finite_diff_jacobian",
    "slot_jacobian",
    "select_method",
    "differentiable",
    "flatten_outputs",
    "unflatten_outputs",
    "output_sizes",
    "quantum_apply",
]
