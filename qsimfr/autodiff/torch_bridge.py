"""Connect quantum gradient engines to torch autograd.

The classical part of a hybrid model (feature maps, weight transforms, the
expressions that define each slot) is ordinary torch code.  The quantum part
is wrapped in :class:`QuantumFunction`: its forward pass runs the device on
detached slot values; its backward pass asks a gradient engine for the slot
Jacobian and contracts it with the incoming gradient, so autograd carries on
into the classical graph.
"""

from __future__ import annotations

import numpy as np

from .engines import flatten_outputs, slot_jacobian

__all__ = ["quantum_apply"]

_FN = None


def _function_class():
    global _FN
    if _FN is not None:
        return _FN
    import torch

    class QuantumFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, theta, device, program, ms, method, shots, options):
            th = theta.detach().cpu().numpy().astype(float)
            vals = flatten_outputs(device.execute(program, th, list(ms), shots=shots), ms)
            ctx.save_for_backward(theta)
            ctx.cfg = (device, program, ms, method, shots, options)
            out_dtype = theta.dtype if theta.dtype in (torch.float32, torch.float64) else torch.float64
            return torch.as_tensor(vals, dtype=out_dtype, device=theta.device)

        @staticmethod
        def backward(ctx, grad_out):
            (theta,) = ctx.saved_tensors
            device, program, ms, method, shots, options = ctx.cfg
            th = theta.detach().cpu().numpy().astype(float)
            J = slot_jacobian(method, device, program, th, ms, shots, **options)  # (b, M, S)
            g = grad_out.detach().cpu().numpy().astype(float)
            grad = np.einsum("bm,bms->bs", g, J)
            return (torch.as_tensor(grad, dtype=theta.dtype, device=theta.device),
                    None, None, None, None, None, None)

    _FN = QuantumFunction
    return _FN


def quantum_apply(theta, device, program, ms, method: str, shots=None, options: dict | None = None):
    """Differentiable flat outputs ``(b, M)`` of ``ms`` for slot values ``theta`` (a torch tensor)."""
    return _function_class().apply(theta, device, program, tuple(ms), method, shots, dict(options or {}))
