"""``HybridQNNLayer``: a quantum kernel as a ``torch.nn.Module``."""

from __future__ import annotations

import inspect
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from ..runtime.kernel import HybridExecutor, QKernel

__all__ = ["HybridQNNLayer"]


class HybridQNNLayer(torch.nn.Module):
    """Wrap a circuit function so that it trains like any other PyTorch layer.

    Parameters
    ----------
    circuit:
        A function ``circuit(qc, inputs, **weights)`` that builds the circuit
        and returns measurement processes (as for ``@qkernel``), or an
        existing :class:`~qsimfr.runtime.QKernel`.
    weight_shapes:
        ``{name: shape}`` for every trainable argument of ``circuit``.
    num_qubits:
        Register size (required unless ``circuit`` is already a kernel).
    input_arg:
        Name of the data argument; defaults to the first argument after ``qc``.
    device, shots, diff_method, seed:
        Forwarded to the :class:`~qsimfr.runtime.HybridExecutor`.  With an
        analytic simulator ``diff_method="best"`` differentiates by native
        backprop; ``"adjoint"``, ``"parameter-shift"`` and ``"spsa"`` splice the
        corresponding gradient engine into autograd, which is what a QPU
        target uses.
    init:
        ``"uniform"`` (``U(0, 2 pi)``), ``"normal"`` (``N(0, init_scale)``), a
        callable ``f(shape) -> tensor`` or ``{name: initial_values}``.

    The forward pass accepts ``(batch, features)`` or ``(features,)`` inputs
    and returns ``(batch, outputs)`` (or ``(outputs,)``), where the outputs of
    all returned measurements are concatenated.  Inputs are cast to the
    layer's ``dtype`` (``float64`` by default) and the result is cast back.
    """

    def __init__(self, circuit: Callable | QKernel, weight_shapes: Mapping[str, Sequence[int] | int], *,
                 num_qubits: int | None = None, input_arg: str | None = None,
                 device: Any = "sim.statevector", shots: int | None = None, diff_method: str = "best",
                 seed: int | None = None, init: Any = "uniform", init_scale: float = 0.1,
                 dtype: torch.dtype = torch.float64, **device_options):
        super().__init__()
        fn = circuit.fn if isinstance(circuit, QKernel) else circuit
        names = list(inspect.signature(fn).parameters)[1:]
        self.input_arg = input_arg or names[0]
        if self.input_arg not in names:
            raise ValueError(f"{self.input_arg!r} is not an argument of the circuit function")
        shapes = {k: ((v,) if isinstance(v, int) else tuple(v)) for k, v in weight_shapes.items()}
        missing = set(shapes) - set(names)
        if missing:
            raise ValueError(f"weights {sorted(missing)} are not arguments of the circuit function")
        self.weight_shapes = shapes
        if isinstance(circuit, QKernel):
            self.kernel = QKernel(circuit.fn, num_qubits=circuit.num_qubits, num_clbits=circuit.num_clbits,
                                  executor=circuit.executor, batch_args=[self.input_arg])
        else:
            if num_qubits is None:
                raise ValueError("num_qubits is required when passing a plain function")
            ex = HybridExecutor(device, shots=shots, diff_method=diff_method, seed=seed, **device_options)
            self.kernel = QKernel(fn, num_qubits=num_qubits, executor=ex, batch_args=[self.input_arg])
        self.dtype = dtype
        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        for name, shape in shapes.items():
            self.register_parameter(name, torch.nn.Parameter(self._init(name, shape, init, init_scale, gen)))

    def _init(self, name, shape, init, scale, gen):
        if isinstance(init, Mapping):
            return torch.as_tensor(np.asarray(init[name], dtype=float), dtype=self.dtype).reshape(shape).clone()
        if callable(init):
            return torch.as_tensor(init(shape), dtype=self.dtype).clone()
        if init == "uniform":
            return torch.rand(shape, generator=gen, dtype=self.dtype) * (2 * math.pi)
        if init == "normal":
            return torch.randn(shape, generator=gen, dtype=self.dtype) * scale
        if init == "zeros":
            return torch.zeros(shape, dtype=self.dtype)
        raise ValueError(f"unknown init {init!r}")

    @property
    def executor(self) -> HybridExecutor:
        return self.kernel.executor

    def weights(self) -> dict[str, torch.Tensor]:
        return {k: getattr(self, k) for k in self.weight_shapes}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.as_tensor(x)
        out_dtype = x.dtype if x.is_floating_point() else self.dtype
        single = x.dim() == 1
        xb = x.to(self.dtype)
        if single:
            xb = xb.unsqueeze(0)
        res = self.kernel(xb, **self.weights())
        res = res if isinstance(res, tuple) else (res,)
        cols = [torch.as_tensor(r).reshape(xb.shape[0], -1) for r in res]
        out = torch.cat(cols, dim=1).to(out_dtype)
        return out[0] if single else out

    def circuit(self, x) -> Any:
        """The bound circuit for one input sample (for drawing or export)."""
        w = {k: v.detach().cpu().numpy() for k, v in self.weights().items()}
        xs = np.asarray(torch.as_tensor(x).detach().cpu().numpy(), dtype=float)
        tr_kernel = QKernel(self.kernel.fn, num_qubits=self.kernel.num_qubits, executor=self.kernel.executor)
        return tr_kernel.circuit(xs, **w)

    def extra_repr(self) -> str:
        shapes = ", ".join(f"{k}={tuple(v)}" for k, v in self.weight_shapes.items())
        return f"num_qubits={self.kernel.num_qubits}, {shapes}, device={self.executor.device!r}"
