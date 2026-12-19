"""Array-backend shim.

Every numerical kernel in the package is written against the small interface
defined here, so the same code path runs on NumPy arrays or PyTorch tensors
(on any device PyTorch supports).  PyTorch is imported lazily: the package is
fully functional with NumPy alone.
"""

from __future__ import annotations

import functools
from typing import Any, Iterable, Sequence

import numpy as np

__all__ = [
    "Backend",
    "NumpyBackend",
    "TorchBackend",
    "get_backend",
    "is_torch",
    "torch_available",
    "to_numpy",
    "resolve_torch_device",
]


def is_torch(x: Any) -> bool:
    """Return True if ``x`` is a PyTorch tensor (without importing torch)."""
    return type(x).__module__.split(".", 1)[0] == "torch" and hasattr(x, "requires_grad")


@functools.lru_cache(maxsize=1)
def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except Exception:  # pragma: no cover - environment dependent
        return False
    return True


def to_numpy(x: Any) -> np.ndarray:
    """Convert a tensor/array/scalar to a NumPy array (detaching torch tensors)."""
    if is_torch(x):
        return x.detach().cpu().resolve_conj().numpy()
    return np.asarray(x)


def resolve_torch_device(spec: Any = None):
    """Translate a device spec into a ``torch.device``.

    ``None``/``"cpu"`` gives the CPU; ``"gpu"``/``"accelerator"``/``"auto"`` selects
    whichever accelerator PyTorch reports as available (falling back to CPU);
    anything else is passed straight to ``torch.device``.
    """
    import torch

    if spec is None:
        return torch.device("cpu")
    if isinstance(spec, torch.device):
        return spec
    key = str(spec).lower()
    if key == "cpu":
        return torch.device("cpu")
    if key in {"gpu", "accelerator", "auto"}:
        acc = getattr(torch, "accelerator", None)
        if acc is not None and acc.is_available():
            return acc.current_accelerator()
        return torch.device("cpu")
    return torch.device(spec)


class Backend:
    """Abstract array namespace used by the simulators."""

    name = "abstract"

    # -- construction ---------------------------------------------------
    def asarray(self, x, *, complex_: bool = False, real: bool = False): ...

    def zeros(self, shape, *, complex_: bool = True): ...

    # -- dtype helpers ---------------------------------------------------
    def is_complex(self, x) -> bool: ...

    def matrix(self, rows: Sequence[Sequence[Any]]):
        """Build a (..., n, n) complex matrix from nested entries.

        Entries may be python scalars or arrays sharing a broadcastable batch
        shape; the result is complex with the common batch shape prepended.
        """
        n = len(rows)
        flat = [e for row in rows for e in row]
        return self._stack_entries(flat).reshape(self._batch_shape_of(flat) + (n, n))

    def diag(self, entries: Sequence[Any]):
        """Build a (..., n) complex diagonal from entries."""
        return self._stack_entries(list(entries)).reshape(
            self._batch_shape_of(list(entries)) + (len(entries),)
        )

    def _batch_shape_of(self, entries) -> tuple:
        shapes = [tuple(getattr(e, "shape", ())) for e in entries]
        return tuple(np.broadcast_shapes(*shapes)) if shapes else ()

    def _stack_entries(self, entries): ...


class NumpyBackend(Backend):
    name = "numpy"

    def __init__(self, dtype=np.complex128):
        self.cdtype = np.dtype(dtype)
        self.rdtype = np.float32 if self.cdtype == np.complex64 else np.float64

    def __repr__(self) -> str:
        return f"NumpyBackend({self.cdtype})"

    def __getattr__(self, item):
        # fall back to numpy functions (cos, sin, exp, einsum, ...)
        return getattr(np, item)

    def asarray(self, x, *, complex_: bool = False, real: bool = False):
        if complex_:
            return np.asarray(x, dtype=self.cdtype)
        if real:
            return np.asarray(x, dtype=self.rdtype)
        return np.asarray(x)

    def zeros(self, shape, *, complex_: bool = True):
        return np.zeros(shape, dtype=self.cdtype if complex_ else self.rdtype)

    def ones(self, shape, *, complex_: bool = False):
        return np.ones(shape, dtype=self.cdtype if complex_ else self.rdtype)

    def is_complex(self, x) -> bool:
        return np.iscomplexobj(x)

    def _stack_entries(self, entries):
        arrs = [np.asarray(e, dtype=self.cdtype) for e in entries]
        shape = np.broadcast_shapes(*[a.shape for a in arrs])
        return np.stack([np.broadcast_to(a, shape) for a in arrs], axis=-1)

    def moveaxis(self, x, src, dst):
        return np.moveaxis(x, src, dst)

    def flip(self, x, axis):
        return np.flip(x, axis=axis)

    def cat(self, xs, axis=0):
        return np.concatenate(xs, axis=axis)

    def copy(self, x):
        return np.array(x, copy=True)

    def real(self, x):
        return np.real(x)

    def abs2(self, x):
        return np.real(x) ** 2 + np.imag(x) ** 2

    def to_numpy(self, x):
        return np.asarray(x)

    def expand_batch(self, x, batch: int):
        return np.broadcast_to(x, (batch,) + x.shape[1:]).copy()

    def index_select(self, x, idx, axis=0):
        return np.take(x, idx, axis=axis)

    def randn_like_real(self, shape, rng):
        return rng.standard_normal(shape)


class TorchBackend(Backend):
    name = "torch"

    def __init__(self, dtype=None, device=None):
        import torch

        self.torch = torch
        self.cdtype = dtype if dtype is not None else torch.complex128
        self.rdtype = torch.float32 if self.cdtype == torch.complex64 else torch.float64
        self.device = resolve_torch_device(device)

    def __repr__(self) -> str:
        return f"TorchBackend({self.cdtype}, {self.device})"

    def __getattr__(self, item):
        return getattr(self.torch, item)

    def asarray(self, x, *, complex_: bool = False, real: bool = False):
        t = self.torch
        if is_torch(x):
            if complex_:
                return x.to(dtype=self.cdtype, device=self.device)
            if real:
                return x.to(dtype=self.rdtype, device=self.device)
            return x.to(device=self.device)
        x = np.asarray(x)
        if complex_:
            return t.as_tensor(x, dtype=self.cdtype, device=self.device)
        if real or x.dtype.kind in "fiub":
            return t.as_tensor(x, dtype=self.rdtype, device=self.device)
        return t.as_tensor(x, device=self.device)

    def zeros(self, shape, *, complex_: bool = True):
        return self.torch.zeros(
            shape, dtype=self.cdtype if complex_ else self.rdtype, device=self.device
        )

    def ones(self, shape, *, complex_: bool = False):
        return self.torch.ones(
            shape, dtype=self.cdtype if complex_ else self.rdtype, device=self.device
        )

    def is_complex(self, x) -> bool:
        return bool(self.torch.is_complex(x)) if is_torch(x) else np.iscomplexobj(x)

    def _stack_entries(self, entries):
        t = self.torch
        tens = [self.asarray(e, complex_=True) for e in entries]
        tens = t.broadcast_tensors(*tens)
        return t.stack(tens, dim=-1)

    def moveaxis(self, x, src, dst):
        return self.torch.movedim(x, src, dst)

    def flip(self, x, axis):
        if isinstance(axis, int):
            axis = (axis,)
        return self.torch.flip(x, dims=tuple(axis))

    def cat(self, xs, axis=0):
        return self.torch.cat(list(xs), dim=axis)

    def copy(self, x):
        return x.clone()

    def real(self, x):
        return self.torch.real(x) if self.torch.is_complex(x) else x

    def abs2(self, x):
        if self.torch.is_complex(x):
            return x.real**2 + x.imag**2
        return x**2

    def conj(self, x):
        return self.torch.conj(x).resolve_conj() if self.torch.is_complex(x) else x

    def to_numpy(self, x):
        return to_numpy(x)

    def expand_batch(self, x, batch: int):
        return x.expand((batch,) + tuple(x.shape[1:])).clone()

    def index_select(self, x, idx, axis=0):
        idx_t = self.torch.as_tensor(np.asarray(idx), device=x.device, dtype=self.torch.long)
        return self.torch.index_select(x, axis, idx_t)

    def sum(self, x, axis=None, keepdims=False):
        if axis is None:
            return self.torch.sum(x)
        return self.torch.sum(x, dim=axis, keepdim=keepdims)

    def tensordot(self, a, b, axes):
        return self.torch.tensordot(a, b, dims=axes)


_NUMPY = NumpyBackend()


def get_backend(*values: Any, prefer: str | None = None, dtype=None, device=None) -> Backend:
    """Choose a backend for the given values.

    A torch backend is returned if any value is a torch tensor or if
    ``prefer == "torch"``; the dtype/device are inherited from the first tensor.
    """
    tensors = [v for v in _iter_leaves(values) if is_torch(v)]
    if tensors or prefer == "torch":
        if device is None and tensors:
            device = tensors[0].device
        if dtype is None and tensors:
            import torch

            for tns in tensors:
                if tns.dtype in (torch.complex64, torch.float32):
                    dtype = torch.complex64
                    break
        return TorchBackend(dtype=dtype, device=device)
    if dtype is not None:
        return NumpyBackend(dtype)
    return _NUMPY


def _iter_leaves(values: Iterable[Any]):
    for v in values:
        if isinstance(v, (list, tuple)):
            yield from _iter_leaves(v)
        elif isinstance(v, dict):
            yield from _iter_leaves(v.values())
        else:
            yield v
