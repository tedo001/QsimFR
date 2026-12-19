"""Low-level tensor kernels shared by the IR utilities and the simulators.

State layout convention: a batch of ``n``-qubit states is stored as a tensor of
shape ``(batch, 2, 2, ..., 2)``; axis ``q + 1`` is qubit ``q``.  Qubit 0 is the
most significant bit of the flattened basis index (``|q0 q1 ... q_{n-1}>``).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ._backend import Backend

__all__ = ["apply_matrix", "apply_diagonal", "permute"]


def permute(B: Backend, x, perm: Sequence[int]):
    perm = list(perm)
    if B.name == "torch":
        return x.permute(*perm)
    return np.transpose(x, perm)


def _swap_last(mat):
    return mat.swapaxes(-1, -2)


def apply_matrix(B: Backend, state, mat, wires: Sequence[int], n_qubits: int):
    """Apply a ``2^k x 2^k`` matrix (optionally batched) to ``wires`` of ``state``.

    ``state`` has shape ``(batch,) + (2,) * n_qubits``; ``mat`` has shape
    ``(d, d)`` or ``(b, d, d)`` with ``b`` broadcast-compatible with ``batch``.
    """
    k = len(wires)
    if k == 0:  # global phase
        scal = mat[..., 0, 0]
        scal = scal.reshape(tuple(scal.shape) + (1,) * n_qubits) if scal.ndim else scal
        return state * scal
    axes = [w + 1 for w in wires]
    tail = list(range(n_qubits + 1 - k, n_qubits + 1))
    st = B.moveaxis(state, axes, tail)
    moved_shape = tuple(st.shape)
    st = st.reshape(moved_shape[0], -1, 2**k)
    out = st @ _swap_last(mat)
    out = out.reshape((out.shape[0],) + moved_shape[1:])
    return B.moveaxis(out, tail, axes)


def apply_diagonal(B: Backend, state, diag, wires: Sequence[int], n_qubits: int):
    """Multiply ``state`` by a diagonal operator acting on ``wires``.

    ``diag`` has shape ``(d,)`` or ``(b, d)``.
    """
    k = len(wires)
    batch = tuple(diag.shape[:-1])
    if len(batch) > 1:
        raise ValueError("diagonal batch must be one-dimensional")
    t = diag.reshape(batch + (2,) * k)
    order = sorted(range(k), key=lambda i: wires[i])
    if order != list(range(k)):
        off = len(batch)
        t = permute(B, t, list(range(off)) + [off + i for i in order])
    wset = set(wires)
    shape = [batch[0] if batch else 1] + [2 if q in wset else 1 for q in range(n_qubits)]
    return state * t.reshape(shape)
