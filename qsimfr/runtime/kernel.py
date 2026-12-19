"""``@qkernel`` and the hybrid executor.

A kernel is a Python function that receives a :class:`~qsimfr.ir.QCircuit`
builder followed by its arguments, appends gates, and returns one or more
measurement processes::

    @qkernel(device="sim.statevector", num_qubits=2)
    def model(qc, x, w):
        qc.ry(x[0], 0).ry(x[1], 1)
        qc.cx(0, 1)
        qc.rz(w[0] * x[0], 1)
        return expval(Z(0) @ Z(1))

    model(np.array([0.1, 0.2]), np.array([0.3]))

Numeric arguments (floats, float arrays, torch tensors) are traced as
symbolic parameters, so the function runs once per argument *shape* and the
compiled program is reused.  Any classical arithmetic applied to them inside
the kernel becomes part of the slot expressions.  This is how the executor
partitions the work:

* **classical partition**: evaluating slot expressions from the bound inputs,
  in NumPy or in torch (keeping the autograd graph);
* **quantum partition**: running the compiled program on the device for the
  whole batch of slot values at once;
* **gradients**: native autograd through the torch simulator
  (``backprop``), or a quantum gradient engine spliced into autograd with a
  custom function, or symbolic chain rule for NumPy callers
  (:meth:`QKernel.jacobian`).

Arguments listed in ``batch_args`` carry a leading batch axis: the kernel is
traced for one sample and executed for all samples in one device call.
"""

from __future__ import annotations

import functools
import inspect
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .._backend import get_backend, is_torch, to_numpy
from ..autodiff.engines import (
    differentiable,
    select_method,
    slot_jacobian,
    unflatten_outputs,
)
from ..ir.circuit import QCircuit
from ..ir.measurements import MeasurementProcess
from ..ir.params import Param, param_array
from ..simulators.program import Program, compile_circuit
from .devices import Device, get_device

__all__ = ["HybridExecutor", "QKernel", "qkernel", "Pipeline", "ExecutionStats"]


@dataclass
class ExecutionStats:
    executions: int = 0
    circuits: int = 0
    gradient_calls: int = 0
    seconds: float = 0.0
    history: list[dict] = field(default_factory=list, repr=False)


class HybridExecutor:
    """Runs compiled programs on a device and wires up gradients."""

    def __init__(self, device: str | Device = "sim.statevector", *, shots: int | None = None,
                 diff_method: str = "best", seed: int | None = None, gradient_options: dict | None = None,
                 **device_options):
        if isinstance(device, Device):
            self.device = device
            if shots is not None:
                self.device.shots = shots
        else:
            if shots is not None:
                device_options["shots"] = shots
            self.device = get_device(device, seed=seed, **device_options)
        self.diff_method = diff_method
        self.gradient_options = dict(gradient_options or {})
        self.stats = ExecutionStats()

    @property
    def shots(self) -> int | None:
        return self.device.shots

    # ---- classical partition --------------------------------------------------------
    def slot_values(self, program: Program, bindings: Mapping[Any, Any]):
        backend = get_backend(*bindings.values())
        return program.slot_values(bindings, backend)

    # ---- quantum partition ------------------------------------------------------------
    def execute(self, program: Program, bindings: Mapping[Any, Any] | None,
                measurements: Sequence[MeasurementProcess], *, shots: int | None = None,
                diff_method: str | None = None) -> list:
        """Results for every measurement, each with a leading batch axis."""
        t0 = time.perf_counter()
        bindings = dict(bindings or {})
        ms = list(measurements)
        shots = self.device.shots if shots is None else shots
        theta = self.slot_values(program, bindings)
        torch_grad = is_torch(theta) and theta.requires_grad
        method = select_method(diff_method or self.diff_method, self.device, program,
                               [m for m in ms if differentiable(m)], shots, torch_grad)
        if not torch_grad:
            out = self.device.execute(program, to_numpy(theta) if is_torch(theta) else theta, ms, shots=shots,
                                      bindings=bindings)
            if is_torch(theta):
                out = [_to_torch_like(r, theta) for r in out]
        elif method == "backprop":
            if shots:
                raise ValueError("backprop requires exact simulation (shots=None)")
            out = self.device.execute(program, theta, ms, shots=None, bindings=bindings)
        else:
            from ..autodiff.torch_bridge import quantum_apply

            diff_idx = [i for i, m in enumerate(ms) if differentiable(m)]
            other_idx = [i for i, m in enumerate(ms) if not differentiable(m)]
            out = [None] * len(ms)
            if diff_idx:
                dms = [ms[i] for i in diff_idx]
                flat = quantum_apply(theta, self.device, program, dms, method, shots, self.gradient_options)
                for i, piece in zip(diff_idx, unflatten_outputs(flat, dms, program.num_qubits)):
                    out[i] = piece
            if other_idx:
                rest = self.device.execute(program, to_numpy(theta), [ms[i] for i in other_idx], shots=shots,
                                           bindings=bindings)
                for i, r in zip(other_idx, rest):
                    out[i] = _to_torch_like(r, theta)
        self.stats.executions += 1
        self.stats.circuits += int(theta.shape[0])
        self.stats.seconds += time.perf_counter() - t0
        return out

    def jacobian(self, program: Program, bindings: Mapping[Any, Any] | None,
                 measurements: Sequence[MeasurementProcess], *, diff_method: str | None = None,
                 shots: int | None = None) -> np.ndarray:
        """``d outputs / d program.parameters`` as ``(batch, M, P)`` (NumPy, symbolic chain rule)."""
        bindings = {k: to_numpy(v) if is_torch(v) else v for k, v in (bindings or {}).items()}
        ms = [m for m in measurements if differentiable(m)]
        shots = self.device.shots if shots is None else shots
        theta = np.asarray(program.slot_values(bindings), dtype=float)
        method = select_method(diff_method or self.diff_method, self.device, program, ms, shots, False)
        if method == "backprop":
            method = "adjoint" if self.device.supports_adjoint and program.is_unitary else "parameter-shift"
        J = slot_jacobian(method, self.device, program, theta, ms, shots, **self.gradient_options)
        self.stats.gradient_calls += 1
        return np.einsum("bms,bsp->bmp", J, program.slot_jacobian(bindings))

    def run(self, circuit: QCircuit, measurements, bindings=None, *, shots=None):
        """Convenience: compile and execute one circuit (batch axis squeezed for scalar bindings)."""
        program = compile_circuit(circuit)
        single = isinstance(measurements, MeasurementProcess)
        ms = [measurements] if single else list(measurements)
        res = self.execute(program, bindings or {}, ms, shots=shots)
        if program.batch_size(bindings or {}) is None:
            res = [r[0] for r in res]
        return res[0] if single else res


def _to_torch_like(r, ref):
    import torch

    if isinstance(r, list):
        return r
    a = to_numpy(r)
    if np.iscomplexobj(a):
        return torch.as_tensor(a, device=ref.device)
    return torch.as_tensor(a, dtype=ref.dtype if ref.dtype in (torch.float32, torch.float64) else torch.float64,
                           device=ref.device)


# ---------------------------------------------------------------------------
# kernels
# ---------------------------------------------------------------------------
def _is_numeric(v) -> bool:
    if is_torch(v):
        return v.is_floating_point() or v.is_complex()
    if isinstance(v, bool):
        return False
    if isinstance(v, float):
        return True
    if isinstance(v, np.ndarray):
        return v.dtype.kind in "fc"
    if isinstance(v, (list, tuple)) and v and all(isinstance(x, float) for x in np.ravel(np.asarray(v, dtype=object))):
        return True
    return False


@dataclass
class _Trace:
    circuit: QCircuit
    program: Program
    measurements: list[MeasurementProcess]
    single: bool
    symbols: dict[str, Any]  # argument name -> Param or object array of Params


class QKernel:
    def __init__(self, fn: Callable, *, num_qubits: int, num_clbits: int = 0,
                 executor: HybridExecutor | None = None, batch_args: Sequence[str | int] = (), **executor_options):
        self.fn = fn
        self.num_qubits = num_qubits
        self.num_clbits = num_clbits
        self.executor = executor or HybridExecutor(**executor_options)
        sig = inspect.signature(fn)
        self.arg_names = list(sig.parameters)[1:]
        self.batch_args = {self.arg_names[a] if isinstance(a, int) else a for a in batch_args}
        self._cache: dict[tuple, _Trace] = {}
        functools.update_wrapper(self, fn)

    # ---- tracing ---------------------------------------------------------------------
    def _arguments(self, args, kwargs) -> dict[str, Any]:
        bound = inspect.signature(self.fn).bind(None, *args, **kwargs)
        bound.apply_defaults()
        values = dict(bound.arguments)
        values.pop(next(iter(values)))
        return values

    def _signature(self, values: dict[str, Any]) -> tuple:
        key = []
        for name, v in values.items():
            if _is_numeric(v):
                shape = tuple(np.shape(to_numpy(v) if is_torch(v) else np.asarray(v, dtype=float)))
                if name in self.batch_args:
                    shape = shape[1:]
                key.append((name, "sym", shape))
            else:
                key.append((name, "static", repr(v)))
        return tuple(key)

    def trace(self, *args, **kwargs) -> _Trace:
        values = self._arguments(args, kwargs)
        sig = self._signature(values)
        if sig in self._cache:
            return self._cache[sig]
        symbols: dict[str, Any] = {}
        call_args = {}
        for (name, kind, info), v in zip(sig, values.values()):
            if kind == "sym":
                sym = Param(name) if info == () else param_array(name, info)
                symbols[name] = sym
                call_args[name] = sym
            else:
                call_args[name] = v
        qc = QCircuit(self.num_qubits, self.num_clbits, name=getattr(self.fn, "__name__", "kernel"))
        ret = self.fn(qc, **call_args)
        single = isinstance(ret, MeasurementProcess)
        ms = [ret] if single else list(ret)
        if not all(isinstance(m, MeasurementProcess) for m in ms):
            raise TypeError("a kernel must return measurement processes (expval, probs, counts, ...)")
        tr = _Trace(qc, compile_circuit(qc), ms, single, symbols)
        self._cache[sig] = tr
        return tr

    def bindings(self, tr: _Trace, values: dict[str, Any]) -> tuple[dict, bool]:
        out: dict[Any, Any] = {}
        batched = False
        for name, sym in tr.symbols.items():
            v = values[name]
            if not is_torch(v):
                v = np.asarray(v, dtype=float)
            is_b = name in self.batch_args
            batched |= is_b
            if isinstance(sym, Param):
                out[sym] = v
                continue
            for idx in np.ndindex(sym.shape):
                out[sym[idx]] = v[(slice(None),) + idx] if is_b else v[idx]
        used = {p for p in tr.program.parameters}
        return {k: v for k, v in out.items() if k in used}, batched

    # ---- execution ----------------------------------------------------------------------
    def __call__(self, *args, shots: int | None = None, **kwargs):
        values = self._arguments(args, kwargs)
        tr = self.trace(*args, **kwargs)
        binds, batched = self.bindings(tr, values)
        res = self.executor.execute(tr.program, binds, tr.measurements, shots=shots)
        if not batched:
            res = [r[0] for r in res]
        return res[0] if tr.single else tuple(res)

    def jacobian(self, *args, **kwargs) -> dict[str, np.ndarray]:
        """Jacobian of the differentiable outputs w.r.t. each numeric argument (NumPy).

        Returns ``{arg_name: array}`` where the array has shape
        ``(batch?, M) + arg_shape`` (batch only for batched calls).
        """
        values = self._arguments(args, kwargs)
        tr = self.trace(*args, **kwargs)
        binds, batched = self.bindings(tr, values)
        J = self.executor.jacobian(tr.program, binds, tr.measurements)  # (b, M, P)
        pos = {p: i for i, p in enumerate(tr.program.parameters)}
        out = {}
        for name, sym in tr.symbols.items():
            syms = np.atleast_1d(np.asarray(sym, dtype=object))
            shape = np.shape(np.asarray(sym, dtype=object))
            jac = np.zeros(J.shape[:2] + (syms.size,))
            for i, p in enumerate(syms.ravel()):
                if p in pos:
                    jac[:, :, i] = J[:, :, pos[p]]
            jac = jac.reshape(J.shape[:2] + shape)
            out[name] = jac if batched else jac[0]
        return out

    def circuit(self, *args, **kwargs) -> QCircuit:
        """The traced circuit with the given (non-batched) argument values bound."""
        values = self._arguments(args, kwargs)
        tr = self.trace(*args, **kwargs)
        binds, _ = self.bindings(tr, values)
        return tr.circuit.bind({k: float(to_numpy(v)) for k, v in binds.items()})

    def to_openqasm3(self, *args, symbolic: bool = False, **kwargs) -> str:
        if symbolic:
            return self.trace(*args, **kwargs).circuit.to_openqasm3()
        return self.circuit(*args, **kwargs).to_openqasm3()

    def draw(self, *args, **kwargs) -> str:
        return self.trace(*args, **kwargs).circuit.draw()

    @property
    def device(self) -> Device:
        return self.executor.device


def qkernel(fn: Callable | None = None, *, num_qubits: int, num_clbits: int = 0,
            device: str | Device = "sim.statevector", shots: int | None = None, diff_method: str = "best",
            batch_args: Sequence[str | int] = (), seed: int | None = None,
            executor: HybridExecutor | None = None, **device_options):
    """Decorator turning a circuit-building function into a hybrid kernel (see module docs)."""

    def wrap(f):
        ex = executor or HybridExecutor(device, shots=shots, diff_method=diff_method, seed=seed, **device_options)
        return QKernel(f, num_qubits=num_qubits, num_clbits=num_clbits, executor=ex, batch_args=batch_args)

    return wrap(fn) if fn is not None else wrap


# ---------------------------------------------------------------------------
# pipelines
# ---------------------------------------------------------------------------
class Pipeline:
    """A chain of classical callables and quantum kernels: ``Pipeline([f, kernel, g])(x)``.

    Each stage receives the previous stage's output (tuples are splatted).
    Timings per stage are recorded in ``last_timings``.
    """

    def __init__(self, stages: Sequence[Callable], names: Sequence[str] | None = None):
        self.stages = list(stages)
        self.names = list(names) if names is not None else [getattr(s, "__name__", type(s).__name__)
                                                             for s in self.stages]
        self.last_timings: list[tuple[str, str, float]] = []

    def __call__(self, *args):
        self.last_timings = []
        value: Any = args
        for name, st in zip(self.names, self.stages):
            t0 = time.perf_counter()
            value = st(*value) if isinstance(value, tuple) else st(value)
            kind = "quantum" if isinstance(st, QKernel) else "classical"
            self.last_timings.append((name, kind, time.perf_counter() - t0))
        return value

    def describe(self) -> list[dict]:
        return [{"name": n, "kind": "quantum" if isinstance(s, QKernel) else "classical"}
                for n, s in zip(self.names, self.stages)]

