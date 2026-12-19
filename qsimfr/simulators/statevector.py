"""Batched state-vector simulator on NumPy or PyTorch (CPU or accelerator).

The state of ``n`` qubits for a batch of ``b`` parameter sets is a tensor of
shape ``(b, 2, ..., 2)``.  A gate on ``k`` wires moves those axes last,
reshapes to ``(b, rest, 2^k)`` and multiplies by the (batched) gate matrix;
diagonal gates are a broadcast multiply.  On the torch backend every step is
differentiable, which gives the ``backprop`` gradient method for free.

Noise is supported through trajectory sampling (each batch element is
replicated and samples Kraus operators independently).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .._backend import Backend, NumpyBackend, get_backend, is_torch
from ..ir.circuit import QCircuit
from ..ir.measurements import BitCounts, MeasurementProcess, State, expval, probs
from ._engine import BranchLimitError, SVRep, compute_results, run_program
from .noise import NoiseModel
from .program import Program, compile_circuit

__all__ = ["StatevectorSimulator", "BaseSimulator"]


class BaseSimulator:
    """Common driver: backend selection, compilation, batching and squeezing."""

    representation = SVRep
    supports_noise_exactly = False

    def __init__(self, backend: str = "numpy", *, device: Any = None, dtype: Any = None, seed: int | None = None,
                 noise_model: NoiseModel | None = None, max_branches: int = 4096, trajectories: int | None = None):
        if backend not in ("numpy", "torch"):
            raise ValueError("backend must be 'numpy' or 'torch'")
        self.backend_name = backend
        self.device = device
        self.dtype = dtype
        self.noise_model = noise_model
        self.max_branches = max_branches
        self.trajectories = trajectories
        self.rng = np.random.default_rng(seed)

    # ---- helpers ----------------------------------------------------------------
    def backend(self, *values) -> Backend:
        if any(is_torch(v) for v in values) or self.backend_name == "torch":
            return get_backend(*values, prefer="torch", dtype=self.dtype, device=self.device)
        return NumpyBackend(self.dtype) if self.dtype is not None else NumpyBackend()

    def _trajectories(self, noise, shots):
        return None

    # ---- core entry point ---------------------------------------------------------
    def execute(self, program: Program, theta, measurements: Sequence[MeasurementProcess], *,
                shots: int | None = None, bindings: Mapping[Any, Any] | None = None,
                noise_model: NoiseModel | None = None, rng: np.random.Generator | None = None,
                initial_state=None) -> list:
        """Run a compiled program for slot values ``theta`` of shape ``(b, S)``.

        Every result has a leading batch axis of size ``b``.
        """
        B = self.backend(theta)
        theta = B.asarray(theta, real=True)
        if theta.ndim == 1:
            theta = theta.reshape(1, -1)
        rng = rng or self.rng
        noise = noise_model if noise_model is not None else self.noise_model
        if noise is not None and noise.is_trivial:
            noise = None
        rep = self.representation(B, program.num_qubits)
        if initial_state is not None:
            initial_state = self._prepare_initial(B, initial_state, program.num_qubits, int(theta.shape[0]))
        traj = self._trajectories(noise, shots)
        try:
            ens = run_program(rep, program, theta, noise=noise, trajectories=traj, rng=rng,
                              max_branches=self.max_branches, initial_state=initial_state)
        except BranchLimitError:
            if not shots or rep.kind != "statevector":
                raise
            ens = run_program(rep, program, theta, noise=noise, trajectories=shots, rng=rng,
                              initial_state=initial_state)
        gp = None
        if any(isinstance(m, State) for m in measurements):
            gp = program.global_phase_value(bindings)
        return compute_results(ens, measurements, shots=shots, rng=rng, num_clbits=program.num_clbits,
                               global_phase=gp)

    def _prepare_initial(self, B, state, n, b):
        raise NotImplementedError

    # ---- convenience API ------------------------------------------------------------
    def run(self, circuit: QCircuit | Program, measurements: Sequence[MeasurementProcess] | MeasurementProcess,
            bindings: Mapping[Any, Any] | None = None, *, shots: int | None = None, initial_state=None):
        """Compile (if needed), bind and run; squeezes the batch axis for scalar bindings."""
        program = circuit if isinstance(circuit, Program) else compile_circuit(circuit)
        single = isinstance(measurements, MeasurementProcess)
        ms = [measurements] if single else list(measurements)
        B = self.backend(*(bindings or {}).values())
        theta = program.slot_values(bindings, B)
        batched = program.batch_size(bindings) is not None
        res = self.execute(program, theta, ms, shots=shots, bindings=bindings, initial_state=initial_state)
        if not batched:
            res = [r[0] for r in res]
        return res[0] if single else res

    def expval(self, circuit, observable, bindings=None, *, shots=None):
        return self.run(circuit, expval(observable), bindings, shots=shots)

    def probabilities(self, circuit, wires=None, bindings=None, *, shots=None):
        return self.run(circuit, probs(wires), bindings, shots=shots)

    def bit_counts(self, circuit, shots: int | None = None, bindings=None):
        """Histogram of the circuit's classical bits (exact probabilities if ``shots`` is None)."""
        return self.run(circuit, BitCounts(), bindings, shots=shots)


class StatevectorSimulator(BaseSimulator):
    representation = SVRep

    def _trajectories(self, noise, shots):
        if noise is None:
            return self.trajectories
        return self.trajectories or shots or 1000

    def _prepare_initial(self, B, state, n, b):
        s = B.asarray(state, complex_=True)
        if s.ndim == 1:
            s = s.reshape((1,) + (2,) * n)
            s = B.expand_batch(s, b) if b > 1 else s
        else:
            s = s.reshape((s.shape[0],) + (2,) * n)
        return s

    def statevector(self, circuit, bindings=None):
        """Final state ``(2^n,)`` (or ``(b, 2^n)`` for batched bindings), global phase included."""
        return self.run(circuit, State(), bindings)

