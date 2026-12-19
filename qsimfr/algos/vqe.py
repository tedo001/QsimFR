"""Variational quantum eigensolvers: fixed-ansatz VQE and ADAPT-style growth."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from ..ir.circuit import QCircuit
from ..ir.fermion import excitation_generator, hartree_fock_bits, uccsd_excitations
from ..ir.measurements import expval
from ..ir.observables import Observable, PauliString
from ..nn.templates import Template, apply_pauli_rotation
from ..runtime.kernel import HybridExecutor, QKernel
from .optimizers import minimize

__all__ = ["VQE", "VQEResult", "AdaptVQE", "AdaptResult", "fermionic_pool", "qubit_pool"]


@dataclass
class VQEResult:
    energy: float
    params: np.ndarray
    history: list[float]
    nfev: int
    njev: int
    success: bool
    circuit: QCircuit
    seconds: float = 0.0

    def __repr__(self) -> str:
        return (f"VQEResult(energy={self.energy:.10f}, params={self.params.size}, nfev={self.nfev}, "
                f"success={self.success})")


def _ansatz_shape(ansatz, num_qubits, num_params):
    if isinstance(ansatz, Template):
        return tuple(ansatz.shape(num_qubits))
    if num_params is None:
        raise ValueError("pass num_params for a plain ansatz function")
    return (int(num_params),)


class VQE:
    """Minimise ``<psi(theta)| H |psi(theta)>`` over a parameterised ansatz.

    ``ansatz`` is a :class:`~qsimfr.nn.Template` or a function
    ``ansatz(qc, theta)`` taking a flat parameter vector (give ``num_params``).
    Gradients come from the executor (adjoint on simulators, parameter-shift
    on shot-based targets); gradient-free SciPy methods are also accepted.
    """

    def __init__(self, hamiltonian: Observable, ansatz: Template | Callable, *, num_qubits: int | None = None,
                 num_params: int | None = None, initial_point: Sequence[float] | None = None,
                 optimizer: str = "L-BFGS-B", maxiter: int = 300, tol: float | None = None,
                 device: Any = "sim.statevector", shots: int | None = None, diff_method: str = "best",
                 seed: int | None = None, executor: HybridExecutor | None = None, optimizer_options: dict | None = None,
                 callback: Callable | None = None, **device_options):
        self.hamiltonian = hamiltonian
        self.num_qubits = num_qubits or hamiltonian.min_qubits()
        self.ansatz = ansatz
        self.shape = _ansatz_shape(ansatz, self.num_qubits, num_params)
        self.initial_point = initial_point
        self.optimizer = optimizer
        self.maxiter = maxiter
        self.tol = tol
        self.seed = seed
        self.optimizer_options = dict(optimizer_options or {})
        self.callback = callback
        self.executor = executor or HybridExecutor(device, shots=shots, diff_method=diff_method, seed=seed,
                                                   **device_options)
        shape = self.shape
        H = hamiltonian
        anz = ansatz

        def energy(qc, theta):
            anz(qc, np.reshape(theta, shape))
            return expval(H)

        self.kernel = QKernel(energy, num_qubits=self.num_qubits, executor=self.executor)

    @property
    def num_parameters(self) -> int:
        return int(np.prod(self.shape))

    def energy(self, theta) -> float:
        return float(self.kernel(np.asarray(theta, dtype=float).ravel()))

    def gradient(self, theta) -> np.ndarray:
        return self.kernel.jacobian(np.asarray(theta, dtype=float).ravel())["theta"][0]

    def circuit(self, theta) -> QCircuit:
        return self.kernel.circuit(np.asarray(theta, dtype=float).ravel())

    def _x0(self):
        if self.initial_point is not None:
            x0 = np.asarray(self.initial_point, dtype=float).ravel()
            if x0.size != self.num_parameters:
                raise ValueError(f"initial_point needs {self.num_parameters} values")
            return x0
        if isinstance(self.ansatz, Template):
            return np.asarray(self.ansatz.init_params(self.num_qubits, seed=self.seed), dtype=float).ravel()
        return np.random.default_rng(self.seed).uniform(-0.1, 0.1, self.num_parameters)

    def run(self) -> VQEResult:
        t0 = time.perf_counter()
        x0 = self._x0()
        res = minimize(self.energy, x0, jac=self.gradient, method=self.optimizer, maxiter=self.maxiter,
                       tol=self.tol, callback=self.callback, seed=self.seed, **self.optimizer_options)
        x = np.asarray(res.x, dtype=float)
        e = self.energy(x)
        return VQEResult(e, x.reshape(self.shape), res.history, res.nfev, res.njev, res.success,
                         self.circuit(x), time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# ADAPT
# ---------------------------------------------------------------------------
def fermionic_pool(num_qubits: int, num_electrons: int, spin_interleaved: bool = True) -> list[Observable]:
    """Hermitian generators of spin-conserving single and double excitations."""
    return [excitation_generator(c, a)
            for c, a in uccsd_excitations(num_qubits, num_electrons, spin_interleaved=spin_interleaved)]


def qubit_pool(num_qubits: int, num_electrons: int, spin_interleaved: bool = True) -> list[Observable]:
    """Individual Pauli strings of the fermionic pool (a "qubit excitation" pool), deduplicated."""
    seen: dict[PauliString, None] = {}
    for g in fermionic_pool(num_qubits, num_electrons, spin_interleaved):
        for ps in g.terms:
            if not ps.is_identity:
                seen.setdefault(ps, None)
    return [Observable({ps: 1.0}) for ps in seen]


@dataclass
class AdaptResult:
    energy: float
    params: np.ndarray
    operators: list[int]
    energies: list[float]
    max_gradients: list[float]
    converged: bool
    circuit: QCircuit
    history: list[dict] = field(default_factory=list)

    def __repr__(self) -> str:
        return (f"AdaptResult(energy={self.energy:.10f}, operators={len(self.operators)}, "
                f"converged={self.converged})")


class AdaptVQE:
    """Grow the ansatz one generator at a time, choosing the largest energy gradient.

    Starting from ``reference`` (Hartree-Fock bits, a circuit, or a function
    ``f(qc)``), each step evaluates ``dE/dtheta = <psi| i[G_k, H] |psi>`` for
    every pool generator ``G_k``, appends ``exp(-i theta G_k)`` for the largest
    one and re-optimises all angles, warm-starting from the previous optimum.
    Growth stops when the largest gradient falls below ``gradient_tol`` or
    the energy improves by less than ``energy_tol``.
    """

    def __init__(self, hamiltonian: Observable, pool: Sequence[Observable], *, reference: Any = None,
                 num_qubits: int | None = None, gradient_tol: float = 1e-3, energy_tol: float = 1e-9,
                 max_steps: int = 20, optimizer: str = "L-BFGS-B", maxiter: int = 300,
                 device: Any = "sim.statevector", shots: int | None = None, diff_method: str = "best",
                 seed: int | None = None, allow_repeats: bool = True, **device_options):
        self.hamiltonian = hamiltonian
        self.pool = list(pool)
        self.num_qubits = num_qubits or max(hamiltonian.min_qubits(), max((g.min_qubits() for g in pool), default=0))
        self.reference = reference
        self.gradient_tol = gradient_tol
        self.energy_tol = energy_tol
        self.max_steps = max_steps
        self.optimizer = optimizer
        self.maxiter = maxiter
        self.allow_repeats = allow_repeats
        self.executor = HybridExecutor(device, shots=shots, diff_method=diff_method, seed=seed, **device_options)
        self.commutators = [(1j * g.commutator(hamiltonian)).simplify(1e-12) for g in self.pool]

    def _prepare(self, qc: QCircuit) -> None:
        ref = self.reference
        if ref is None:
            return
        if isinstance(ref, QCircuit):
            qc.compose(ref, inplace=True)
        elif callable(ref):
            ref(qc)
        else:
            for q, b in enumerate(ref):
                if int(b):
                    qc.x(q)

    def _kernel(self, ops: list[int], measurements: Callable) -> QKernel:
        gens = [self.pool[i] for i in ops]
        prep = self._prepare

        def k(qc, theta):
            prep(qc)
            for j, g in enumerate(gens):
                apply_pauli_rotation(qc, g, theta[j])
            return measurements()

        return QKernel(k, num_qubits=self.num_qubits, executor=self.executor)

    def pool_gradients(self, ops: list[int], theta: np.ndarray) -> np.ndarray:
        """``dE/dtheta`` at zero for appending each pool generator to the current ansatz."""
        comms = self.commutators
        k = self._kernel(ops, lambda: [expval(c) for c in comms])
        out = k(np.asarray(theta, dtype=float))
        return np.array([float(v) for v in out])

    def run(self) -> AdaptResult:
        H = self.hamiltonian
        ops: list[int] = []
        theta = np.zeros(0)
        energies: list[float] = []
        max_grads: list[float] = []
        history = []
        energy = self._reference_energy()
        converged = False
        for step in range(self.max_steps):
            grads = self.pool_gradients(ops, theta)
            order = np.argsort(-np.abs(grads))
            pick = next((int(i) for i in order if self.allow_repeats or int(i) not in ops), None)
            gmax = float(abs(grads[pick])) if pick is not None else 0.0
            max_grads.append(gmax)
            if pick is None or gmax < self.gradient_tol:
                converged = True
                break
            ops.append(pick)
            x0 = np.append(theta, 0.0)
            kern = self._kernel(ops, lambda: expval(H))
            res = minimize(lambda x, k=kern: float(k(x)), x0, jac=lambda x, k=kern: k.jacobian(x)["theta"][0],
                           method=self.optimizer, maxiter=self.maxiter)
            theta = np.asarray(res.x, dtype=float)
            new_energy = float(kern(theta))
            energies.append(new_energy)
            history.append({"step": step, "operator": pick, "gradient": gmax, "energy": new_energy,
                            "nfev": res.nfev})
            improved = energy - new_energy
            energy = new_energy
            if abs(improved) < self.energy_tol:
                converged = True
                break
        circuit = self._kernel(ops, lambda: expval(H)).circuit(theta) if ops else self._reference_circuit()
        return AdaptResult(energy, theta, ops, energies, max_grads, converged, circuit, history)

    def _reference_circuit(self) -> QCircuit:
        qc = QCircuit(self.num_qubits)
        self._prepare(qc)
        return qc

    def _reference_energy(self) -> float:
        return float(self.executor.run(self._reference_circuit(), expval(self.hamiltonian)))

    @staticmethod
    def hartree_fock(num_qubits: int, num_electrons: int) -> list[int]:
        return hartree_fock_bits(num_qubits, num_electrons)
