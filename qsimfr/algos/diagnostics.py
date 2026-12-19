"""Trainability and expressivity diagnostics for parameterised circuits.

* :func:`gradient_variance` / :func:`barren_plateau_scan`: variance of a cost
  gradient over random initialisations as the register grows.  An
  exponential decay of that variance with qubit count is the signature of a
  barren plateau; the scan fits ``log Var = a + b n`` and reports the rate.
* :func:`expressibility`: Kullback-Leibler divergence between the
  distribution of state fidelities ``|<psi(a)|psi(b)>|^2`` over random
  parameter pairs and the Haar value ``P(F) = (N - 1)(1 - F)^(N - 2)``.  Lower
  is more expressive.
* :func:`entangling_capability`: mean Meyer-Wallach entanglement
  ``Q = 2 (1 - mean_k Tr rho_k^2)`` over random parameters (0 for product
  states, 1 for GHZ-like states).

A circuit is described by ``circuit_fn(qc, theta)`` and a parameter shape
(either fixed or a function of the qubit count); templates such as
:class:`~qsimfr.nn.HardwareEfficientAnsatz` can be passed directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from ..ir.measurements import expval, state
from ..ir.observables import Observable, PauliString
from ..nn.templates import Template
from ..runtime.kernel import HybridExecutor, QKernel

__all__ = [
    "meyer_wallach",
    "entangling_capability",
    "expressibility",
    "haar_fidelity_distribution",
    "gradient_variance",
    "barren_plateau_scan",
    "BarrenPlateauResult",
    "ExpressibilityResult",
    "global_cost",
    "local_cost",
]


def _shape_for(circuit_fn, param_shape, n) -> tuple[int, ...]:
    if param_shape is None:
        if isinstance(circuit_fn, Template):
            return tuple(circuit_fn.shape(n))
        raise ValueError("param_shape is required for a plain circuit function")
    shp = param_shape(n) if callable(param_shape) else param_shape
    return (shp,) if isinstance(shp, int) else tuple(shp)


def _sample_params(rng, shape, num, low=0.0, high=2 * np.pi):
    return rng.uniform(low, high, size=(num,) + tuple(shape))


def _state_kernel(circuit_fn, n, executor):
    def k(qc, theta):
        circuit_fn(qc, theta)
        return state()

    return QKernel(k, num_qubits=n, executor=executor, batch_args=["theta"])


def global_cost(n: int) -> Observable:
    """``Z_0 Z_1 ... Z_{n-1}`` (a global cost)."""
    return Observable({PauliString.from_dict({q: "Z" for q in range(n)}): 1.0})


def local_cost(n: int) -> Observable:
    """``Z_0 Z_1`` (a local cost; ``Z_0`` for one qubit)."""
    return Observable({PauliString.from_dict({q: "Z" for q in range(min(n, 2))}): 1.0})


# ---------------------------------------------------------------------------
# entanglement
# ---------------------------------------------------------------------------
def meyer_wallach(states: np.ndarray, num_qubits: int | None = None) -> np.ndarray | float:
    """Meyer-Wallach measure of one state ``(2^n,)`` or a batch ``(b, 2^n)``."""
    psi = np.asarray(states, dtype=complex)
    single = psi.ndim == 1
    psi = psi[None] if single else psi
    n = num_qubits or int(round(np.log2(psi.shape[1])))
    t = psi.reshape((psi.shape[0],) + (2,) * n)
    purities = np.zeros(psi.shape[0])
    for k in range(n):
        m = np.moveaxis(t, k + 1, 1).reshape(psi.shape[0], 2, -1)
        rho = m @ m.conj().transpose(0, 2, 1)
        purities += np.real(np.einsum("bij,bji->b", rho, rho))
    q = 2 * (1 - purities / n)
    q = np.clip(q, 0.0, 1.0)
    return float(q[0]) if single else q


def entangling_capability(circuit_fn: Callable | Template, num_qubits: int, *, param_shape: Any = None,
                          num_samples: int = 200, seed: int | None = None,
                          executor: HybridExecutor | None = None) -> float:
    """Average Meyer-Wallach entanglement over uniformly random parameters."""
    rng = np.random.default_rng(seed)
    shape = _shape_for(circuit_fn, param_shape, num_qubits)
    ex = executor or HybridExecutor("sim.statevector")
    S = np.asarray(_state_kernel(circuit_fn, num_qubits, ex)(_sample_params(rng, shape, num_samples)))
    return float(np.mean(meyer_wallach(S, num_qubits)))


# ---------------------------------------------------------------------------
# expressibility
# ---------------------------------------------------------------------------
def haar_fidelity_distribution(num_qubits: int, bins: int = 75) -> tuple[np.ndarray, np.ndarray]:
    """Bin edges and Haar probabilities ``P(F in bin)`` for ``N = 2^n``."""
    N = 2**num_qubits
    edges = np.linspace(0, 1, bins + 1)
    cdf = 1 - (1 - edges) ** (N - 1)
    return edges, np.diff(cdf)


@dataclass
class ExpressibilityResult:
    kl_divergence: float
    fidelities: np.ndarray
    histogram: np.ndarray
    haar: np.ndarray
    bin_edges: np.ndarray

    def __float__(self) -> float:
        return self.kl_divergence


def expressibility(circuit_fn: Callable | Template, num_qubits: int, *, param_shape: Any = None,
                   num_samples: int = 1000, bins: int = 75, seed: int | None = None,
                   executor: HybridExecutor | None = None) -> ExpressibilityResult:
    """KL divergence of the sampled fidelity distribution from the Haar distribution."""
    rng = np.random.default_rng(seed)
    shape = _shape_for(circuit_fn, param_shape, num_qubits)
    ex = executor or HybridExecutor("sim.statevector")
    k = _state_kernel(circuit_fn, num_qubits, ex)
    a = np.asarray(k(_sample_params(rng, shape, num_samples)))
    b = np.asarray(k(_sample_params(rng, shape, num_samples)))
    fid = np.abs(np.einsum("bi,bi->b", a.conj(), b)) ** 2
    edges, haar = haar_fidelity_distribution(num_qubits, bins)
    hist, _ = np.histogram(np.clip(fid, 0, 1), bins=edges)
    p = hist / hist.sum()
    mask = p > 0
    kl = float(np.sum(p[mask] * np.log(p[mask] / np.maximum(haar[mask], 1e-300))))
    return ExpressibilityResult(kl, fid, p, haar, edges)


# ---------------------------------------------------------------------------
# barren plateaus
# ---------------------------------------------------------------------------
def gradient_variance(circuit_fn: Callable | Template, num_qubits: int, *, param_shape: Any = None,
                      observable: Observable | Callable[[int], Observable] | str = "global",
                      num_samples: int = 200, param_index: int | Sequence[int] | None = 0,
                      seed: int | None = None, diff_method: str = "adjoint",
                      executor: HybridExecutor | None = None) -> dict:
    """Mean and variance of ``d<O>/d theta_k`` over uniformly random parameters.

    ``param_index`` selects the flat index of the differentiated parameter
    (``None`` averages the variance over all parameters).
    """
    rng = np.random.default_rng(seed)
    shape = _shape_for(circuit_fn, param_shape, num_qubits)
    if isinstance(observable, str):
        obs = {"global": global_cost, "local": local_cost}[observable](num_qubits)
    elif callable(observable):
        obs = observable(num_qubits)
    else:
        obs = observable
    ex = executor or HybridExecutor("sim.statevector", diff_method=diff_method)

    def k(qc, theta):
        circuit_fn(qc, np.reshape(theta, shape))
        return expval(obs)

    kern = QKernel(k, num_qubits=num_qubits, executor=ex, batch_args=["theta"])
    thetas = _sample_params(rng, shape, num_samples).reshape(num_samples, -1)
    J = kern.jacobian(thetas)["theta"][:, 0, :]  # (samples, P)
    if param_index is None:
        grads = J
        var = float(np.mean(np.var(J, axis=0)))
        mean = float(np.mean(J))
    else:
        idx = [param_index] if isinstance(param_index, int) else list(param_index)
        grads = J[:, idx]
        var = float(np.mean(np.var(grads, axis=0)))
        mean = float(np.mean(grads))
    return {"num_qubits": num_qubits, "variance": var, "mean": mean, "num_parameters": int(np.prod(shape)),
            "gradients": grads}


@dataclass
class BarrenPlateauResult:
    qubits: list[int]
    variances: list[float]
    means: list[float]
    decay_rate: float  # b in log Var = a + b n (negative for a plateau)
    intercept: float

    def to_dict(self) -> dict:
        return {"qubits": self.qubits, "variances": self.variances, "means": self.means,
                "decay_rate": self.decay_rate, "intercept": self.intercept}


def barren_plateau_scan(circuit_fn: Callable | Template, qubit_range: Sequence[int], *, param_shape: Any = None,
                        observable: Any = "global", num_samples: int = 200, param_index: int | None = 0,
                        seed: int | None = None, diff_method: str = "adjoint") -> BarrenPlateauResult:
    """Gradient variance for each qubit count and an exponential fit of its decay."""
    qs, vs, ms = [], [], []
    for i, n in enumerate(qubit_range):
        r = gradient_variance(circuit_fn, n, param_shape=param_shape, observable=observable,
                              num_samples=num_samples, param_index=param_index,
                              seed=None if seed is None else seed + i, diff_method=diff_method)
        qs.append(int(n))
        vs.append(r["variance"])
        ms.append(r["mean"])
    if len(qs) >= 2:
        b, a = np.polyfit(np.asarray(qs, dtype=float), np.log(np.maximum(vs, 1e-300)), 1)
    else:
        b, a = 0.0, float(np.log(max(vs[0], 1e-300))) if vs else 0.0
    return BarrenPlateauResult(qs, vs, ms, float(b), float(a))
