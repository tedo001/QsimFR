"""Quantum kernels, kernel-target alignment and a kernel SVM.

* :class:`FidelityQuantumKernel` ``k(x, y) = |<phi(y)|phi(x)>|^2``.  On exact
  simulators the feature states are computed once per sample (``O(N)``
  circuits); on shot-based targets each entry runs the compute-uncompute
  circuit ``U(y)† U(x)`` and reads the all-zeros probability.
* :class:`ProjectedQuantumKernel` compares single-qubit reduced states:
  ``k(x, y) = exp(-gamma sum_q ||rho_q(x) - rho_q(y)||_F^2)``.
* :class:`TrainableQuantumKernel` adds trainable feature-map weights and
  maximises kernel-target alignment.
* :class:`QSVM` is a C-SVM trained by sequential minimal optimisation on
  any of these kernels (or a precomputed Gram matrix).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from ..ir.circuit import QCircuit
from ..ir.measurements import expval, probs, state
from ..ir.observables import X, Y, Z
from ..nn.templates import Template
from ..runtime.kernel import HybridExecutor, QKernel

__all__ = [
    "FidelityQuantumKernel",
    "ProjectedQuantumKernel",
    "TrainableQuantumKernel",
    "kernel_target_alignment",
    "QSVM",
]


def _as_2d(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    return X[None, :] if X.ndim == 1 else X


def _call_feature_map(feature_map, qc, x, *weights):
    if isinstance(feature_map, Template):
        return feature_map(qc, x)
    return feature_map(qc, x, *weights)


def kernel_target_alignment(K, y, *, centered: bool = False):
    """``<K, y y^T>_F / (||K||_F ||y y^T||_F)`` for labels mapped to ``+-1``.

    Works with NumPy arrays and torch tensors (differentiable).
    """
    is_t = hasattr(K, "detach")
    if is_t:
        import torch

        yv = torch.as_tensor(y, dtype=K.dtype, device=K.device)
        T = torch.outer(yv, yv)
        if centered:
            n = K.shape[0]
            Hc = torch.eye(n, dtype=K.dtype, device=K.device) - 1.0 / n
            K = Hc @ K @ Hc
            T = Hc @ T @ Hc
        return (K * T).sum() / (torch.linalg.norm(K) * torch.linalg.norm(T))
    K = np.asarray(K, dtype=float)
    yv = np.asarray(y, dtype=float)
    T = np.outer(yv, yv)
    if centered:
        n = K.shape[0]
        Hc = np.eye(n) - 1.0 / n
        K = Hc @ K @ Hc
        T = Hc @ T @ Hc
    return float((K * T).sum() / (np.linalg.norm(K) * np.linalg.norm(T)))


class _KernelBase:
    def evaluate(self, X, Y=None) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def __call__(self, X, Y=None) -> np.ndarray:
        return self.evaluate(X, Y)


class FidelityQuantumKernel(_KernelBase):
    """State-overlap kernel of a feature map ``feature_map(qc, x)`` (or a template).

    ``method`` is ``"auto"`` (statevector on exact simulators, otherwise
    compute-uncompute), ``"statevector"`` or ``"overlap"``.
    """

    def __init__(self, feature_map: Callable | Template, num_qubits: int, *, device: Any = "sim.statevector",
                 shots: int | None = None, seed: int | None = None, method: str = "auto",
                 executor: HybridExecutor | None = None, **device_options):
        self.feature_map = feature_map
        self.num_qubits = num_qubits
        self.executor = executor or HybridExecutor(device, shots=shots, seed=seed, **device_options)
        if method == "auto":
            method = "statevector" if (self.executor.device.analytic and not self.executor.shots
                                       and getattr(self.executor.device, "kind", "") == "statevector") else "overlap"
        if method not in ("statevector", "overlap"):
            raise ValueError("method must be 'auto', 'statevector' or 'overlap'")
        self.method = method
        fm = feature_map
        n = num_qubits

        def states(qc, x):
            _call_feature_map(fm, qc, x)
            return state()

        def overlap(qc, x, y):
            _call_feature_map(fm, qc, x)
            sub = QCircuit(n)
            _call_feature_map(fm, sub, y)
            qc.compose(sub.inverse(), inplace=True)
            return probs()

        self._states = QKernel(states, num_qubits=n, executor=self.executor, batch_args=["x"])
        self._overlap = QKernel(overlap, num_qubits=n, executor=self.executor, batch_args=["x", "y"])

    def feature_states(self, X) -> np.ndarray:
        return np.asarray(self._states(_as_2d(X)))

    def evaluate(self, X, Y=None) -> np.ndarray:
        X = _as_2d(X)
        sym = Y is None
        Y = X if sym else _as_2d(Y)
        if self.method == "statevector":
            sx = self.feature_states(X)
            sy = sx if sym else self.feature_states(Y)
            return np.abs(sx.conj() @ sy.T) ** 2
        if sym:
            iu = np.triu_indices(len(X), k=1)
            K = np.eye(len(X))
            if len(iu[0]):
                p = np.asarray(self._overlap(X[iu[0]], X[iu[1]]))[:, 0]
                K[iu] = p
                K[(iu[1], iu[0])] = p
            return K
        ii, jj = np.meshgrid(np.arange(len(X)), np.arange(len(Y)), indexing="ij")
        p = np.asarray(self._overlap(X[ii.ravel()], Y[jj.ravel()]))[:, 0]
        return p.reshape(len(X), len(Y))


class ProjectedQuantumKernel(_KernelBase):
    """Gaussian kernel on single-qubit Bloch vectors of the feature states."""

    def __init__(self, feature_map: Callable | Template, num_qubits: int, *, gamma: float = 1.0,
                 device: Any = "sim.statevector", shots: int | None = None, seed: int | None = None,
                 **device_options):
        self.feature_map = feature_map
        self.num_qubits = num_qubits
        self.gamma = gamma
        self.executor = HybridExecutor(device, shots=shots, seed=seed, **device_options)
        fm = feature_map

        def bloch(qc, x):
            _call_feature_map(fm, qc, x)
            return [expval(P(q)) for q in range(num_qubits) for P in (X, Y, Z)]

        self._bloch = QKernel(bloch, num_qubits=num_qubits, executor=self.executor, batch_args=["x"])

    def bloch_vectors(self, X) -> np.ndarray:
        """``(N, num_qubits, 3)`` reduced Bloch vectors."""
        out = self._bloch(_as_2d(X))
        return np.stack([np.asarray(o, dtype=float) for o in out], axis=1).reshape(-1, self.num_qubits, 3)

    def evaluate(self, X, Y=None) -> np.ndarray:
        bx = self.bloch_vectors(X).reshape(len(_as_2d(X)), -1)
        by = bx if Y is None else self.bloch_vectors(Y).reshape(len(_as_2d(Y)), -1)
        d2 = ((bx[:, None, :] - by[None, :, :]) ** 2).sum(-1) / 2  # ||rho - sigma||_F^2 per qubit, summed
        return np.exp(-self.gamma * d2)


class TrainableQuantumKernel(_KernelBase):
    """Fidelity kernel of ``feature_map(qc, x, w)`` with trainable weights ``w``.

    :meth:`fit` maximises kernel-target alignment by gradient ascent through
    the torch state-vector simulator (exact backprop).
    """

    def __init__(self, feature_map: Callable, num_qubits: int, weight_shape: Sequence[int] | int, *,
                 init: np.ndarray | None = None, seed: int | None = None):
        self.feature_map = feature_map
        self.num_qubits = num_qubits
        self.weight_shape = (weight_shape,) if isinstance(weight_shape, int) else tuple(weight_shape)
        rng = np.random.default_rng(seed)
        self.weights = (np.asarray(init, dtype=float).reshape(self.weight_shape) if init is not None
                        else rng.uniform(-np.pi, np.pi, self.weight_shape))
        self.seed = seed
        self.history: list[float] = []
        fm = feature_map

        def states(qc, x, w):
            fm(qc, x, w)
            return state()

        self.executor = HybridExecutor("sim.statevector", diff_method="backprop")
        self._states = QKernel(states, num_qubits=num_qubits, executor=self.executor, batch_args=["x"])

    def feature_states(self, X, weights=None):
        w = self.weights if weights is None else weights
        return self._states(_as_2d(X) if not hasattr(X, "detach") else X, w)

    def evaluate(self, X, Y=None) -> np.ndarray:
        sx = np.asarray(self.feature_states(X))
        sy = sx if Y is None else np.asarray(self.feature_states(Y))
        return np.abs(sx.conj() @ sy.T) ** 2

    def alignment(self, X, y, centered: bool = False) -> float:
        return kernel_target_alignment(self.evaluate(X), _pm1(y), centered=centered)

    def fit(self, X, y, *, steps: int = 50, lr: float = 0.05, centered: bool = False,
            batch_size: int | None = None) -> "TrainableQuantumKernel":
        import torch

        X = _as_2d(X)
        ypm = _pm1(y)
        w = torch.tensor(self.weights, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([w], lr=lr)
        rng = np.random.default_rng(self.seed)
        Xt = torch.as_tensor(X, dtype=torch.float64)
        for _ in range(steps):
            idx = np.arange(len(X)) if not batch_size or batch_size >= len(X) else \
                rng.choice(len(X), batch_size, replace=False)
            S = self._states(Xt[idx], w)
            K = (S.conj() @ S.T).abs() ** 2
            loss = -kernel_target_alignment(K, ypm[idx], centered=centered)
            opt.zero_grad()
            loss.backward()
            opt.step()
            self.history.append(-float(loss.detach()))
        self.weights = w.detach().numpy().copy()
        return self


def _pm1(y) -> np.ndarray:
    y = np.asarray(y).ravel()
    classes = np.unique(y)
    if len(classes) > 2:
        raise ValueError("binary labels expected")
    if len(classes) == 1:
        return np.ones(len(y))
    return np.where(y == classes[1], 1.0, -1.0)


# ---------------------------------------------------------------------------
# kernel SVM
# ---------------------------------------------------------------------------
@dataclass
class _SMOState:
    alpha: np.ndarray
    b: float
    iterations: int
    converged: bool


def _smo(K: np.ndarray, y: np.ndarray, C: float, tol: float, max_iter: int) -> _SMOState:
    """Dual C-SVM by SMO with maximal-violating-pair selection.

    Minimises ``1/2 a^T Q a - sum a`` with ``Q_ij = y_i y_j K_ij``,
    ``0 <= a <= C`` and ``y^T a = 0``.
    """
    n = len(y)
    alpha = np.zeros(n)
    E = -y.copy()  # f_without_bias(x_t) - y_t, f starts at 0
    tau = 1e-12
    it = 0
    converged = False
    for it in range(1, max_iter + 1):
        up = ((y > 0) & (alpha < C - 1e-12)) | ((y < 0) & (alpha > 1e-12))
        low = ((y < 0) & (alpha < C - 1e-12)) | ((y > 0) & (alpha > 1e-12))
        if not up.any() or not low.any():
            converged = True
            break
        score = -E  # = -y_t * grad_t
        i = int(np.flatnonzero(up)[np.argmax(score[up])])
        j = int(np.flatnonzero(low)[np.argmin(score[low])])
        if score[i] - score[j] < tol:
            converged = True
            break
        eta = max(K[i, i] + K[j, j] - 2 * K[i, j], tau)
        ai, aj = alpha[i], alpha[j]
        if y[i] != y[j]:
            L, H = max(0.0, aj - ai), min(C, C + aj - ai)
        else:
            L, H = max(0.0, ai + aj - C), min(C, ai + aj)
        aj_new = float(np.clip(aj + y[j] * (E[i] - E[j]) / eta, L, H))
        ai_new = ai + y[i] * y[j] * (aj - aj_new)
        di, dj = ai_new - ai, aj_new - aj
        if abs(di) < 1e-15 and abs(dj) < 1e-15:
            converged = True
            break
        alpha[i], alpha[j] = ai_new, aj_new
        E += y[i] * di * K[i] + y[j] * dj * K[j]
    score = -E
    free = (alpha > 1e-8) & (alpha < C - 1e-8)
    if free.any():
        b = float(score[free].mean())
    else:
        up = ((y > 0) & (alpha < C)) | ((y < 0) & (alpha > 0))
        low = ((y < 0) & (alpha < C)) | ((y > 0) & (alpha > 0))
        hi = score[up].max() if up.any() else 0.0
        lo = score[low].min() if low.any() else 0.0
        b = float((hi + lo) / 2)
    return _SMOState(alpha, b, it, converged)


class QSVM:
    """Binary support-vector classifier on a quantum (or any) kernel.

    ``kernel`` is a kernel object with ``evaluate(X, Y)``, a callable
    ``k(X, Y) -> Gram`` or ``"precomputed"`` (then ``fit``/``predict`` take Gram
    matrices: ``(n_train, n_train)`` and ``(n_test, n_train)``).
    """

    def __init__(self, kernel: Any, C: float = 1.0, *, tol: float = 1e-4, max_iter: int = 100_000):
        self.kernel = kernel
        self.C = C
        self.tol = tol
        self.max_iter = max_iter

    def _gram(self, A, B=None):
        if isinstance(self.kernel, str) and self.kernel == "precomputed":
            raise RuntimeError("precomputed kernels take Gram matrices directly")
        if hasattr(self.kernel, "evaluate"):
            return self.kernel.evaluate(A, B)
        return np.asarray(self.kernel(A, A if B is None else B))

    def fit(self, X, y) -> "QSVM":
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("QSVM is a binary classifier")
        ypm = np.where(y == self.classes_[1], 1.0, -1.0)
        if isinstance(self.kernel, str):
            K = np.asarray(X, dtype=float)
            self._X = None
        else:
            self._X = _as_2d(X)
            K = self._gram(self._X)
        st = _smo(K, ypm, self.C, self.tol, self.max_iter)
        self.alpha_ = st.alpha
        self.intercept_ = st.b
        self.converged_ = st.converged
        self.n_iter_ = st.iterations
        self.support_ = np.flatnonzero(st.alpha > 1e-8)
        self._coef = (st.alpha * ypm)[self.support_]
        self.train_gram_ = K
        return self

    def decision_function(self, X) -> np.ndarray:
        if isinstance(self.kernel, str):
            Kt = np.asarray(X, dtype=float)[:, self.support_]
        else:
            Kt = self._gram(_as_2d(X), self._X[self.support_])
        return Kt @ self._coef + self.intercept_

    def predict(self, X) -> np.ndarray:
        return np.where(self.decision_function(X) >= 0, self.classes_[1], self.classes_[0])

    def score(self, X, y) -> float:
        return float(np.mean(self.predict(X) == np.asarray(y).ravel()))
