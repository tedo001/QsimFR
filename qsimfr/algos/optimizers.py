"""Optimisers for variational algorithms.

``minimize(fun, x0, jac=..., method=...)`` accepts SciPy method names
(``"L-BFGS-B"``, ``"BFGS"``, ``"COBYLA"``, ``"Nelder-Mead"``, ...) and the
built-in stochastic methods ``"adam"``, ``"gd"`` and ``"spsa"``, which cope
with shot noise better than quasi-Newton methods.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

__all__ = ["OptimizeResult", "minimize", "adam", "gradient_descent", "spsa_minimize"]


@dataclass
class OptimizeResult:
    x: np.ndarray
    fun: float
    nfev: int = 0
    njev: int = 0
    nit: int = 0
    success: bool = True
    message: str = ""
    history: list[float] = field(default_factory=list)


def adam(fun: Callable, x0, jac: Callable, *, lr: float = 0.05, maxiter: int = 200, beta1: float = 0.9,
         beta2: float = 0.999, eps: float = 1e-8, tol: float = 0.0, callback: Callable | None = None) -> OptimizeResult:
    x = np.array(x0, dtype=float)
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    hist = []
    nfev = njev = 0
    best_x, best_f = x.copy(), np.inf
    for k in range(1, maxiter + 1):
        g = np.asarray(jac(x), dtype=float)
        njev += 1
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        x = x - lr * (m / (1 - beta1**k)) / (np.sqrt(v / (1 - beta2**k)) + eps)
        f = float(fun(x))
        nfev += 1
        hist.append(f)
        if f < best_f:
            best_x, best_f = x.copy(), f
        if callback is not None:
            callback(x, f)
        if tol and np.linalg.norm(g) < tol:
            break
    return OptimizeResult(best_x, best_f, nfev, njev, k, True, "adam finished", hist)


def gradient_descent(fun, x0, jac, *, lr: float = 0.1, maxiter: int = 200, momentum: float = 0.0,
                     tol: float = 0.0, callback=None) -> OptimizeResult:
    x = np.array(x0, dtype=float)
    vel = np.zeros_like(x)
    hist = []
    best_x, best_f = x.copy(), np.inf
    k = 0
    for k in range(1, maxiter + 1):
        g = np.asarray(jac(x), dtype=float)
        vel = momentum * vel - lr * g
        x = x + vel
        f = float(fun(x))
        hist.append(f)
        if f < best_f:
            best_x, best_f = x.copy(), f
        if callback is not None:
            callback(x, f)
        if tol and np.linalg.norm(g) < tol:
            break
    return OptimizeResult(best_x, best_f, k, k, k, True, "gradient descent finished", hist)


def spsa_minimize(fun, x0, *, maxiter: int = 200, a: float = 0.2, c: float = 0.1, alpha: float = 0.602,
                  gamma: float = 0.101, A: float | None = None, seed: int | None = None,
                  callback=None) -> OptimizeResult:
    """Simultaneous-perturbation stochastic approximation (two evaluations per step)."""
    rng = np.random.default_rng(seed)
    x = np.array(x0, dtype=float)
    A = 0.1 * maxiter if A is None else A
    hist = []
    nfev = 0
    best_x, best_f = x.copy(), np.inf
    for k in range(maxiter):
        ak = a / (k + 1 + A) ** alpha
        ck = c / (k + 1) ** gamma
        delta = rng.choice([-1.0, 1.0], size=x.shape)
        fp, fm = float(fun(x + ck * delta)), float(fun(x - ck * delta))
        nfev += 2
        x = x - ak * (fp - fm) / (2 * ck) * delta
        f = 0.5 * (fp + fm)
        hist.append(f)
        if f < best_f:
            best_x, best_f = x.copy(), f
        if callback is not None:
            callback(x, f)
    f_final = float(fun(x))
    nfev += 1
    if f_final <= best_f:
        best_x, best_f = x, f_final
    return OptimizeResult(best_x, best_f, nfev, 0, maxiter, True, "spsa finished", hist)


def minimize(fun: Callable, x0, *, jac: Callable | None = None, method: str = "L-BFGS-B",
             maxiter: int = 200, tol: float | None = None, callback: Callable | None = None, seed: int | None = None,
             **options) -> OptimizeResult:
    """Minimise ``fun`` from ``x0`` (records every evaluated objective value in ``history``)."""
    name = method.lower()
    if name == "adam":
        if jac is None:
            raise ValueError("adam needs a gradient")
        return adam(fun, x0, jac, maxiter=maxiter, tol=tol or 0.0, callback=callback, **options)
    if name in ("gd", "sgd", "gradient-descent"):
        if jac is None:
            raise ValueError("gradient descent needs a gradient")
        return gradient_descent(fun, x0, jac, maxiter=maxiter, tol=tol or 0.0, callback=callback, **options)
    if name == "spsa":
        return spsa_minimize(fun, x0, maxiter=maxiter, seed=seed, callback=callback, **options)

    from scipy import optimize

    hist: list[float] = []

    def f(x):
        v = float(fun(x))
        hist.append(v)
        return v

    gradient_free = name in ("cobyla", "nelder-mead", "powell", "cobyqa")
    res = optimize.minimize(f, np.asarray(x0, dtype=float), jac=None if gradient_free else jac, method=method,
                            tol=tol, callback=(lambda xk, *a: callback(xk, hist[-1] if hist else None))
                            if callback else None, options={"maxiter": maxiter, **options})
    return OptimizeResult(np.asarray(res.x, dtype=float), float(res.fun), int(getattr(res, "nfev", len(hist))),
                          int(getattr(res, "njev", 0) or 0), int(getattr(res, "nit", 0) or 0), bool(res.success),
                          str(res.message), hist)
