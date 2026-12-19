"""Fermionic ladder-operator algebra and the Jordan-Wigner mapping.

A :class:`FermionOperator` is a linear combination of products of creation
(``a†_p``) and annihilation (``a_p``) operators.  A term is a tuple of
``(mode, is_creation)`` pairs read left to right, so ``((2, True), (0, False))``
is ``a†_2 a_0``.

Jordan-Wigner maps mode ``j`` to qubit ``j`` with occupation ``|1>``::

    a†_j = Z_0 ... Z_{j-1} (X_j - i Y_j) / 2
    a_j  = Z_0 ... Z_{j-1} (X_j + i Y_j) / 2
"""

from __future__ import annotations

import itertools
import re
from typing import Iterable, Mapping, Sequence

import numpy as np

from .observables import Observable, PauliString

__all__ = [
    "FermionOperator",
    "jordan_wigner",
    "excitation_generator",
    "molecular_hamiltonian",
    "number_operator",
    "hartree_fock_bits",
    "uccsd_excitations",
]

Term = tuple[tuple[int, bool], ...]


class FermionOperator:
    """Sum of products of ladder operators with complex coefficients."""

    __array_priority__ = 1000

    def __init__(self, terms: Mapping[Term, complex] | None = None):
        self.terms: dict[Term, complex] = {}
        for t, c in (terms or {}).items():
            t = tuple((int(m), bool(d)) for m, d in t)
            if c != 0:
                self.terms[t] = self.terms.get(t, 0) + complex(c)

    # ---- constructors ---------------------------------------------------------
    @classmethod
    def from_string(cls, text: str, coeff: complex = 1.0) -> "FermionOperator":
        """``"3^ 1"`` is ``a†_3 a_1``; an empty string is the identity."""
        ops = []
        for tok in text.split():
            m = re.fullmatch(r"(\d+)(\^?)", tok)
            if not m:
                raise ValueError(f"bad ladder token {tok!r}")
            ops.append((int(m.group(1)), bool(m.group(2))))
        return cls({tuple(ops): coeff})

    @classmethod
    def identity(cls, coeff: complex = 1.0) -> "FermionOperator":
        return cls({(): coeff})

    # ---- algebra ----------------------------------------------------------------
    def __add__(self, other):
        if isinstance(other, (int, float, complex)):
            other = FermionOperator.identity(other)
        if not isinstance(other, FermionOperator):
            return NotImplemented
        out = dict(self.terms)
        for t, c in other.terms.items():
            out[t] = out.get(t, 0) + c
        return FermionOperator(out)

    __radd__ = __add__

    def __neg__(self):
        return FermionOperator({t: -c for t, c in self.terms.items()})

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if isinstance(other, (int, float, complex, np.number)):
            return FermionOperator({t: c * other for t, c in self.terms.items()})
        if not isinstance(other, FermionOperator):
            return NotImplemented
        out: dict[Term, complex] = {}
        for (ta, ca), (tb, cb) in itertools.product(self.terms.items(), other.terms.items()):
            t = ta + tb
            out[t] = out.get(t, 0) + ca * cb
        return FermionOperator(out)

    def __rmul__(self, other):
        if isinstance(other, (int, float, complex, np.number)):
            return self * other
        return NotImplemented

    def adjoint(self) -> "FermionOperator":
        return FermionOperator({tuple((m, not d) for m, d in reversed(t)): np.conj(c)
                                for t, c in self.terms.items()})

    def simplify(self, tol: float = 1e-12) -> "FermionOperator":
        return FermionOperator({t: c for t, c in self.terms.items() if abs(c) > tol})

    @property
    def num_modes(self) -> int:
        modes = [m for t in self.terms for m, _ in t]
        return max(modes) + 1 if modes else 0

    def __iter__(self):
        return iter(self.terms.items())

    def __len__(self):
        return len(self.terms)

    def __str__(self) -> str:
        if not self.terms:
            return "0"
        parts = []
        for t, c in self.terms.items():
            word = " ".join(f"{m}{'^' if d else ''}" for m, d in t) or "I"
            parts.append(f"({c:.6g}) [{word}]")
        return " + ".join(parts)

    __repr__ = __str__


# ---------------------------------------------------------------------------
# Jordan-Wigner
# ---------------------------------------------------------------------------
def _ladder_jw(mode: int, creation: bool) -> Observable:
    z = {k: "Z" for k in range(mode)}
    x = dict(z)
    x[mode] = "X"
    y = dict(z)
    y[mode] = "Y"
    return Observable({PauliString.from_dict(x): 0.5,
                       PauliString.from_dict(y): -0.5j if creation else 0.5j})


def jordan_wigner(op: FermionOperator, tol: float = 1e-12) -> Observable:
    """Qubit operator for ``op`` under the Jordan-Wigner encoding."""
    cache: dict[tuple[int, bool], Observable] = {}
    total = Observable()
    for term, coeff in op.terms.items():
        acc = Observable.identity(coeff)
        for m, d in term:
            if (m, d) not in cache:
                cache[(m, d)] = _ladder_jw(m, d)
            acc = acc @ cache[(m, d)]
        total = total + acc
    return total.simplify(tol)


def number_operator(num_modes: int, modes: Iterable[int] | None = None) -> FermionOperator:
    modes = range(num_modes) if modes is None else modes
    out = FermionOperator()
    for p in modes:
        out = out + FermionOperator({((p, True), (p, False)): 1.0})
    return out


def excitation_generator(create: Sequence[int], annihilate: Sequence[int]) -> Observable:
    """Hermitian ``K`` with ``exp(theta (T - T†)) = exp(-i theta K)`` for ``T = a†.. a..``.

    ``K = i (T - T†)`` is mapped with Jordan-Wigner; its Pauli terms mutually
    commute for single and double excitations, so ``exp(-i theta K)`` is an
    exact product of Pauli exponentials.
    """
    ops = tuple((p, True) for p in create) + tuple((q, False) for q in reversed(annihilate))
    T = FermionOperator({ops: 1.0})
    return jordan_wigner((T - T.adjoint()) * 1j)


def hartree_fock_bits(num_modes: int, num_electrons: int) -> list[int]:
    """Occupation bits of the lowest ``num_electrons`` modes (mode ``j`` -> qubit ``j``)."""
    if not 0 <= num_electrons <= num_modes:
        raise ValueError("num_electrons must lie between 0 and num_modes")
    return [1] * num_electrons + [0] * (num_modes - num_electrons)


def uccsd_excitations(num_modes: int, num_electrons: int, *, spin_interleaved: bool = True,
                      singles: bool = True, doubles: bool = True) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Spin-conserving single and double excitations ``(create, annihilate)`` from the HF reference.

    With ``spin_interleaved`` the spin of mode ``p`` is ``p % 2`` (alpha, beta, alpha, ...);
    otherwise the first half of the modes is alpha and the second half beta.
    """
    def spin(p):
        return p % 2 if spin_interleaved else int(p >= num_modes // 2)

    occ = list(range(num_electrons))
    vir = list(range(num_electrons, num_modes))
    out: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    if singles:
        for i in occ:
            for a in vir:
                if spin(i) == spin(a):
                    out.append(((a,), (i,)))
    if doubles:
        for i, j in itertools.combinations(occ, 2):
            for a, b in itertools.combinations(vir, 2):
                if sorted((spin(i), spin(j))) == sorted((spin(a), spin(b))):
                    out.append(((a, b), (i, j)))
    return out


# ---------------------------------------------------------------------------
# electronic structure
# ---------------------------------------------------------------------------
def molecular_hamiltonian(h1: np.ndarray, eri: np.ndarray, nuclear_repulsion: float = 0.0, *,
                          spin_interleaved: bool = True, tol: float = 1e-12) -> FermionOperator:
    """Second-quantised electronic Hamiltonian from spatial-orbital integrals.

    ``h1[i, j]`` are one-electron integrals and ``eri[i, j, k, l] = (ij|kl)`` are
    two-electron integrals in chemists' notation.  Spin orbitals are built
    with the ordering chosen by ``spin_interleaved``.  The result is::

        H = E_nuc + sum h_pq a†_p a_q + 1/2 sum (pr|qs) a†_p a†_q a_s a_r
    """
    h1 = np.asarray(h1, dtype=float)
    eri = np.asarray(eri, dtype=float)
    n = h1.shape[0]

    def so(i, s):
        return 2 * i + s if spin_interleaved else i + s * n

    terms: dict[Term, complex] = {}
    if nuclear_repulsion:
        terms[()] = nuclear_repulsion
    for i, j in itertools.product(range(n), repeat=2):
        if abs(h1[i, j]) > tol:
            for s in (0, 1):
                t = ((so(i, s), True), (so(j, s), False))
                terms[t] = terms.get(t, 0) + h1[i, j]
    for i, k, j, m in itertools.product(range(n), repeat=4):
        v = eri[i, k, j, m]  # (ik|jm): electron 1 i->k, electron 2 j->m
        if abs(v) <= tol:
            continue
        for s1, s2 in itertools.product((0, 1), repeat=2):
            p, r, q, s_ = so(i, s1), so(k, s1), so(j, s2), so(m, s2)
            if p == q or r == s_:
                continue
            t = ((p, True), (q, True), (s_, False), (r, False))
            terms[t] = terms.get(t, 0) + 0.5 * v
    return FermionOperator(terms)
