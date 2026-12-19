"""Observables: Pauli-string sums and general Hermitian matrices.

``Observable`` stores a dictionary ``PauliString -> coefficient``.  Products use
exact single-qubit Pauli algebra (``XY = iZ`` ...), so commutators and powers of
Hamiltonians stay in Pauli form.  Helpers ``X(i)``, ``Y(i)``, ``Z(i)`` and
``I()`` build single terms; ``+``, ``-``, ``*`` and ``@`` combine them.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from typing import Iterable, Iterator, Mapping, Sequence

import numpy as np

__all__ = [
    "PauliString",
    "Observable",
    "Hermitian",
    "X",
    "Y",
    "Z",
    "I",
    "pauli_word",
    "qwc_groups",
]

_PROD = {
    ("X", "Y"): (1j, "Z"),
    ("Y", "X"): (-1j, "Z"),
    ("Y", "Z"): (1j, "X"),
    ("Z", "Y"): (-1j, "X"),
    ("Z", "X"): (1j, "Y"),
    ("X", "Z"): (-1j, "Y"),
}

_MATS = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.diag([1.0 + 0j, -1.0]),
}


@dataclass(frozen=True)
class PauliString:
    """A tensor product of single-qubit Paulis, stored as sorted ``(qubit, P)`` pairs."""

    ops: tuple[tuple[int, str], ...] = ()

    @staticmethod
    def from_dict(d: Mapping[int, str]) -> "PauliString":
        items = tuple(sorted((int(q), p.upper()) for q, p in d.items() if p.upper() != "I"))
        for _, p in items:
            if p not in "XYZ":
                raise ValueError(f"invalid Pauli {p}")
        return PauliString(items)

    @property
    def wires(self) -> tuple[int, ...]:
        return tuple(q for q, _ in self.ops)

    @property
    def as_dict(self) -> dict[int, str]:
        return dict(self.ops)

    @property
    def is_identity(self) -> bool:
        return not self.ops

    @property
    def is_diagonal(self) -> bool:
        return all(p == "Z" for _, p in self.ops)

    @property
    def weight(self) -> int:
        return len(self.ops)

    def mul(self, other: "PauliString") -> tuple[complex, "PauliString"]:
        phase: complex = 1.0
        d = dict(self.ops)
        for q, p in other.ops:
            if q not in d:
                d[q] = p
            elif d[q] == p:
                del d[q]
            else:
                ph, r = _PROD[(d[q], p)]
                phase *= ph
                d[q] = r
        return phase, PauliString(tuple(sorted(d.items())))

    def commutes_with(self, other: "PauliString") -> bool:
        a = dict(self.ops)
        anti = sum(1 for q, p in other.ops if q in a and a[q] != p)
        return anti % 2 == 0

    def qubitwise_commutes(self, other: "PauliString") -> bool:
        a = dict(self.ops)
        return all(a.get(q, p) == p for q, p in other.ops)

    def word(self, n: int) -> str:
        d = dict(self.ops)
        return "".join(d.get(i, "I") for i in range(n))

    def to_matrix(self, n: int) -> np.ndarray:
        return _word_matrix(self.word(n))

    def __str__(self) -> str:
        return " ".join(f"{p}{q}" for q, p in self.ops) if self.ops else "I"


@functools.lru_cache(maxsize=256)
def _word_matrix(word: str) -> np.ndarray:
    m = np.array([[1.0 + 0j]])
    for ch in word:
        m = np.kron(m, _MATS[ch])
    return m


class Observable:
    """A linear combination of Pauli strings."""

    __array_priority__ = 1000  # make numpy defer to our __rmul__

    def __init__(self, terms: Mapping[PauliString, complex] | None = None):
        self.terms: dict[PauliString, complex] = {}
        for ps, c in (terms or {}).items():
            if c != 0:
                self.terms[ps] = self.terms.get(ps, 0) + complex(c)

    # ---- constructors ---------------------------------------------------
    @classmethod
    def from_list(cls, items: Iterable[tuple[str, Sequence[int] | None, complex]]) -> "Observable":
        """``[("XZ", [0, 3], 0.5), ...]`` or ``[("XIZ", None, 0.5)]`` (dense word)."""
        terms: dict[PauliString, complex] = {}
        for word, wires, c in items:
            wires = range(len(word)) if wires is None else wires
            ps = PauliString.from_dict(dict(zip(wires, word)))
            terms[ps] = terms.get(ps, 0) + complex(c)
        return cls(terms)

    @classmethod
    def from_string(cls, text: str) -> "Observable":
        """Parse ``"0.5 * Z0 Z1 - 1.2 X2 + Y0 X1"``."""
        text = text.replace("*", " ")
        out = cls()
        for chunk in re.split(r"(?<![eE])(?=[+-])", text):
            chunk = chunk.strip().lstrip("+").strip()
            if chunk.startswith("-") and len(chunk) > 1 and not chunk[1].isdigit() and chunk[1] != ".":
                chunk = "-1 " + chunk[1:]
            if not chunk:
                continue
            coeff = 1.0
            ops: dict[int, str] = {}
            for tok in chunk.split():
                m = re.fullmatch(r"([IXYZ])(\d+)", tok, flags=re.I)
                if m:
                    ops[int(m.group(2))] = m.group(1).upper()
                elif tok == "-":
                    coeff *= -1
                else:
                    coeff *= complex(tok.replace("i", "j")) if "i" in tok or "j" in tok else float(tok)
            out = out + Observable({PauliString.from_dict(ops): coeff})
        return out

    @classmethod
    def identity(cls, coeff: complex = 1.0) -> "Observable":
        return cls({PauliString(): coeff})

    # ---- algebra --------------------------------------------------------
    def copy(self) -> "Observable":
        return Observable(dict(self.terms))

    def __add__(self, other):
        if isinstance(other, (int, float, complex)):
            other = Observable.identity(other)
        if not isinstance(other, Observable):
            return NotImplemented
        out = dict(self.terms)
        for ps, c in other.terms.items():
            out[ps] = out.get(ps, 0) + c
        return Observable({k: v for k, v in out.items() if abs(v) > 0})

    __radd__ = __add__

    def __neg__(self):
        return Observable({k: -v for k, v in self.terms.items()})

    def __sub__(self, other):
        return self + (-other if isinstance(other, Observable) else -other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if isinstance(other, (int, float, complex, np.number)):
            return Observable({k: v * other for k, v in self.terms.items()})
        if isinstance(other, Observable):
            return self @ other
        return NotImplemented

    def __rmul__(self, other):
        if isinstance(other, (int, float, complex, np.number)):
            return Observable({k: v * other for k, v in self.terms.items()})
        return NotImplemented

    def __truediv__(self, other):
        return self * (1.0 / other)

    def __matmul__(self, other):
        if not isinstance(other, Observable):
            return NotImplemented
        out: dict[PauliString, complex] = {}
        for a, ca in self.terms.items():
            for b, cb in other.terms.items():
                ph, r = a.mul(b)
                out[r] = out.get(r, 0) + ca * cb * ph
        return Observable({k: v for k, v in out.items() if abs(v) > 1e-15})

    def __pow__(self, k: int):
        out = Observable.identity()
        for _ in range(int(k)):
            out = out @ self
        return out

    def commutator(self, other: "Observable") -> "Observable":
        return (self @ other) - (other @ self)

    def simplify(self, tol: float = 1e-12) -> "Observable":
        return Observable({k: v for k, v in self.terms.items() if abs(v) > tol})

    def __eq__(self, other):
        if not isinstance(other, Observable):
            return NotImplemented
        diff = (self - other).simplify(1e-10)
        return not diff.terms

    __hash__ = None  # type: ignore[assignment]

    # ---- properties -------------------------------------------------------
    @property
    def wires(self) -> tuple[int, ...]:
        ws: set[int] = set()
        for ps in self.terms:
            ws.update(ps.wires)
        return tuple(sorted(ws))

    @property
    def num_terms(self) -> int:
        return len(self.terms)

    @property
    def is_hermitian(self) -> bool:
        return all(abs(np.imag(c)) < 1e-12 for c in self.terms.values())

    @property
    def is_diagonal(self) -> bool:
        return all(ps.is_diagonal for ps in self.terms)

    def min_qubits(self) -> int:
        return (max(self.wires) + 1) if self.wires else 0

    def real_terms(self) -> list[tuple[PauliString, float]]:
        return [(ps, float(np.real(c))) for ps, c in self.terms.items()]

    def __iter__(self) -> Iterator[tuple[PauliString, complex]]:
        return iter(self.terms.items())

    def remap(self, mapping: Mapping[int, int]) -> "Observable":
        return Observable({PauliString.from_dict({mapping[q]: p for q, p in ps.ops}): c
                           for ps, c in self.terms.items()})

    def to_matrix(self, n: int | None = None) -> np.ndarray:
        n = self.min_qubits() if n is None else n
        m = np.zeros((2**n, 2**n), dtype=complex)
        for ps, c in self.terms.items():
            m += c * ps.to_matrix(n)
        return m

    def ground_energy(self, n: int | None = None) -> float:
        """Smallest eigenvalue by exact diagonalisation (small systems)."""
        m = self.to_matrix(n)
        return float(np.linalg.eigvalsh(m)[0])

    def group_commuting(self) -> list["Observable"]:
        """Split into qubit-wise commuting groups (each measurable in one basis)."""
        return [Observable({ps: self.terms[ps] for ps in g}) for g in qwc_groups(list(self.terms))]

    def __str__(self) -> str:
        if not self.terms:
            return "0"
        parts = []
        for ps, c in self.terms.items():
            cs = f"{c.real:+.6g}" if abs(c.imag) < 1e-15 else f"+({c:.6g})"
            parts.append(f"{cs} {ps}")
        return " ".join(parts).lstrip("+")

    def __repr__(self) -> str:
        return f"Observable({self})"


def _single(p: str, q: int) -> Observable:
    return Observable({PauliString(((int(q), p),)): 1.0})


def X(q: int) -> Observable:
    return _single("X", q)


def Y(q: int) -> Observable:
    return _single("Y", q)


def Z(q: int) -> Observable:
    return _single("Z", q)


def I() -> Observable:  # noqa: E743
    return Observable.identity()


def pauli_word(word: str, wires: Sequence[int] | None = None, coeff: complex = 1.0) -> Observable:
    return Observable.from_list([(word, wires, coeff)])


def qwc_groups(strings: Sequence[PauliString]) -> list[list[PauliString]]:
    """Greedy largest-first colouring into qubit-wise commuting groups."""
    order = sorted(strings, key=lambda s: -s.weight)
    groups: list[tuple[dict[int, str], list[PauliString]]] = []
    for s in order:
        for basis, members in groups:
            if all(basis.get(q, p) == p for q, p in s.ops):
                basis.update(dict(s.ops))
                members.append(s)
                break
        else:
            groups.append((dict(s.ops), [s]))
    return [m for _, m in groups]


class Hermitian:
    """A general Hermitian observable on a subset of wires."""

    def __init__(self, matrix, wires: Sequence[int]):
        m = np.asarray(matrix, dtype=complex)
        if m.shape != (2 ** len(wires),) * 2:
            raise ValueError("matrix dimension does not match wires")
        if not np.allclose(m, m.conj().T, atol=1e-10):
            raise ValueError("matrix is not Hermitian")
        self.matrix = m
        self.wires = tuple(int(w) for w in wires)

    def eigh(self):
        return np.linalg.eigh(self.matrix)

    def to_matrix(self, n: int | None = None) -> np.ndarray:
        n = (max(self.wires) + 1) if n is None else n
        # embed via an axis permutation of kron(M, I)
        k = len(self.wires)
        rest = [q for q in range(n) if q not in self.wires]
        full = np.kron(self.matrix, np.eye(2 ** (n - k)))
        order = list(self.wires) + rest
        t = full.reshape((2,) * (2 * n))
        inv = np.argsort(order)
        t = np.transpose(t, list(inv) + [n + i for i in inv])
        return t.reshape(2**n, 2**n)

    def __repr__(self):
        return f"Hermitian(wires={list(self.wires)})"
