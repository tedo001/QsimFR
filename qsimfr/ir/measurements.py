"""Terminal measurement processes (what a kernel returns).

These are *specifications*: executors turn them into numbers.  Mid-circuit
measurement into classical bits is the :class:`~qsimfr.ir.circuit.Measurement`
instruction instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .observables import Hermitian, Observable

__all__ = [
    "MeasurementProcess",
    "ExpVal",
    "Var",
    "Probs",
    "Sample",
    "Counts",
    "BitCounts",
    "State",
    "DensityMatrix",
    "expval",
    "var",
    "probs",
    "sample",
    "counts",
    "state",
    "density_matrix",
]


class MeasurementProcess:
    kind = "abstract"
    needs_shots = False
    differentiable = False

    @property
    def wires(self) -> tuple[int, ...] | None:
        return None


@dataclass(frozen=True, eq=False)
class ExpVal(MeasurementProcess):
    observable: Observable | Hermitian
    kind = "expval"
    differentiable = True

    @property
    def wires(self):
        return tuple(self.observable.wires)


@dataclass(frozen=True, eq=False)
class Var(MeasurementProcess):
    observable: Observable | Hermitian
    kind = "var"

    @property
    def wires(self):
        return tuple(self.observable.wires)


@dataclass(frozen=True)
class Probs(MeasurementProcess):
    on: tuple[int, ...] | None = None
    kind = "probs"
    differentiable = True

    @property
    def wires(self):
        return self.on


@dataclass(frozen=True)
class Sample(MeasurementProcess):
    on: tuple[int, ...] | None = None
    kind = "sample"
    needs_shots = True

    @property
    def wires(self):
        return self.on


@dataclass(frozen=True)
class Counts(MeasurementProcess):
    on: tuple[int, ...] | None = None
    kind = "counts"
    needs_shots = True

    @property
    def wires(self):
        return self.on


@dataclass(frozen=True)
class BitCounts(MeasurementProcess):
    """Histogram over the circuit's classical bits (as written by ``measure``)."""

    kind = "bitcounts"
    needs_shots = True


@dataclass(frozen=True)
class State(MeasurementProcess):
    kind = "state"


@dataclass(frozen=True)
class DensityMatrix(MeasurementProcess):
    on: tuple[int, ...] | None = None
    kind = "density_matrix"

    @property
    def wires(self):
        return self.on


def _w(wires: Sequence[int] | int | None):
    if wires is None:
        return None
    if isinstance(wires, int):
        return (wires,)
    return tuple(int(w) for w in wires)


def expval(obs) -> ExpVal:
    return ExpVal(obs)


def var(obs) -> Var:
    return Var(obs)


def probs(wires=None) -> Probs:
    return Probs(_w(wires))


def sample(wires=None) -> Sample:
    return Sample(_w(wires))


def counts(wires=None) -> Counts:
    return Counts(_w(wires))


def state() -> State:
    return State()


def density_matrix(wires=None) -> DensityMatrix:
    return DensityMatrix(_w(wires))
