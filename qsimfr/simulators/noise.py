"""Noise models: which channels follow which gates, idle relaxation, readout.

A :class:`NoiseModel` is consulted by the density-matrix simulator (exact
mixture) and by the state-vector simulator in trajectory mode (Kraus operators
sampled per trajectory).

Timing: when thermal relaxation is configured, qubits keep an ASAP clock.  A
gate starts when all its qubits are free; a qubit that waits accumulates idle
relaxation for the waiting time, and every gate adds relaxation for its own
duration.  Before terminal measurements every qubit idles until the last one
finishes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .channels import KrausChannel, ReadoutError, depolarizing, thermal_relaxation

__all__ = ["NoiseModel", "QubitRelaxation"]

_DEFAULT_DURATIONS = {1: 35e-9, 2: 300e-9, 3: 600e-9}


@dataclass
class QubitRelaxation:
    t1: float
    t2: float
    excited_population: float = 0.0


@dataclass
class _GateRule:
    channel: KrausChannel
    gates: frozenset[str] | None
    qubits: tuple[int, ...] | None


@dataclass
class NoiseModel:
    rules: list[_GateRule] = field(default_factory=list)
    readout: dict[int, ReadoutError] = field(default_factory=dict)
    relaxation: dict[int, QubitRelaxation] = field(default_factory=dict)
    gate_durations: dict[str, float] = field(default_factory=dict)
    measure_duration: float = 1e-6
    reset_duration: float = 1e-6

    # ---- builders --------------------------------------------------------------
    def add_gate_error(self, channel: KrausChannel, gates: Iterable[str] | str | None = None,
                       qubits: Sequence[int] | None = None) -> "NoiseModel":
        """Apply ``channel`` after matching gates.

        A one-qubit channel on a multi-qubit gate is applied to each of its
        qubits; otherwise the channel size must equal the gate size.  ``qubits``
        restricts the rule to an exact (ordered set of) wires.
        """
        if isinstance(gates, str):
            gates = [gates]
        self.rules.append(_GateRule(channel, None if gates is None else frozenset(gates),
                                    None if qubits is None else tuple(qubits)))
        return self

    def add_readout_error(self, error: ReadoutError, qubits: Sequence[int]) -> "NoiseModel":
        for q in qubits:
            self.readout[int(q)] = error
        return self

    def add_relaxation(self, t1: float, t2: float, qubits: Sequence[int],
                       excited_population: float = 0.0) -> "NoiseModel":
        for q in qubits:
            self.relaxation[int(q)] = QubitRelaxation(t1, t2, excited_population)
        return self

    @classmethod
    def depolarizing(cls, p1: float, p2: float = 0.0, readout: float = 0.0,
                     num_qubits: int | None = None) -> "NoiseModel":
        """Uniform depolarizing noise after every 1q / 2q gate (plus symmetric readout)."""
        m = cls()
        if p1 > 0:
            m.rules.append(_GateRule(depolarizing(p1, 1), None, None))
        if p2 > 0:
            m.rules.append(_GateRule(depolarizing(p2, 2), None, None))
        if readout > 0:
            if num_qubits is None:
                raise ValueError("num_qubits is required for readout errors")
            m.add_readout_error(ReadoutError(readout, readout), range(num_qubits))
        return m

    # ---- queries ---------------------------------------------------------------
    @property
    def is_trivial(self) -> bool:
        return not (self.rules or self.readout or self.relaxation)

    def duration(self, name: str, num_qubits: int) -> float:
        if name in self.gate_durations:
            return self.gate_durations[name]
        if name in ("rz", "p", "phase", "u1", "gphase", "id", "z", "s", "sdg", "t", "tdg"):
            return 0.0  # virtual frame changes
        return _DEFAULT_DURATIONS.get(num_qubits, 600e-9)

    def gate_channels(self, name: str, wires: tuple[int, ...]) -> list[tuple[KrausChannel, tuple[int, ...]]]:
        out = []
        k = len(wires)
        for r in self.rules:
            if r.gates is not None and name not in r.gates:
                continue
            nq = r.channel.num_qubits
            if nq == 1 and (k == 1 or r.gates is not None):
                # one-qubit error: on the gate's qubit, or on each qubit of a named multi-qubit gate
                out.extend((r.channel, (w,)) for w in wires if r.qubits is None or w in r.qubits)
            elif nq == k and (r.qubits is None or tuple(r.qubits) == tuple(wires)):
                out.append((r.channel, wires))
        return out

    def relaxation_channel(self, qubit: int, seconds: float) -> KrausChannel | None:
        r = self.relaxation.get(qubit)
        if r is None or seconds <= 0:
            return None
        return thermal_relaxation(r.t1, r.t2, seconds, r.excited_population)

    def readout_errors(self, wires: Sequence[int]) -> list[ReadoutError | None]:
        return [self.readout.get(int(w)) for w in wires]


class Timeline:
    """ASAP per-qubit clock used to derive idle and gate relaxation."""

    def __init__(self, model: NoiseModel, num_qubits: int):
        self.model = model
        self.t = [0.0] * num_qubits

    def copy(self) -> "Timeline":
        tl = Timeline(self.model, 0)
        tl.t = list(self.t)
        return tl

    def schedule(self, wires: Sequence[int], duration: float) -> list[tuple[KrausChannel, tuple[int, ...]]]:
        """Advance the clock for an operation; return the relaxation channels it implies."""
        if not self.model.relaxation:
            return []
        start = max(self.t[w] for w in wires) if wires else 0.0
        out = []
        for w in wires:
            ch = self.model.relaxation_channel(w, start - self.t[w] + duration)
            if ch is not None:
                out.append((ch, (w,)))
            self.t[w] = start + duration
        return out

    def align(self, wires: Sequence[int] | None = None) -> list[tuple[KrausChannel, tuple[int, ...]]]:
        """Idle all ``wires`` until the latest of them is free."""
        if not self.model.relaxation:
            return []
        wires = range(len(self.t)) if wires is None else wires
        wires = list(wires)
        if not wires:
            return []
        end = max(self.t[w] for w in wires)
        out = []
        for w in wires:
            ch = self.model.relaxation_channel(w, end - self.t[w])
            if ch is not None:
                out.append((ch, (w,)))
            self.t[w] = end
        return out
