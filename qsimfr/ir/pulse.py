"""Pulse-level schedules and gate calibrations (OpenPulse grammar subset).

A :class:`Calibration` binds a gate name on specific physical qubits to a
:class:`PulseSchedule`.  Calibrations attached to a circuit are emitted as
``defcal`` blocks (with a ``cal { ... }`` preamble declaring ports/frames) and
parsed back by the OpenQASM 3 reader, so pulse annotations round-trip.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Sequence, Union

import numpy as np

__all__ = [
    "Port",
    "Frame",
    "Waveform",
    "Gaussian",
    "Drag",
    "Constant",
    "GaussianSquare",
    "Play",
    "PulseDelay",
    "ShiftPhase",
    "SetFrequency",
    "ShiftFrequency",
    "Capture",
    "PulseSchedule",
    "Calibration",
    "cal_preamble",
    "parse_schedule",
    "default_calibrations",
]


def _num(v: float) -> str:
    v = float(v)
    return repr(v) if not v.is_integer() else f"{int(v)}.0"


def _dur(samples: float) -> str:
    s = float(samples)
    return f"{int(s)}dt" if s.is_integer() else f"{s}dt"


@dataclass(frozen=True)
class Port:
    name: str


@dataclass(frozen=True)
class Frame:
    name: str
    port: str
    frequency: float
    phase: float = 0.0

    def declare(self) -> str:
        return f"frame {self.name} = newframe({self.port}, {_num(self.frequency)}, {_num(self.phase)});"


class Waveform:
    duration: float  # samples (dt)

    def samples(self) -> np.ndarray:
        raise NotImplementedError

    def to_openpulse(self) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class Gaussian(Waveform):
    amp: complex
    duration: float
    sigma: float

    def samples(self) -> np.ndarray:
        t = np.arange(int(self.duration)) - (self.duration - 1) / 2
        return complex(self.amp) * np.exp(-0.5 * (t / self.sigma) ** 2)

    def to_openpulse(self):
        return f"gaussian({_cnum(self.amp)}, {_dur(self.duration)}, {_dur(self.sigma)})"


@dataclass(frozen=True)
class Drag(Waveform):
    amp: complex
    duration: float
    sigma: float
    beta: float

    def samples(self) -> np.ndarray:
        t = np.arange(int(self.duration)) - (self.duration - 1) / 2
        g = complex(self.amp) * np.exp(-0.5 * (t / self.sigma) ** 2)
        return g + 1j * self.beta * (-t / self.sigma**2) * g

    def to_openpulse(self):
        return f"drag({_cnum(self.amp)}, {_dur(self.duration)}, {_dur(self.sigma)}, {_num(self.beta)})"


@dataclass(frozen=True)
class Constant(Waveform):
    amp: complex
    duration: float

    def samples(self) -> np.ndarray:
        return np.full(int(self.duration), complex(self.amp))

    def to_openpulse(self):
        return f"constant({_cnum(self.amp)}, {_dur(self.duration)})"


@dataclass(frozen=True)
class GaussianSquare(Waveform):
    amp: complex
    duration: float
    sigma: float
    width: float

    def samples(self) -> np.ndarray:
        n = int(self.duration)
        rise = (self.duration - self.width) / 2
        t = np.arange(n, dtype=float)
        env = np.ones(n)
        left = t < rise
        right = t >= rise + self.width
        env[left] = np.exp(-0.5 * ((t[left] - rise) / self.sigma) ** 2)
        env[right] = np.exp(-0.5 * ((t[right] - rise - self.width) / self.sigma) ** 2)
        return complex(self.amp) * env

    def to_openpulse(self):
        return (f"gaussian_square({_cnum(self.amp)}, {_dur(self.duration)}, {_dur(self.sigma)}, "
                f"{_dur(self.width)})")


def _cnum(z: complex) -> str:
    z = complex(z)
    if z.imag == 0:
        return _num(z.real)
    return f"{_num(z.real)} + {_num(z.imag)}im"


@dataclass(frozen=True)
class Play:
    frame: str
    waveform: Waveform

    def to_openpulse(self):
        return f"play({self.frame}, {self.waveform.to_openpulse()});"

    @property
    def duration(self):
        return self.waveform.duration


@dataclass(frozen=True)
class PulseDelay:
    frame: str
    duration: float

    def to_openpulse(self):
        return f"delay[{_dur(self.duration)}] {self.frame};"


@dataclass(frozen=True)
class ShiftPhase:
    frame: str
    phase: float

    def to_openpulse(self):
        return f"shift_phase({self.frame}, {_num(self.phase)});"

    duration = 0.0


@dataclass(frozen=True)
class SetFrequency:
    frame: str
    frequency: float

    def to_openpulse(self):
        return f"set_frequency({self.frame}, {_num(self.frequency)});"

    duration = 0.0


@dataclass(frozen=True)
class ShiftFrequency:
    frame: str
    frequency: float

    def to_openpulse(self):
        return f"shift_frequency({self.frame}, {_num(self.frequency)});"

    duration = 0.0


@dataclass(frozen=True)
class Capture:
    frame: str
    duration: float

    def to_openpulse(self):
        return f"capture_v2({self.frame}, {_dur(self.duration)});"


PulseInstruction = Union[Play, PulseDelay, ShiftPhase, SetFrequency, ShiftFrequency, Capture]


@dataclass
class PulseSchedule:
    """An ordered list of pulse instructions on named frames.

    Instructions on the same frame are sequential; different frames run in
    parallel (frame-local time, as in OpenPulse).
    """

    name: str = "schedule"
    instructions: list = field(default_factory=list)

    def append(self, ins) -> "PulseSchedule":
        self.instructions.append(ins)
        return self

    @property
    def frames(self) -> list[str]:
        seen: dict[str, None] = {}
        for ins in self.instructions:
            seen.setdefault(ins.frame, None)
        return list(seen)

    @property
    def duration(self) -> float:
        t: dict[str, float] = {}
        for ins in self.instructions:
            t[ins.frame] = t.get(ins.frame, 0.0) + float(getattr(ins, "duration", 0.0))
        return max(t.values(), default=0.0)

    def to_openpulse(self, indent: str = "  ") -> str:
        return "\n".join(indent + ins.to_openpulse() for ins in self.instructions)

    def __eq__(self, other):
        return isinstance(other, PulseSchedule) and self.instructions == other.instructions


@dataclass
class Calibration:
    """``defcal gate(params) $q0, $q1 { schedule }``."""

    gate: str
    qubits: tuple[int, ...]
    schedule: PulseSchedule
    params: tuple[float, ...] = ()

    def to_defcal(self) -> str:
        ps = f"({', '.join(_num(p) for p in self.params)})" if self.params else ""
        qs = ", ".join(f"${q}" for q in self.qubits)
        body = self.schedule.to_openpulse("    ")
        return f"defcal {self.gate}{ps} {qs} {{\n{body}\n}}"

    def __eq__(self, other):
        return (isinstance(other, Calibration) and other.gate == self.gate and other.qubits == self.qubits
                and tuple(other.params) == tuple(self.params) and other.schedule == self.schedule)


def cal_preamble(ports: Sequence[str], frames: Sequence[Frame]) -> str:
    lines = [f"    extern port {p};" for p in ports] + [f"    {f.declare()}" for f in frames]
    return "cal {\n" + "\n".join(lines) + "\n}"


# ---------------------------------------------------------------------------
# parsing (the subset we emit)
# ---------------------------------------------------------------------------
_DUR_RE = r"([0-9.eE+-]+)dt"


def _parse_cnum(s: str) -> complex:
    s = s.strip()
    m = re.fullmatch(r"([^ ]+)\s*\+\s*([^ ]+)im", s)
    if m:
        return complex(float(m.group(1)), float(m.group(2)))
    return float(s)


def _args(s: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
            continue
        depth += ch == "("
        depth -= ch == ")"
        cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def _parse_dt(s: str) -> float:
    m = re.fullmatch(_DUR_RE, s.strip())
    if not m:
        raise ValueError(f"expected a duration in dt, got {s!r}")
    return float(m.group(1))


def _parse_waveform(s: str) -> Waveform:
    m = re.fullmatch(r"(\w+)\((.*)\)", s.strip(), flags=re.S)
    if not m:
        raise ValueError(f"cannot parse waveform {s!r}")
    kind, a = m.group(1), _args(m.group(2))
    if kind == "gaussian":
        return Gaussian(_parse_cnum(a[0]), _parse_dt(a[1]), _parse_dt(a[2]))
    if kind == "drag":
        return Drag(_parse_cnum(a[0]), _parse_dt(a[1]), _parse_dt(a[2]), float(a[3]))
    if kind == "constant":
        return Constant(_parse_cnum(a[0]), _parse_dt(a[1]))
    if kind == "gaussian_square":
        return GaussianSquare(_parse_cnum(a[0]), _parse_dt(a[1]), _parse_dt(a[2]), _parse_dt(a[3]))
    raise ValueError(f"unsupported waveform {kind}")


def parse_schedule(body: str, name: str = "schedule") -> PulseSchedule:
    """Parse the body of a ``defcal`` written in the supported OpenPulse subset."""
    sched = PulseSchedule(name)
    for stmt in [s.strip() for s in body.split(";") if s.strip()]:
        if m := re.fullmatch(r"play\((\w+),\s*(.*)\)", stmt, flags=re.S):
            sched.append(Play(m.group(1), _parse_waveform(m.group(2))))
        elif m := re.fullmatch(r"delay\[" + _DUR_RE + r"\]\s+(\w+)", stmt):
            sched.append(PulseDelay(m.group(2), float(m.group(1))))
        elif m := re.fullmatch(r"shift_phase\((\w+),\s*(.*)\)", stmt):
            sched.append(ShiftPhase(m.group(1), float(m.group(2))))
        elif m := re.fullmatch(r"set_frequency\((\w+),\s*(.*)\)", stmt):
            sched.append(SetFrequency(m.group(1), float(m.group(2))))
        elif m := re.fullmatch(r"shift_frequency\((\w+),\s*(.*)\)", stmt):
            sched.append(ShiftFrequency(m.group(1), float(m.group(2))))
        elif m := re.fullmatch(r"capture_v2\((\w+),\s*" + _DUR_RE + r"\)", stmt):
            sched.append(Capture(m.group(1), float(m.group(2))))
        else:
            raise ValueError(f"unsupported pulse statement: {stmt!r}")
    return sched


def parse_frames(preamble: str) -> tuple[list[str], list[Frame]]:
    ports = re.findall(r"extern\s+port\s+(\w+)\s*;", preamble)
    frames = [Frame(m[0], m[1], float(m[2]), float(m[3])) for m in re.findall(
        r"frame\s+(\w+)\s*=\s*newframe\(\s*(\w+)\s*,\s*([^,]+),\s*([^)]+)\)\s*;", preamble)]
    return ports, frames


def default_calibrations(num_qubits: int, edges: Sequence[tuple[int, int]] = (), *,
                         dt: float = 0.222e-9, qubit_freqs: Sequence[float] | None = None,
                         sx_duration: int = 160, cx_duration: int = 1200) -> tuple[str, list[Calibration]]:
    """Generic DRAG/cross-resonance calibrations for an emulated device.

    Returns the ``cal`` preamble text and the list of calibrations for ``sx``,
    ``x`` on every qubit and ``cx`` on every coupling edge.
    """
    freqs = list(qubit_freqs) if qubit_freqs is not None else [4.9e9 + 0.05e9 * q for q in range(num_qubits)]
    ports = [f"d{q}" for q in range(num_qubits)]
    frames = [Frame(f"q{q}_drive", f"d{q}", freqs[q]) for q in range(num_qubits)]
    cals: list[Calibration] = []
    sigma = sx_duration / 4
    for q in range(num_qubits):
        fr = f"q{q}_drive"
        cals.append(Calibration("sx", (q,), PulseSchedule(f"sx_{q}", [Play(fr, Drag(0.1, sx_duration, sigma, 0.5))])))
        cals.append(Calibration("x", (q,), PulseSchedule(f"x_{q}", [Play(fr, Drag(0.2, sx_duration, sigma, 0.5))])))
    for a, b in edges:
        cr = Frame(f"cr_{a}_{b}", f"d{a}", freqs[b])
        frames.append(cr)
        width = cx_duration - 4 * 64
        sched = PulseSchedule(f"cx_{a}_{b}", [
            Play(cr.name, GaussianSquare(0.3, cx_duration // 2, 64, width // 2)),
            Play(f"q{a}_drive", Drag(0.2, sx_duration, sigma, 0.5)),
            Play(cr.name, GaussianSquare(-0.3, cx_duration // 2, 64, width // 2)),
        ])
        cals.append(Calibration("cx", (a, b), sched))
    _ = (math, dt)
    return cal_preamble(ports, frames), cals
