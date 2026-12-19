"""Execution targets.

A :class:`Device` evaluates measurement processes of a compiled program for a
batch of slot values ``theta`` ``(b, S)``.  Simulator devices wrap the
simulators directly; QPU devices (``qpu.mock``, ``qpu.openqasm``) are defined in
:mod:`qsimfr.runtime.qpu`.

Device names::

    sim.statevector   exact (or shot-sampled) pure-state simulation
    sim.density       exact mixed-state simulation with an optional noise model
    qpu.mock          noisy hardware emulator behind the OpenQASM 3 job protocol
    qpu.openqasm      remote QPU speaking the open job protocol (REST or gRPC)
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..ir.measurements import MeasurementProcess
from ..simulators.density_matrix import DensityMatrixSimulator
from ..simulators.noise import NoiseModel
from ..simulators.program import Program
from ..simulators.statevector import StatevectorSimulator

__all__ = ["Device", "SimulatorDevice", "get_device", "register_device", "available_devices"]


class Device:
    """Abstract execution target."""

    name = "device"
    #: exact expectation values are available (no shot noise) when shots is None
    analytic = True
    #: the device can provide a final state for the adjoint method
    supports_adjoint = False
    #: results can be computed with native torch autograd
    supports_backprop = False

    def __init__(self, shots: int | None = None, seed: int | None = None):
        self.shots = shots
        self.rng = np.random.default_rng(seed)

    def execute(self, program: Program, theta, measurements: Sequence[MeasurementProcess], *,
                shots: int | None = None, bindings: Mapping[Any, Any] | None = None) -> list:
        raise NotImplementedError

    def capabilities(self) -> dict:
        return {"name": self.name, "analytic": self.analytic, "adjoint": self.supports_adjoint,
                "backprop": self.supports_backprop, "shots": self.shots}

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r}, shots={self.shots})"


class SimulatorDevice(Device):
    """``sim.statevector`` / ``sim.density``."""

    def __init__(self, kind: str = "statevector", *, shots: int | None = None, seed: int | None = None,
                 backend: str = "numpy", torch_device: Any = None, dtype: Any = None,
                 noise_model: NoiseModel | None = None, trajectories: int | None = None):
        super().__init__(shots, seed)
        if kind not in ("statevector", "density"):
            raise ValueError("kind must be 'statevector' or 'density'")
        self.kind = kind
        self.name = f"sim.{kind}"
        cls = StatevectorSimulator if kind == "statevector" else DensityMatrixSimulator
        self.simulator = cls(backend, device=torch_device, dtype=dtype, seed=seed, noise_model=noise_model,
                             trajectories=trajectories)
        noisy = noise_model is not None and not noise_model.is_trivial
        self.supports_adjoint = kind == "statevector" and not noisy
        self.supports_backprop = not (kind == "statevector" and noisy)

    @property
    def noise_model(self) -> NoiseModel | None:
        return self.simulator.noise_model

    def execute(self, program, theta, measurements, *, shots=None, bindings=None, initial_state=None):
        shots = self.shots if shots is None else (shots or None)
        return self.simulator.execute(program, theta, list(measurements), shots=shots, bindings=bindings,
                                      rng=self.rng, initial_state=initial_state)


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------
_REGISTRY: dict[str, Callable[..., Device]] = {}


def register_device(name: str, factory: Callable[..., Device]) -> None:
    _REGISTRY[name] = factory


def available_devices() -> list[str]:
    _ensure_qpu()
    return sorted(_REGISTRY)


def _ensure_qpu():
    from . import qpu  # noqa: F401  (registers qpu.* devices)


def get_device(name: str | Device = "sim.statevector", **options) -> Device:
    """Create a device by name (a :class:`Device` instance is returned unchanged)."""
    if isinstance(name, Device):
        return name
    _ensure_qpu()
    try:
        factory = _REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown device {name!r}; available: {sorted(_REGISTRY)}") from None
    return factory(**options)


register_device("sim.statevector", lambda **kw: SimulatorDevice("statevector", **kw))
register_device("sim.density", lambda **kw: SimulatorDevice("density", **kw))
