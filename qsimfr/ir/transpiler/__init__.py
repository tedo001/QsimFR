"""Topology-aware transpiler.

``transpile(circuit, target)`` runs, depending on ``optimization_level``:

0. unroll to <=2-qubit library gates, SABRE layout + SWAP routing, basis translation
1. + inverse cancellation, rotation merging, single-qubit run resynthesis
2. + KAK re-synthesis of two-qubit blocks (fewer CNOTs), iterated clean-up
3. + more layout trials
"""

from __future__ import annotations

from typing import Sequence

from ..circuit import QCircuit
from .coupling import CouplingMap
from .passes import (
    BasePass,
    BasisTranslator,
    CancelInverses,
    CheckMap,
    Fuse2Q,
    GateDirection,
    MergeRotations,
    Optimize1Q,
    PassManager,
    PropertySet,
    RemoveBarriers,
    SabreLayoutRouting,
    Target,
    Unroll,
)
from .routing import TranspilerError, sabre_layout, sabre_route
from .synthesis import (
    kak_decompose,
    num_cx_required,
    one_qubit_ops,
    synthesize_unitary,
    two_qubit_ops,
)

__all__ = [
    "transpile",
    "optimize_for_simulation",
    "preset_pass_manager",
    "CouplingMap",
    "Target",
    "PassManager",
    "PropertySet",
    "BasePass",
    "Unroll",
    "BasisTranslator",
    "CancelInverses",
    "MergeRotations",
    "Optimize1Q",
    "Fuse2Q",
    "SabreLayoutRouting",
    "GateDirection",
    "RemoveBarriers",
    "CheckMap",
    "TranspilerError",
    "sabre_layout",
    "sabre_route",
    "kak_decompose",
    "num_cx_required",
    "one_qubit_ops",
    "two_qubit_ops",
    "synthesize_unitary",
]


def preset_pass_manager(target: Target, optimization_level: int = 1, seed: int | None = 0,
                        initial_layout: Sequence[int] | None = None) -> PassManager:
    basis = target.basis_gates
    cm = target.coupling_map
    pm = PassManager()
    pm.append(Unroll())
    if optimization_level >= 1:
        pm.append(CancelInverses())
        pm.append(MergeRotations())
    if optimization_level >= 2:
        pm.append(Fuse2Q("resynth"))
        pm.append(CancelInverses())
    if cm is not None:
        trials = {0: 1, 1: 4, 2: 6, 3: 16}.get(optimization_level, 4)
        pm.append(SabreLayoutRouting(cm, seed=seed, trials=trials, initial_layout=initial_layout))
    pm.append(BasisTranslator(basis))
    if cm is not None and cm.directed:
        pm.append(GateDirection(cm))
        pm.append(BasisTranslator(basis))
    rounds = {0: 0, 1: 1, 2: 3, 3: 4}.get(optimization_level, 1)
    for _ in range(rounds):
        pm.append(Optimize1Q(basis_gates=basis))
        pm.append(CancelInverses())
        pm.append(MergeRotations())
    if cm is not None:
        pm.append(CheckMap(cm))
    return pm


def transpile(circuit: QCircuit, target: Target | None = None, *, coupling_map: CouplingMap | None = None,
              basis_gates: Sequence[str] | None = None, optimization_level: int = 1, seed: int | None = 0,
              initial_layout: Sequence[int] | None = None) -> QCircuit:
    """Compile ``circuit`` for ``target`` (or for ``coupling_map``/``basis_gates``)."""
    if target is None:
        target = Target(coupling_map=coupling_map, basis_gates=tuple(basis_gates or ("rz", "sx", "x", "cx")))
    pm = preset_pass_manager(target, optimization_level, seed, initial_layout)
    out = pm.run(circuit)
    out.metadata["transpile_log"] = pm.properties.get("log", [])
    if "num_swaps" in pm.properties:
        out.metadata["num_swaps"] = pm.properties["num_swaps"]
    if pm.properties.get("is_mapped") is False:
        raise TranspilerError("routing produced gates outside the coupling map")
    return out


def optimize_for_simulation(circuit: QCircuit) -> QCircuit:
    """Fuse numeric 1q runs and 2q blocks into dense unitaries (fewer kernel calls)."""
    pm = PassManager([Unroll(), CancelInverses(), MergeRotations(), Fuse2Q("unitary"), Optimize1Q("u3")])
    return pm.run(circuit)
