"""SWAP routing with a SABRE-style lookahead heuristic, and layout search.

The router walks the dependency DAG of the circuit.  Gates in the *front
layer* that already act on adjacent physical qubits are emitted; otherwise the
SWAP minimising

    H = mean_{g in F} d(g) + W * mean_{g in E} d(g),   scaled by a decay factor,

is inserted, where ``F`` is the front layer, ``E`` a lookahead window of
upcoming two-qubit gates and ``d`` the device distance of a gate's qubits.
Classical feed-forward blocks are routed in place and their SWAPs undone, so
the layout seen by the rest of the circuit is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..circuit import (
    Barrier,
    Delay,
    GateOp,
    IfElse,
    Instruction,
    Layout,
    Measurement,
    QCircuit,
    Reset,
)
from ..gates import get_gate
from .coupling import CouplingMap

__all__ = ["sabre_route", "sabre_layout", "RoutingResult", "TranspilerError"]

_SWAP = get_gate("swap")


class TranspilerError(RuntimeError):
    pass


@dataclass
class RoutingResult:
    ops: list[Instruction]
    initial: list[int]  # logical -> physical
    final: list[int]
    num_swaps: int


def _build_dag(ops: Sequence[Instruction]):
    preds = [0] * len(ops)
    succs: list[list[int]] = [[] for _ in ops]
    last_q: dict[int, int] = {}
    last_c: dict[int, int] = {}
    for i, ins in enumerate(ops):
        deps = set()
        for q in ins.qubits:
            if q in last_q:
                deps.add(last_q[q])
            last_q[q] = i
        for c in ins.clbits:
            if c in last_c:
                deps.add(last_c[c])
            last_c[c] = i
        for d in deps:
            succs[d].append(i)
        preds[i] = len(deps)
    return preds, succs


def _is_2q(ins: Instruction) -> bool:
    return isinstance(ins, GateOp) and len(ins.qubits) == 2


def sabre_route(ops: Sequence[Instruction], coupling: CouplingMap, layout: Sequence[int], *,
                seed: int | None = 0, lookahead: int = 20, weight: float = 0.5, decay_rate: float = 0.001,
                decay_reset: int = 5) -> RoutingResult:
    """Route ``ops`` (logical qubits) onto ``coupling`` starting from ``layout`` (logical->physical)."""
    for ins in ops:
        if isinstance(ins, GateOp) and len(ins.qubits) > 2:
            raise TranspilerError(f"routing requires <=2-qubit gates; found {ins.gate.name}")
    rng = np.random.default_rng(seed)
    D = coupling.distance_matrix
    l2p = list(layout)
    n_phys = coupling.num_qubits
    p2l = [-1] * n_phys
    for lq, pq in enumerate(l2p):
        p2l[pq] = lq
    preds, succs = _build_dag(ops)
    remaining = list(preds)
    front = [i for i, p in enumerate(preds) if p == 0]
    out: list[Instruction] = []
    decay = np.ones(n_phys)
    swaps = 0
    swaps_since_progress = 0
    swaps_since_reset = 0

    def emit(i: int):
        ins = ops[i]
        if isinstance(ins, IfElse):
            out.append(_route_ifelse(ins, coupling, l2p, seed=seed))
        else:
            out.append(ins.remap({q: l2p[q] for q in ins.qubits}))

    def apply_swap(p0: int, p1: int):
        nonlocal swaps
        out.append(GateOp(_SWAP, (p0, p1)))
        l0, l1 = p2l[p0], p2l[p1]
        p2l[p0], p2l[p1] = l1, l0
        if l0 >= 0:
            l2p[l0] = p1
        if l1 >= 0:
            l2p[l1] = p0
        swaps += 1

    def extended_set(front_ids):
        ext: list[int] = []
        seen = set(front_ids)
        queue = list(front_ids)
        while queue and len(ext) < lookahead:
            nxt = []
            for i in queue:
                for s in succs[i]:
                    if s not in seen:
                        seen.add(s)
                        if _is_2q(ops[s]):
                            ext.append(ops[s].qubits)
                        nxt.append(s)
            queue = nxt
        return ext[:lookahead]

    while front:
        executable = []
        for i in front:
            ins = ops[i]
            if not _is_2q(ins):
                executable.append(i)
            else:
                a, b = ins.qubits
                if coupling.is_adjacent(l2p[a], l2p[b]):
                    executable.append(i)
        if executable:
            for i in executable:
                emit(i)
                front.remove(i)
                for s in succs[i]:
                    remaining[s] -= 1
                    if remaining[s] == 0:
                        front.append(s)
            decay[:] = 1.0
            swaps_since_progress = 0
            continue
        # no progress possible: choose a swap
        if swaps_since_progress > 3 * n_phys:
            # escape hatch: walk the first blocked gate along a shortest path
            a, b = ops[front[0]].qubits
            path = coupling.shortest_path(l2p[a], l2p[b])
            for k in range(len(path) - 2):
                apply_swap(path[k], path[k + 1])
            swaps_since_progress = 0
            continue
        front_pairs = [ops[i].qubits for i in front]
        ext_pairs = extended_set(front)
        cand: set[tuple[int, int]] = set()
        for a, b in front_pairs:
            for p in (l2p[a], l2p[b]):
                for nb in coupling.neighbors(p):
                    cand.add((min(p, nb), max(p, nb)))
        best, best_score = [], np.inf
        for p0, p1 in sorted(cand):
            trial = list(l2p)
            l0, l1 = p2l[p0], p2l[p1]
            if l0 >= 0:
                trial[l0] = p1
            if l1 >= 0:
                trial[l1] = p0
            f = sum(D[trial[a], trial[b]] for a, b in front_pairs) / len(front_pairs)
            e = (sum(D[trial[a], trial[b]] for a, b in ext_pairs) / len(ext_pairs)) if ext_pairs else 0.0
            score = max(decay[p0], decay[p1]) * (f + weight * e)
            if score < best_score - 1e-12:
                best, best_score = [(p0, p1)], score
            elif abs(score - best_score) <= 1e-12:
                best.append((p0, p1))
        p0, p1 = best[int(rng.integers(len(best)))]
        apply_swap(p0, p1)
        decay[p0] += decay_rate
        decay[p1] += decay_rate
        swaps_since_progress += 1
        swaps_since_reset += 1
        if swaps_since_reset >= decay_reset:
            decay[:] = 1.0
            swaps_since_reset = 0
    return RoutingResult(out, list(layout), l2p, swaps)


def _route_ifelse(ins: IfElse, coupling: CouplingMap, l2p: list[int], seed) -> IfElse:
    def route_body(body):
        if body is None:
            return None
        res = sabre_route(body, coupling, l2p, seed=seed)
        # swap every logical qubit back so the outer layout is unchanged
        restore = _restore_layout(res.final, list(l2p), coupling) if res.final != list(l2p) else []
        return res.ops + restore

    return IfElse(ins.condition, route_body(ins.true_body), route_body(ins.false_body))


def _restore_layout(cur: list[int], target: list[int], coupling: CouplingMap) -> list[Instruction]:
    """SWAPs moving each logical qubit from ``cur[l]`` to ``target[l]``.

    Free physical qubits are given placeholder labels so the problem becomes a
    full permutation, which is then solved on a BFS spanning tree by filling
    leaves first (a filled leaf is never touched again).
    """
    n = coupling.num_qubits
    pos = list(cur)  # label -> physical
    goal = list(target)
    free_now = [p for p in range(n) if p not in set(cur)]
    free_goal = [p for p in range(n) if p not in set(target)]
    pos += free_now
    goal += free_goal
    occ = [-1] * n
    for lab, p in enumerate(pos):
        occ[p] = lab
    want = [-1] * n
    for lab, p in enumerate(goal):
        want[p] = lab
    # BFS spanning tree
    root = 0
    parent = {root: None}
    order = [root]
    for u in order:
        for v in coupling.neighbors(u):
            if v not in parent:
                parent[v] = u
                order.append(v)
    children: dict[int, set[int]] = {v: set() for v in order}
    for v, par in parent.items():
        if par is not None:
            children[par].add(v)
    alive = set(order)
    ops: list[Instruction] = []

    def tree_path(a, b):
        # path inside the alive part of the tree
        anc_a = []
        x = a
        while x is not None:
            anc_a.append(x)
            x = parent[x]
        anc_b = []
        x = b
        while x is not None:
            anc_b.append(x)
            x = parent[x]
        sa = set(anc_a)
        lca = next(x for x in anc_b if x in sa)
        return anc_a[: anc_a.index(lca) + 1] + list(reversed(anc_b[: anc_b.index(lca)]))

    # process vertices in reverse BFS order: each is a leaf of the remaining tree
    for v in reversed(order):
        lab = want[v]
        src = pos[lab]
        if src != v:
            path = tree_path(src, v)
            for k in range(len(path) - 1):
                p0, p1 = path[k], path[k + 1]
                a0, a1 = occ[p0], occ[p1]
                occ[p0], occ[p1] = a1, a0
                pos[a0], pos[a1] = p1, p0
                if a0 < len(cur) or a1 < len(cur):
                    ops.append(GateOp(_SWAP, (p0, p1)))
        alive.discard(v)
    return ops


def _reverse_ops(ops: Sequence[Instruction]) -> list[Instruction]:
    return list(reversed(ops))


def sabre_layout(circuit: QCircuit, coupling: CouplingMap, *, seed: int | None = 0, trials: int = 4,
                 iterations: int = 3, initial: Sequence[int] | None = None) -> RoutingResult:
    """Pick a layout by forward/backward SABRE passes; return the best routing found."""
    n_log = circuit.num_qubits
    n_phys = coupling.num_qubits
    if n_log > n_phys:
        raise TranspilerError(f"circuit needs {n_log} qubits but the device has {n_phys}")
    if not coupling.is_connected():
        raise TranspilerError("coupling map is not connected")
    ops = list(circuit.data)
    rng = np.random.default_rng(seed)
    best: RoutingResult | None = None
    starts: list[list[int]] = []
    if initial is not None:
        starts.append(list(initial))
    else:
        starts.append(list(range(n_log)))
        for _ in range(max(trials - 1, 0)):
            starts.append(list(rng.permutation(n_phys)[:n_log]))
    rev = _reverse_ops(ops)
    for k, start in enumerate(starts):
        layout = list(start)
        if initial is None:
            for _ in range(iterations):
                fwd = sabre_route(ops, coupling, layout, seed=None if seed is None else seed + k)
                bwd = sabre_route(rev, coupling, fwd.final, seed=None if seed is None else seed + k)
                layout = bwd.final
        res = sabre_route(ops, coupling, layout, seed=None if seed is None else seed + k)
        if best is None or res.num_swaps < best.num_swaps:
            best = res
    assert best is not None
    return best


def apply_routing(circuit: QCircuit, coupling: CouplingMap, result: RoutingResult) -> QCircuit:
    out = QCircuit(coupling.num_qubits, 0, name=circuit.name)
    for r in circuit.cregs:
        out.add_creg(r.name, r.size)
    out.data = list(result.ops)
    out.global_phase = circuit.global_phase
    out.calibrations = list(circuit.calibrations)
    out.cal_preamble = list(circuit.cal_preamble)
    out.metadata = dict(circuit.metadata)
    out.metadata["physical"] = True
    out.layout = Layout(dict(enumerate(result.initial)), dict(enumerate(result.final)), coupling.num_qubits)
    return out


_ = (Barrier, Delay, Measurement, Reset)
