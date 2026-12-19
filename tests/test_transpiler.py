import math

import numpy as np
import pytest

from qsimfr.ir import GateOp, IfElse, Param, QCircuit, get_gate
from qsimfr.ir.transpiler import (
    CouplingMap,
    Fuse2Q,
    PassManager,
    Target,
    TranspilerError,
    Unroll,
    kak_decompose,
    num_cx_required,
    one_qubit_ops,
    optimize_for_simulation,
    synthesize_unitary,
    transpile,
    two_qubit_ops,
)
from qsimfr.ir.transpiler.synthesis import ops_unitary, uc_rotation_ops

from ._util import (
    assert_equiv_up_to_phase,
    assert_on_coupling_map,
    assert_routed_equivalent,
    haar_unitary,
    random_circuit,
)

# ---------------------------------------------------------------------------
# synthesis
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("basis", ["u3", "zsx", "zyz", "zxz"])
def test_one_qubit_synthesis_exact(basis, rng):
    special = [np.eye(2), get_gate("x").matrix(), get_gate("h").matrix(), get_gate("sx").matrix(),
               get_gate("rz").matrix([1.1]), get_gate("ry").matrix([math.pi])]
    for U in special + [haar_unitary(2, rng) for _ in range(40)]:
        ops, phase = one_qubit_ops(U, basis)
        assert np.allclose(ops_unitary(ops, 1, phase), U, atol=1e-10)


@pytest.mark.parametrize("name,expected", [
    ("cx", 1), ("cz", 1), ("cy", 1), ("ch", 1), ("iswap", 2), ("swap", 3),
])
def test_two_qubit_minimal_cnot_count(name, expected):
    U = get_gate(name).matrix()
    assert num_cx_required(U) == expected
    ops, phase = two_qubit_ops(U)
    assert sum(1 for g, _, _ in ops if (g if isinstance(g, str) else g.name) == "cx") == expected
    assert np.allclose(ops_unitary(ops, 2, phase), U, atol=1e-9)


def test_two_qubit_random_and_degenerate(rng):
    cases = [haar_unitary(4, rng) for _ in range(60)]
    # locally equivalent to exp(i a XX): two CNOTs suffice
    for _ in range(20):
        a = rng.uniform(-0.7, 0.7)
        core = get_gate("rxx").matrix([2 * a])
        cases.append(np.kron(haar_unitary(2, rng), haar_unitary(2, rng)) @ core
                     @ np.kron(haar_unitary(2, rng), haar_unitary(2, rng)))
    for i, U in enumerate(cases):
        ops, phase = two_qubit_ops(U)
        assert np.allclose(ops_unitary(ops, 2, phase), U, atol=1e-8)
        n_cx = sum(1 for g, _, _ in ops if (g if isinstance(g, str) else g.name) == "cx")
        assert n_cx <= (3 if i < 60 else 2)


def test_kak_reconstruction(rng):
    for _ in range(20):
        U = haar_unitary(4, rng)
        k = kak_decompose(U)
        assert np.allclose(k.unitary(), U, atol=1e-9)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_quantum_shannon_decomposition(n, rng):
    U = haar_unitary(2**n, rng)
    ops = synthesize_unitary(U)
    V = ops_unitary([(g, q, p) for g, q, p in ops], n)
    assert np.allclose(V, U, atol=1e-8)
    assert all(len(q) <= 2 for _, q, _ in ops)


def test_uniformly_controlled_rotation(rng):
    angles = rng.uniform(-3, 3, 8)
    ops = uc_rotation_ops("y", angles, [0, 1, 2], 3)
    U = ops_unitary(ops, 4)
    for j in range(8):
        block = U[2 * j:2 * j + 2, 2 * j:2 * j + 2]
        assert np.allclose(block, get_gate("ry").matrix([angles[j]]), atol=1e-12)


# ---------------------------------------------------------------------------
# coupling maps
# ---------------------------------------------------------------------------


def test_coupling_map_families():
    assert CouplingMap.linear(5).distance(0, 4) == 4
    assert CouplingMap.ring(6).distance(0, 4) == 2
    g = CouplingMap.grid(3, 3)
    assert g.degree(4) == 4 and g.distance(0, 8) == 4
    hh = CouplingMap.heavy_hex(2, 2)
    degs = [hh.degree(q) for q in range(hh.num_qubits)]
    assert hh.is_connected and max(degs) == 3 and min(degs) >= 1
    # every edge joins a degree-3 node to a degree-2 node or two degree-2 nodes (heavy edges)
    assert all(not (hh.degree(a) == 3 and hh.degree(b) == 3) for a, b in hh.edges)
    path = hh.shortest_path(0, hh.num_qubits - 1)
    assert all(hh.is_adjacent(a, b) for a, b in zip(path, path[1:]))
    assert CouplingMap.from_dict(hh.to_dict()).edges == hh.edges


# ---------------------------------------------------------------------------
# routing and full pipelines
# ---------------------------------------------------------------------------
def _connected_patch(cm, size):
    order, seen = [0], {0}
    for q in order:
        for nb in cm.neighbors(q):
            if nb not in seen:
                seen.add(nb)
                order.append(nb)
    return cm.subgraph(sorted(order[:size]))


TOPOLOGIES = {
    "linear": CouplingMap.linear(6),
    "ring": CouplingMap.ring(6),
    "grid": CouplingMap.grid(2, 3),
    "heavy_hex_patch": _connected_patch(CouplingMap.heavy_hex(1, 1), 8),
}


@pytest.mark.parametrize("topo", list(TOPOLOGIES))
@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_routing_validity_and_equivalence(topo, level):
    cm = TOPOLOGIES[topo]
    for seed in range(2):
        qc = random_circuit(5, 40, seed=seed + 10 * level)
        out = transpile(qc, coupling_map=cm, optimization_level=level, seed=seed)
        assert_on_coupling_map(out, cm)
        assert set(out.count_ops()) <= {"rz", "sx", "x", "cx"}
        assert_routed_equivalent(qc, out)


def test_routing_on_large_heavy_hex():
    cm = CouplingMap.heavy_hex(2, 2)
    qc = random_circuit(12, 120, seed=4)
    out = transpile(qc, coupling_map=cm, optimization_level=1)
    assert_on_coupling_map(out, cm)
    assert out.metadata["num_swaps"] > 0
    assert sorted(out.layout.final.keys()) == list(range(12))
    assert len(set(out.layout.final.values())) == 12


@pytest.mark.parametrize("basis", [("rz", "sx", "x", "cz"), ("rz", "sx", "iswap"), ("rx", "ry", "rz", "cx"),
                                   ("u3", "cx"), ("rz", "sx", "x", "cx")])
def test_basis_translation(basis):
    qc = random_circuit(3, 40, seed=7)
    out = transpile(qc, basis_gates=basis, optimization_level=2)
    assert set(out.count_ops()) <= set(basis)
    assert_equiv_up_to_phase(out.to_matrix(), qc.to_matrix())


def test_symbolic_parameters_survive_transpilation():
    t = Param("t")
    w = Param("w")
    qc = QCircuit(3)
    qc.h(0).rx(2 * t, 1).crz(w, 0, 2).rzz(t - w, 1, 2).cry(np.cos(t), 2, 0)
    out = transpile(qc, coupling_map=CouplingMap.linear(3), optimization_level=2)
    assert {p.name for p in out.parameters} == {"t", "w"}
    vals = {"t": 0.41, "w": -1.3}
    assert_routed_equivalent(qc.bind(vals), out.bind(vals))


def test_directed_coupling_map():
    cm = CouplingMap(3, [(0, 1), (1, 2)], directed=True)
    qc = QCircuit(3)
    qc.cx(1, 0).cx(2, 1).h(2).cx(0, 2)
    out = transpile(qc, coupling_map=cm, optimization_level=1, initial_layout=[0, 1, 2])
    for ins in out.iter_ops():
        if isinstance(ins, GateOp) and len(ins.qubits) == 2:
            assert cm.has_edge(*ins.qubits)
    assert_routed_equivalent(qc, out)


def test_optimization_reduces_gate_count():
    qc = QCircuit(2)
    for _ in range(5):
        qc.h(0).h(0).cx(0, 1).cx(0, 1).rz(0.1, 1).rz(0.2, 1)
    qc.t(0).tdg(0).s(1).sdg(1)
    out = transpile(qc, optimization_level=1)
    assert out.count_ops().get("cx", 0) == 0
    assert out.size() <= 1
    assert_equiv_up_to_phase(out.to_matrix(), qc.to_matrix())


def test_two_qubit_block_fusion_lowers_cnots():
    qc = QCircuit(2)
    for k in range(6):  # six CNOTs that multiply to a 3-CNOT-class operator
        qc.cx(0, 1).rz(0.3 * k + 0.1, 1).ry(0.2, 0).cx(1, 0).rx(0.7, 1)
    out = transpile(qc, optimization_level=2)
    assert out.count_ops()["cx"] <= 3
    assert_equiv_up_to_phase(out.to_matrix(), qc.to_matrix())
    fused = PassManager([Unroll(), Fuse2Q("unitary")]).run(qc)
    assert fused.size() == 1
    assert_equiv_up_to_phase(fused.to_matrix(), qc.to_matrix())


def test_optimize_for_simulation_is_exact():
    qc = random_circuit(4, 60, seed=11)
    out = optimize_for_simulation(qc)
    assert out.size() < qc.size()
    assert_equiv_up_to_phase(out.to_matrix(), qc.to_matrix())


def test_feed_forward_blocks_are_routed_and_layout_restored():
    cm = CouplingMap.linear(4)
    body = [GateOp(get_gate("cx"), (0, 3), ()), GateOp(get_gate("cz"), (1, 3), ()),
            GateOp(get_gate("rx"), (2,), (0.4,)), GateOp(get_gate("cx"), (3, 0), ())]
    qc = QCircuit(4, 1)
    qc.measure(0, 0)
    qc.if_else((0, 1), body, [GateOp(get_gate("swap"), (0, 2), ())])
    qc.cx(0, 3).measure(3, 0)
    out = transpile(qc, coupling_map=cm, optimization_level=1, initial_layout=[0, 1, 2, 3])
    assert_on_coupling_map(out, cm)
    blocks = [ins for ins in out.data if isinstance(ins, IfElse)]
    assert len(blocks) == 1
    ref_t = QCircuit(4)
    for g in body:
        ref_t.append(g)
    routed_t = QCircuit(4)
    for g in blocks[0].true_body:
        routed_t.append(g)
    # the block leaves the layout untouched, so it must equal the logical block exactly
    assert_equiv_up_to_phase(routed_t.to_matrix(), ref_t.to_matrix())
    routed_f = QCircuit(4)
    for g in blocks[0].false_body:
        routed_f.append(g)
    ref_f = QCircuit(4)
    ref_f.swap(0, 2)
    assert_equiv_up_to_phase(routed_f.to_matrix(), ref_f.to_matrix())


def test_too_large_circuit_is_rejected():
    with pytest.raises(TranspilerError):
        transpile(random_circuit(5, 10, seed=0), coupling_map=CouplingMap.linear(3))


def test_target_basis_properties():
    t = Target(coupling_map=CouplingMap.grid(2, 2), basis_gates=("rz", "sx", "x", "iswap"))
    assert t.two_qubit_gate == "iswap" and t.one_qubit_basis == "zsx" and t.num_qubits == 4


@pytest.mark.parametrize("factory", [lambda: CouplingMap.linear(5), lambda: CouplingMap.grid(3, 4),
                                     lambda: CouplingMap.heavy_hex(1, 1), lambda: CouplingMap.heavy_hex(2, 2),
                                     lambda: CouplingMap.ring(7)])
def test_layout_is_complete_and_distinct(factory):
    cm = factory()
    pos = cm.layout()
    assert sorted(pos) == list(range(cm.num_qubits))
    pts = {tuple(np.round(p, 6)) for p in pos.values()}
    assert len(pts) == cm.num_qubits


@pytest.mark.parametrize("factory", [lambda: CouplingMap.linear(6), lambda: CouplingMap.grid(3, 3),
                                     lambda: CouplingMap.heavy_hex(1, 2), lambda: CouplingMap.heavy_hex(2, 1)])
def test_lattice_layouts_draw_unit_edges(factory):
    cm = factory()
    pos = cm.layout()
    for a, b in cm.edges:
        assert np.hypot(pos[a][0] - pos[b][0], pos[a][1] - pos[b][1]) == pytest.approx(1.0)
