"""A short research session with the QsimFR SDK.

1. VQE ground state of H2 (minimal basis) with a UCCSD ansatz.
2. QAOA on a 6-node MaxCut ring.
3. A Bell-state circuit compiled and run on an emulated heavy-hex QPU.
"""

from qsimfr import QCircuit, Z, counts, expval
from qsimfr.algos import QAOA, VQE, h2_minimal_basis, maxcut_hamiltonian
from qsimfr.nn import UCCSD
from qsimfr.runtime import HybridExecutor, get_device

# 1. chemistry: VQE on molecular hydrogen
h2 = h2_minimal_basis()
vqe = VQE(h2.qubit_hamiltonian(), UCCSD(num_electrons=2)).run()
print(f"H2  VQE energy   {vqe.energy:+.8f} Ha")
print(f"H2  exact energy {h2.exact_energy():+.8f} Ha   (error {abs(vqe.energy - h2.exact_energy()):.1e})")

# 2. optimisation: QAOA for MaxCut on a 6-node ring
ring = [(i, (i + 1) % 6) for i in range(6)]
qaoa = QAOA(maxcut_hamiltonian(ring), reps=3, seed=1).run()
print(f"QAOA best cut    {qaoa.best_bitstring}  cut={-qaoa.best_cost:.0f}  "
      f"ratio={qaoa.approximation_ratio:.3f}")

# 3. hardware: route a Bell pair onto an emulated heavy-hex device
qc = QCircuit(2)
qc.h(0).cx(0, 1)
qpu = get_device("qpu.mock", topology="heavy_hex", rows=1, cols=1, shots=4000, seed=7)
zz, bits = HybridExecutor(qpu).run(qc, [expval(Z(0) @ Z(1)), counts()])
print(f"QPU <Z0 Z1>      {float(zz):+.4f}   counts {dict(sorted(bits.items()))}")
