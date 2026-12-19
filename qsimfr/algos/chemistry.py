"""Small electronic-structure problems for variational chemistry."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..ir.fermion import FermionOperator, jordan_wigner, molecular_hamiltonian, number_operator
from ..ir.observables import Observable

__all__ = ["ElectronicProblem", "h2_minimal_basis"]


@dataclass
class ElectronicProblem:
    """Spatial-orbital integrals plus electron count; builds qubit Hamiltonians."""

    h1: np.ndarray
    eri: np.ndarray  # chemists' notation (ij|kl)
    nuclear_repulsion: float
    num_electrons: int
    spin_interleaved: bool = True
    name: str = "molecule"

    @property
    def num_spin_orbitals(self) -> int:
        return 2 * self.h1.shape[0]

    def fermion_hamiltonian(self) -> FermionOperator:
        return molecular_hamiltonian(self.h1, self.eri, self.nuclear_repulsion,
                                     spin_interleaved=self.spin_interleaved)

    def qubit_hamiltonian(self) -> Observable:
        return jordan_wigner(self.fermion_hamiltonian())

    def number_observable(self) -> Observable:
        return jordan_wigner(number_operator(self.num_spin_orbitals))

    def exact_energy(self) -> float:
        """Lowest eigenvalue in the sector with ``num_electrons`` electrons."""
        n = self.num_spin_orbitals
        H = self.qubit_hamiltonian().to_matrix(n)
        idx = [i for i in range(2**n) if bin(i).count("1") == self.num_electrons]
        return float(np.linalg.eigvalsh(H[np.ix_(idx, idx)])[0])

    def hartree_fock_energy(self) -> float:
        n = self.num_spin_orbitals
        bits = "1" * self.num_electrons + "0" * (n - self.num_electrons)
        i = int(bits, 2)
        return float(np.real(self.qubit_hamiltonian().to_matrix(n)[i, i]))


def h2_minimal_basis() -> ElectronicProblem:
    """H2 in a minimal Slater-type-contracted basis at R = 1.4 bohr.

    Molecular-orbital integrals (hartree) from the classic textbook treatment
    of this molecule: ``h11 = -1.2528``, ``h22 = -0.4756``, ``J11 = 0.6746``,
    ``J22 = 0.6975``, ``J12 = 0.6636``, ``K12 = 0.1813``, nuclear repulsion
    ``1/1.4``.  The exact ground-state energy is about ``-1.1373`` hartree and the
    Hartree-Fock energy about ``-1.1167``.
    """
    h1 = np.diag([-1.2528, -0.4756])
    eri = np.zeros((2, 2, 2, 2))
    eri[0, 0, 0, 0] = 0.6746
    eri[1, 1, 1, 1] = 0.6975
    eri[0, 0, 1, 1] = eri[1, 1, 0, 0] = 0.6636
    for idx in [(0, 1, 0, 1), (0, 1, 1, 0), (1, 0, 0, 1), (1, 0, 1, 0)]:
        eri[idx] = 0.1813
    return ElectronicProblem(h1, eri, 1 / 1.4, 2, name="H2")
