"""Module containing the parent class for the approaches, which are exact without interaction on the quantum dot."""

import numpy as np

from ..wrappers.mytypes import complexnp
from ..wrappers.mytypes import doublenp

from ..leaddos import SharpBand
from ..leadstun import make_tleads_array
from ..qdot import make_hsingle_mtr

from .aprclass import Approach


class ApproachNonInteracting(Approach):
    """
    Parent class for the approaches, which use single-particle states instead of the many-body states.

    The occupations phi0 of the many-body states are not calculated, and dm_single is given instead.

    The leads have the bandwidths dband or the densities of states lead_dos. The bandwidth is infinite
    for itype=3, and if dband is not given. The other values of itype give the same results.

    Attributes
    ----------
    lead_dos : dict
        lead_dos[lead] is SharpBand, Lorentzian, or FittedDensity for a lead, which does not have infinite bandwidth.
    dm_single : array
        Single-particle density matrix of the quantum dot, where dm_single[i, j] is the average of d_j^dagger d_i.
    """

    indexing_class_name = 'StateIndexing'
    supports_lead_dos = True

    def restart(self):
        Approach.restart(self)
        self.lead_dos = {}
        self.dm_single = None
        self.success = False

    # region Preparation

    def check_parameters(self):
        """Checks if the approach is valid for the quantum dot."""
        if self.si.nsingle == 0:
            raise ValueError('The Landauer-Buttiker approach needs the single-particle Hamiltonian hsingle')
        if any(value != 0 for value in self.qd.coulomb.values()):
            raise ValueError('The Landauer-Buttiker approach works only without interaction, but coulomb is not zero')
        if not self.si.has_all_states():
            raise ValueError('The Landauer-Buttiker approach needs all many-body states, but some of them are removed')

    def make_dot_matrices(self, gate):
        """
        Makes the single-particle Hamiltonian and the tunneling amplitudes of the quantum dot.

        Parameters
        ----------
        gate : float
            Energy which is added to the single-particle states.

        Returns
        -------
        hsingle, tleads : ndarray
            nsingle by nsingle and nleads by nsingle arrays.
        """
        qd, si = self.qd, self.si
        hsingle = make_hsingle_mtr(qd.hsingle, si.nsingle, complexnp, qd.herm_hs)
        tleads = make_tleads_array(self.leads.tleads, si)
        if gate != 0:
            hsingle += gate * np.eye(si.nsingle)
        return hsingle, tleads

    def check_matrices(self, hsingle, tleads):
        """Checks if the values are finite, and if the Hamiltonian is Hermitian."""
        if not (np.isfinite(hsingle).all() and np.isfinite(tleads).all()):
            raise ValueError('hsingle and tleads have to be finite')
        max_error = self.funcp.landauer_buttiker.max_hermitian_error * np.linalg.norm(hsingle)
        if np.linalg.norm(hsingle - hsingle.conj().T) > max_error:
            raise ValueError('hsingle has to be Hermitian')

    def make_lead_dos(self):
        """Makes a dictionary with the densities of states of the leads, which do not have infinite bandwidth."""
        lead_dos = {}
        for lead in range(self.si.nleads):
            # For symmetry='spin' nleads_sym is a half of all leads
            lead_sym = lead % self.si.nleads_sym
            dos = self.funcp.lead_dos.get(lead_sym) or self.make_band(lead)
            if dos is not None:
                lead_dos[lead] = dos
        return lead_dos

    def make_band(self, lead):
        """Makes the density of states for the bandwidth of the lead, or gives None if the bandwidth is infinite."""
        dmin, dmax = self.leads.dlst[lead]
        is_infinite = dmin == -np.inf and dmax == np.inf
        is_missing = dmin == dmax == 0
        if self.funcp.itype == 3 or is_infinite or is_missing:
            return None
        return SharpBand(dmin, dmax)

    @staticmethod
    def check_temperatures(tlst):
        if tlst.min(initial=0) < 0:
            raise ValueError('The temperatures cannot be negative')

    def prepare_kernel_handler(self):
        """There is no kernel."""

    def prepare_arrays(self):
        nleads, nsingle = self.si.nleads, self.si.nsingle
        self.current = np.zeros(nleads, dtype=doublenp)
        self.energy_current = np.zeros(nleads, dtype=doublenp)
        self.heat_current = np.zeros(nleads, dtype=doublenp)
        self.dm_single = np.zeros((nsingle, nsingle), dtype=complexnp)

    def clean_arrays(self):
        self.current.fill(0.0)
        self.energy_current.fill(0.0)
        self.heat_current.fill(0.0)
        self.dm_single.fill(0.0)

    def prepare_solver(self):
        """There is no kernel."""

    # endregion Preparation

    def print_decoupled_warning(self):
        self.funcp.print_warning(
            1,
            'WARNING: Some levels of the quantum dot are decoupled from all the leads. '
            'Their occupations are not determined by the leads and are set to zero in dm_single. '
            'The currents are not affected. '
            'This warning will not be shown again.',
        )

    def is_unitary(self, smatrix):
        """
        Checks if the scattering matrix is unitary for all energies.

        At the energy of a level, which is decoupled from the leads, the linear equations can give large rounding
        errors, and then the matrix is not unitary.

        Parameters
        ----------
        smatrix : ndarray
            nleads by nleads by nenergies array, which does not include the identity matrix.
        """
        one = np.eye(len(smatrix))
        matrices = np.moveaxis(smatrix, -1, 0) + one
        errors = abs(matrices @ matrices.conj().swapaxes(1, 2) - one)
        return errors.max(initial=0) < self.funcp.landauer_buttiker.max_unitary_error
