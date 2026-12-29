"""
Module for exact transport calculations without interaction on the quantum dot.

The currents are given by the Landauer-Buttiker (transmission) formula for any
number of leads, assuming energy independent tunneling amplitudes. For infinite
bandwidth of the leads, the retarded Green's function of the single-particle
states is

G(E) = 1/(E-Heff),  Heff = h - i/2*sum_l Gamma_l,  Gamma_l[i, j] = 2*pi*t_li*conj(t_lj),

where h[i, j] multiplies d_i^dagger d_j, and t_li multiplies d_i^dagger c_l. The
transmission is a sum over the poles of G(E), which are the levels of the quantum
dot coupled to the leads. So the energy integrals with the Fermi functions are
given by digamma functions, and no energy grid is needed. The formula does not give
the density matrix dm_single, which is calculated from the same G(E).

A lead with the bandwidth dband, or with an energy dependent density of states, is
replaced by a lead with infinite bandwidth and a few lead levels in front of it, see
leaddos.py. They are added to the single-particle states, so that the same equations
are solved.
"""

import numpy as np
from numpy import pi
from scipy import linalg

from ...wrappers.mytypes import complexnp
from ...wrappers.mytypes import doublenp
from ...wrappers.mytypes import longnp

from ...leaddos import FittedDensity
from ...leaddos import SharpBand
from ...leaddos import add_lead_levels
from ...leadstun import make_tleads_array
from ...qdot import make_hsingle_mtr
from ...specfunc.specfunc import digamma_mtr
from ...specfunc.specfunc import func_landauer_buttiker

from ..aprclass import Approach
from ..sweep import SweepPoints
from ..sweep import SweepResults


# ---------------------------------------------------------------------------------------------------
# Landauer-Buttiker approach
# ---------------------------------------------------------------------------------------------------
class ApproachLandauerButtiker(Approach):
    """
    Exact stationary transport without interaction.

    The leads have the bandwidths dband or the densities of states lead_dos. The bandwidth is infinite
    for itype=3, and if dband is not given. The other values of itype give the same results. Rounding errors
    grow with the bandwidth, so itype=3 is better if dband is more than 1e8 times larger than the other energies.

    The many-body states are not used: phi0 is not calculated, and dm_single is given instead.

    Attributes
    ----------
    nstates : int
        Number of the single-particle states. The first nsingle states are of the quantum dot,
        and the others are the lead levels.
    hsingle_mtr : array
        nstates by nstates array with the values of qd.hsingle, and of the lead levels.
    tleads_mtr : array
        nleads by nstates array with the values of leads.tleads, and of the lead levels.
    lead_dos : dict
        lead_dos[lead] is SharpBand, Lorentzian, or FittedDensity for a lead, which does not have infinite bandwidth.
    lead_bonds : LeadBonds or None
        The hoppings between the lead levels and the quantum dot. None if all leads have infinite bandwidth.
    heff : array
        Effective Hamiltonian Heff for these values.
    has_levels : bool
        True if the levels of heff are found.
    level_properties : dict
        Values of funcp.landauer_buttiker, for which the levels are found.
    nenergies : int
        Number of the energies, for which transmission() was called with this heff.
    vals : array
        Energies of the nstates levels, which are the eigenvalues of heff. The imaginary part is -1/2 of the width.
    vecs, inv_vecs : array
        nstates by nstates array, where the columns are the eigenvectors of heff, and its inverse.
    amp_in, amp_out : array
        nstates by nleads and nleads by nstates arrays containing the tunneling amplitudes
        from the leads to the levels, and from the levels to the leads.
    is_exceptional : bool
        True close to an exceptional point, where two levels and their eigenvectors become equal.
        Then the arrays with the names schur_* are used, and not the levels.
    ndecoupled : int
        Number of the levels, which are decoupled from all the leads. The leads do not determine
        the occupations of such levels, and in dm_single the levels are empty.
    outside_weight : float
        Number of the states of the quantum dot, which are outside the bandwidths of all the leads.
    inv_differences : array
        nstates by nstates array containing 1/(vals[i]-conj(vals[j])).
    currentfct : array
        nleads by nstates array containing the factors, which multiply leadfct of the same lead in the currents.
    bond_leads : array
        Array with nbonds entries. A lead has one bond, and a lead with lead levels has two of them.
    bond_in, bond_out : array
        nbonds by nstates arrays containing the amplitudes for the current through each bond, see make_currents().
    leadfct : array
        nleads by nstates array containing func_landauer_buttiker() for all leads and levels.
    schur_heff, schur_vecs, schur_amp_out : array
        Upper triangular matrix of heff for the states, which are coupled to the leads, the orthonormal vectors
        of these states as columns, and the tunneling amplitudes from them to the leads.
    dm_single : array
        Single-particle density matrix of the quantum dot, where dm_single[i, j] is the average of d_j^dagger d_i.
    """

    kerntype = 'pyLandauerButtiker'
    indexing_class_name = 'StateIndexing'
    supports_lead_dos = True

    def restart(self):
        Approach.restart(self)
        self.nstates = 0
        self.hsingle_mtr, self.tleads_mtr, self.heff = None, None, None
        self.has_levels, self.nenergies = False, 0
        self.level_properties = None
        self.vals, self.vecs, self.inv_vecs = None, None, None
        self.amp_in, self.amp_out = None, None
        self.is_exceptional, self.ndecoupled = False, 0
        self.outside_weight = 0.0
        self.lead_dos, self.lead_bonds = {}, None
        self.inv_differences, self.currentfct, self.leadfct = None, None, None
        self.bond_leads, self.bond_in, self.bond_out = None, None, None
        self.schur_heff, self.schur_vecs, self.schur_amp_out = None, None, None
        self.dm_single = None
        self.success = False

    # region Solution

    def solve(self, qdq=True, rotateq=True, masterq=True, currentq=True, *args, **kwargs):
        """
        Calculates the currents and the single-particle density matrix.

        Parameters
        ----------
        qdq : bool
            Find the levels of the quantum dot coupled to the leads. The levels
            are kept, if only the chemical potentials and temperatures change.
        rotateq : bool
            Not used, because the levels already include the tunneling amplitudes.
        masterq : bool
            Calculate the single-particle density matrix.
        currentq : bool
            Calculate the current.
        """
        if qdq:
            self.generate_levels()
        if masterq:
            self.check_temperatures(self.leads.tlst)
            self.prepare_kern()
            if self.is_exceptional:
                self.solve_exceptional()
            else:
                self.generate_fct()
                self.solve_kern()
                if currentq:
                    self.generate_current()
            if self.ndecoupled > 0:
                self.print_decoupled_warning()
            if self.outside_weight > self.funcp.landauer_buttiker.max_outside_weight:
                self.print_outside_warning()

    def generate_levels(self, gate=0.0):
        """
        Generates the levels of the effective Hamiltonian, if it or funcp.landauer_buttiker is changed.

        See make_matrices() for gate.
        """
        self.generate_heff(gate)
        properties = vars(self.funcp.landauer_buttiker)
        if self.has_levels and self.level_properties == properties:
            return
        self.vals, self.vecs = np.linalg.eig(self.heff)
        try:
            self.inv_vecs = np.linalg.inv(self.vecs)
        except np.linalg.LinAlgError:
            self.inv_vecs = np.full(self.vecs.shape, np.inf)
        self.generate_outside_weight()
        self.generate_amplitudes()
        if self.is_exceptional:
            self.generate_schur_form()
        else:
            self.generate_currentfct()
            self.generate_bonds()
        self.has_levels, self.level_properties = True, dict(properties)

    def generate_heff(self, gate=0.0):
        """Generates the effective Hamiltonian, if the parameters are changed. See make_matrices() for gate."""
        self.check_parameters()
        hsingle, tleads = self.make_matrices(gate)
        properties = self.funcp.landauer_buttiker
        is_same = np.array_equal(hsingle, self.hsingle_mtr) and np.array_equal(tleads, self.tleads_mtr)
        if is_same and properties.reuse_levels:
            return

        if not (np.isfinite(hsingle).all() and np.isfinite(tleads).all()):
            raise ValueError('hsingle and tleads have to be finite')
        if np.linalg.norm(hsingle - hsingle.conj().T) > properties.max_hermitian_error * np.linalg.norm(hsingle):
            raise ValueError('hsingle has to be Hermitian')
        self.nstates, self.hsingle_mtr, self.tleads_mtr = len(hsingle), hsingle, tleads
        # In QmeQ an electron hops from the state i to the state j with the amplitude hsingle[i, j]
        self.heff = hsingle.T - 1j * pi * tleads.T @ tleads.conj()
        self.has_levels, self.nenergies = False, 0

    def check_parameters(self):
        """Checks if the approach is valid for the quantum dot."""
        if self.si.nsingle == 0:
            raise ValueError('The Landauer-Buttiker approach needs the single-particle Hamiltonian hsingle')
        if any(value != 0 for value in self.qd.coulomb.values()):
            raise ValueError('The Landauer-Buttiker approach works only without interaction, but coulomb is not zero')
        if not self.si.has_all_states():
            raise ValueError('The Landauer-Buttiker approach needs all many-body states, but some of them are removed')

    def make_matrices(self, gate):
        """
        Makes the single-particle Hamiltonian and the tunneling amplitudes.

        Parameters
        ----------
        gate : float
            Energy which is added to the single-particle states of the quantum dot, but not to the lead levels.

        Returns
        -------
        hsingle, tleads : ndarray
            nstates by nstates and nleads by nstates arrays.
        """
        qd, si = self.qd, self.si
        hsingle = make_hsingle_mtr(qd.hsingle, si.nsingle, complexnp, qd.herm_hs)
        tleads = make_tleads_array(self.leads.tleads, si)
        if gate != 0:
            hsingle += gate * np.eye(si.nsingle)
        self.lead_dos, self.lead_bonds = self.make_lead_dos(), None
        if self.lead_dos:
            hsingle, tleads, self.lead_bonds = add_lead_levels(hsingle, tleads, self.make_lead_levels())
        return hsingle, tleads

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

    def make_lead_levels(self):
        """Makes a dictionary with LeadLevels for the densities of states of the leads."""
        lead_levels, difference = {}, self.funcp.landauer_buttiker.lead_level_difference
        for lead, dos in self.lead_dos.items():
            levels = dos.make_levels()
            # A single level for each lead has no such problem, and stays exact
            if len(levels.tleads) > 1:
                levels = levels.scale(1 + lead * difference)
            lead_levels[lead] = levels
        return lead_levels

    def generate_outside_weight(self):
        """
        Generates the number of the states of the quantum dot, which are outside the bandwidths of all the leads.

        It is the integral of the spectral function -Im(Tr(G(E)))/pi below the lowest and above the highest band edge.
        """
        self.outside_weight = 0.0
        bands = [dos for dos in self.lead_dos.values() if isinstance(dos, (SharpBand, FittedDensity))]
        if len(bands) < self.si.nleads or not np.isfinite(self.inv_vecs).all():
            return
        nsingle = self.si.nsingle
        dmin, dmax = min(band.dmin for band in bands), max(band.dmax for band in bands)
        # Rounding errors can give a wrong sign of the imaginary part for the decoupled levels
        vals = self.vals.real - 1j * abs(self.vals.imag)
        weights = np.sum(self.vecs[:nsingle].T * self.inv_vecs[:, :nsingle], axis=1)
        integral = weights @ (np.log(dmin - vals) - np.log(dmax - vals))
        self.outside_weight = nsingle - integral.imag / pi

    def generate_amplitudes(self):
        """Generates the tunneling amplitudes between the levels and the leads, and the widths of the levels."""
        properties = self.funcp.landauer_buttiker
        # The columns of vecs are normalized, so these are the condition numbers of the eigenvalues
        cond = np.linalg.norm(self.inv_vecs, axis=1)
        self.is_exceptional = not cond.max() < properties.max_condition_number
        if self.is_exceptional:
            return

        self.amp_in = self.inv_vecs @ self.tleads_mtr.T
        self.amp_out = self.tleads_mtr.conj() @ self.vecs
        # For narrow levels, the amplitudes give more accurate widths than the eigenvalues
        widths = 2 * pi * np.sum(abs(self.amp_in) ** 2, axis=1) / cond**2
        total_width = 2 * pi * np.sum(abs(self.tleads_mtr) ** 2)
        is_decoupled = widths <= properties.min_relative_width * total_width
        self.ndecoupled = np.count_nonzero(is_decoupled)
        # A level without amplitudes does not contribute to the results. Any finite width avoids dividing by zero
        self.amp_in[is_decoupled] = 0
        widths[is_decoupled] = 1
        self.vals = self.vals.real - 0.5j * widths

    def generate_currentfct(self):
        """
        Generates the arrays for the currents, which do not depend on leadfct.

        The product of the Green's functions of two levels is split into simple fractions, so that
        only func_landauer_buttiker() is needed:

        1/((E-vals[i])*(E-conj(vals[j]))) = inv_differences[i, j]*(1/(E-vals[i])-1/(E-conj(vals[j]))).
        """
        vals, amp_in = self.vals, self.amp_in
        self.inv_differences = 1 / (vals[:, None] - vals.conj())
        occupation = amp_in @ amp_in.conj().T * self.inv_differences
        self.currentfct = 4 * pi * self.amp_out * (self.amp_out.conj() @ occupation.T)

    def generate_bonds(self):
        """
        Generates the amplitudes for the current through each bond.

        For infinite bandwidth, these are the amplitudes between the levels and the lead. For a lead with lead levels,
        they are the amplitudes at both ends of the hopping between the lead levels and the quantum dot. The currents
        between the lead and its lead levels are the same, but they are the differences of large numbers. For weak
        tunneling the rounding errors would be larger than the currents.
        """
        self.bond_leads = np.arange(self.si.nleads, dtype=longnp)
        self.bond_in, self.bond_out = self.amp_out, -4 * pi * self.amp_out
        if self.lead_bonds is None:
            return
        leads = self.lead_bonds.leads
        amp_levels, amp_dot = self.make_bond_amplitudes(self.vecs)
        self.currentfct[leads] = 0
        self.bond_leads = np.concatenate([self.bond_leads, leads])
        self.bond_in = np.concatenate([self.bond_in, amp_levels])
        self.bond_out = np.concatenate([self.bond_out, 2j * amp_dot])
        self.bond_in[leads], self.bond_out[leads] = amp_dot, -2j * amp_levels

    def make_bond_amplitudes(self, vecs):
        """Makes the amplitudes of the states vecs at the end of the lead levels, and at the quantum dot."""
        return self.lead_bonds.hopping @ vecs, self.lead_bonds.tleads.conj() @ vecs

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

    def generate_fct(self):
        """Generates the functions of the leads."""
        self.leadfct = self.make_leadfct(self.leads.mulst, self.leads.tlst)

    def make_leadfct(self, mulst, tlst):
        """
        Makes the functions of the leads for all levels.

        Parameters
        ----------
        mulst, tlst : ndarray
            Chemical potentials and temperatures, where the first index is the lead.

        Returns
        -------
        ndarray
            Array with the shape mulst.shape + (nstates,).
        """
        return func_landauer_buttiker(self.vals, mulst[..., None], tlst[..., None])

    def solve_kern(self):
        """Calculates the single-particle density matrix."""
        vecs, amp_in = self.vecs[: self.si.nsingle], self.amp_in
        # The density matrix solves heff*dm - dm*heff^dagger = rhs - rhs^dagger, which is simple for the levels
        rhs = (self.leadfct.T * amp_in) @ amp_in.conj().T
        rhs -= rhs.conj().T
        dm_levels = rhs * self.inv_differences
        self.dm_single[:] = vecs @ dm_levels @ vecs.conj().T
        self.success = True

    def generate_current(self):
        """Calculates the particle, energy, and heat currents from the leads into the quantum dot."""
        current, energy_current = self.make_currents(self.leadfct[:, None])
        self.current[:], self.energy_current[:] = current[:, 0], energy_current[:, 0]
        self.heat_current[:] = self.energy_current - self.leads.mulst * self.current

    def make_currents(self, leadfct):
        """
        Makes the particle and energy currents from the result of make_leadfct().

        Parameters
        ----------
        leadfct : ndarray
            nleads by npoints by nstates array.

        Returns
        -------
        current, energy_current : ndarray
            nleads by npoints arrays.
        """
        amp_in = self.amp_in
        # The currents are zero if the functions of all leads are equal, so the average can be subtracted.
        # This makes the rounding errors smaller
        fct = leadfct - leadfct.mean(axis=0)
        # Electrons from all the leads, which are on the quantum dot. The first index is the point
        occupation = (amp_in * np.moveaxis(fct, 0, -1)) @ amp_in.conj().T * self.inv_differences
        outflow = self.bond_out[:, None] * np.moveaxis(occupation @ self.bond_in.conj().T, -1, 0)
        levels = self.currentfct[:, None] * fct
        np.add.at(levels, self.bond_leads, outflow)
        return np.sum(levels, axis=-1).real, (levels @ self.vals).real

    def print_decoupled_warning(self):
        self.funcp.print_warning(
            1,
            'WARNING: Some levels of the quantum dot are decoupled from all the leads. '
            'Their occupations are not determined by the leads and are set to zero in dm_single. '
            'The currents are not affected. '
            'This warning will not be shown again.',
        )

    def print_outside_warning(self):
        self.funcp.print_warning(
            2,
            'WARNING: Some states of the quantum dot are outside the bandwidths of the leads. '
            'Their occupations are not determined by the leads, so dm_single is not reliable. '
            'The currents are not affected. '
            'This warning will not be shown again.',
        )

    # endregion Solution

    # region Sweep

    def sweep(self, mulst=None, tlst=None, gate=None, qdq=True, rotateq=True, **options):
        """
        Calculates the currents for all points together, see BuilderBase.sweep().

        The arguments after gate are not used. The levels are found again only if the Hamiltonian is changed.
        """
        points = SweepPoints(self.leads, mulst, tlst, gate)
        self.check_temperatures(points.tlst)
        if self.make_lead_dos():
            current, energy_current = np.zeros((2, self.si.nleads, points.size), dtype=doublenp)
            for value in np.unique(points.gate):
                selected = points.gate == value
                self.generate_levels(value)
                results = self.make_sweep_currents(points.mulst[:, selected], points.tlst[:, selected])
                current[:, selected], energy_current[:, selected] = results
            # Restore the levels without the shift
            self.generate_levels()
        else:
            # For infinite bandwidth, a shift of the quantum dot is the same as the opposite shift of the chemical
            # potentials and of the energies. So the levels are the same for all points
            self.generate_levels()
            current, energy_current = self.make_sweep_currents(points.mulst - points.gate, points.tlst)
            energy_current += points.gate * current
        heat_current = energy_current - points.mulst * current
        success = np.ones(points.size, dtype=bool)
        return SweepResults(points.shape, current, energy_current, heat_current, success)

    def make_sweep_currents(self, mulst, tlst):
        """
        Makes the particle and energy currents for the last levels.

        Parameters
        ----------
        mulst, tlst : ndarray
            nleads by npoints arrays containing chemical potentials and temperatures.

        Returns
        -------
        current, energy_current : ndarray
            nleads by npoints arrays.
        """
        npoints = mulst.shape[1]
        current, energy_current = np.zeros((2, self.si.nleads, npoints), dtype=doublenp)
        if self.is_exceptional:
            for i in range(npoints):
                results = self.make_solution_exceptional(mulst[:, i], tlst[:, i])
                current[:, i], energy_current[:, i], _ = results
        else:
            max_elements = self.funcp.landauer_buttiker.max_sweep_elements
            nblock = max(1, max_elements // self.nstates**2)
            for start in range(0, npoints, nblock):
                block = slice(start, start + nblock)
                leadfct = self.make_leadfct(mulst[:, block], tlst[:, block])
                current[:, block], energy_current[:, block] = self.make_currents(leadfct)
        return current, energy_current

    # endregion Sweep

    # region Energy-resolved functions

    def transmission(self, energy):
        """
        Transmission probabilities between the leads.

        Parameters
        ----------
        energy : float or ndarray
            Energies.

        Returns
        -------
        ndarray
            Array with the shape (nleads, nleads) + energy.shape. The element [l, lp] for different
            leads l and lp is the transmission function, which determines the current

            I_l = 1/(2*pi) * sum_lp int dE transmission[l, lp] * (f_l - f_lp).

            It is not symmetric when there are more than two leads and time reversal symmetry
            is broken. The diagonal element [l, l] is the reflection probability,
            so that every row and every column sums to one.
        """
        energy = np.asarray(energy, dtype=doublenp)
        egrid = energy.ravel()
        smatrix = self.make_smatrix(egrid)
        lead = np.arange(self.si.nleads)
        smatrix[lead, lead] += 1
        transmission = smatrix.real**2 + smatrix.imag**2
        return transmission.reshape(smatrix.shape[:2] + energy.shape)

    def make_smatrix(self, egrid):
        """Makes the nleads by nleads by len(egrid) scattering matrix. The identity matrix is not included."""
        self.generate_heff()
        self.nenergies += len(egrid)
        properties = self.funcp.landauer_buttiker
        is_few_energies = self.nenergies <= properties.max_linear_solve_energies
        is_many_levels = self.nstates >= properties.min_linear_solve_levels
        if is_few_energies and is_many_levels and not self.has_levels:
            try:
                smatrix = self.make_smatrix_direct(egrid, self.heff, self.tleads_mtr.conj())
                if self.is_unitary(smatrix):
                    return smatrix
            except np.linalg.LinAlgError:
                # The equations are singular at the energy of a decoupled level, see is_unitary()
                pass
        self.generate_levels()
        if self.is_exceptional:
            return self.make_smatrix_direct(egrid, self.schur_heff, self.schur_amp_out)
        # The scattering matrix is 1 + sum_k residues[:, :, k]/(E-vals[k])
        residues = -2j * pi * self.amp_out[:, None] * self.amp_in.T
        green = 1 / (egrid - self.vals[:, None])
        return residues @ green

    @staticmethod
    def make_smatrix_direct(egrid, heff, amp_out):
        """
        Makes the scattering matrix by solving linear equations for every energy.

        Parameters
        ----------
        egrid : ndarray
            Energies.
        heff, amp_out : ndarray
            Effective Hamiltonian, and the tunneling amplitudes from the quantum dot to the leads in the same basis.

        Returns
        -------
        ndarray
            nleads by nleads by len(egrid) array. The identity matrix is not included.
        """
        nleads, nstates = amp_out.shape
        amp_in, one = amp_out.conj().T, np.eye(nstates)
        smatrix = np.zeros((nleads, nleads, len(egrid)), dtype=complexnp)
        for i, energy in enumerate(egrid):
            green_amp = np.linalg.solve(energy * one - heff, amp_in)
            smatrix[:, :, i] = -2j * pi * amp_out @ green_amp
        return smatrix

    def is_unitary(self, smatrix):
        """
        Checks if the scattering matrix is unitary for all energies. See make_smatrix() for smatrix.

        At the energy of a level, which is decoupled from the leads, the linear equations can give large rounding
        errors, and then the matrix is not unitary. Such a level does not contribute if the levels are used.
        """
        one = np.eye(len(smatrix))
        matrices = np.moveaxis(smatrix, -1, 0) + one
        errors = abs(matrices @ matrices.conj().swapaxes(1, 2) - one)
        return errors.max(initial=0) < self.funcp.landauer_buttiker.max_unitary_error

    def green_function(self, energy):
        """
        Retarded Green's function of the quantum dot.

        It diverges at the energies of the levels, which are decoupled from all the leads.

        Parameters
        ----------
        energy : float or ndarray
            Energies.

        Returns
        -------
        ndarray
            Array with the shape energy.shape + (nsingle, nsingle).
        """
        self.generate_heff()
        energy = np.asarray(energy, dtype=doublenp)[..., None, None]
        green = np.linalg.inv(energy * np.eye(self.nstates) - self.heff)
        return green[..., : self.si.nsingle, : self.si.nsingle]

    # endregion Energy-resolved functions

    # region Exceptional points

    # Close to an exceptional point the eigenvectors of heff are almost linearly dependent, and would give large
    # rounding errors. So these methods use functions of the matrix heff instead of its levels

    def generate_schur_form(self):
        """Generates the upper triangular matrix of heff for the states, which are coupled to the leads."""
        # The decoupled levels are orthogonal to all the other levels,
        # so the Schur form, where they are the last ones, splits them off
        properties = self.funcp.landauer_buttiker
        min_width = properties.min_relative_width_schur * linalg.norm(self.heff)
        heff, vecs, ncoupled = linalg.schur(self.heff, output='complex', sort=lambda val: val.imag < -min_width)
        self.ndecoupled = len(heff) - ncoupled
        self.schur_heff = heff[:ncoupled, :ncoupled]
        self.schur_vecs = vecs[:, :ncoupled]
        self.schur_amp_out = self.tleads_mtr.conj() @ self.schur_vecs

    def solve_exceptional(self):
        """Calculates the currents and the single-particle density matrix."""
        results = self.make_solution_exceptional(self.leads.mulst, self.leads.tlst)
        self.current[:], self.energy_current[:], self.dm_single[:] = results
        self.heat_current[:] = self.energy_current - self.leads.mulst * self.current
        self.success = True

    def make_solution_exceptional(self, mulst, tlst):
        """Makes the currents, the energy currents, and the density matrix for one set of the lead parameters."""
        heff, vecs, amp_out = self.schur_heff, self.schur_vecs[: self.si.nsingle], self.schur_amp_out
        amp_in = amp_out.conj().T
        lead_vecs = np.zeros(amp_in.shape, dtype=complexnp)
        for l, (mu, T) in enumerate(zip(mulst, tlst)):
            lead_vecs[:, l] = self.make_leadfct_exceptional(heff, mu, T) @ amp_in[:, l]
        # The same equation as in solve_kern()
        rhs = lead_vecs @ amp_out
        rhs -= rhs.conj().T
        dm = linalg.solve_sylvester(heff, -heff.conj().T, rhs)

        out_vecs, out_energy = amp_out @ lead_vecs, amp_out @ heff
        current = -2 * np.diagonal(out_vecs).imag
        current -= 2 * pi * np.diagonal(amp_out @ dm @ amp_in).real
        energy_current = -2 * np.diagonal(out_energy @ lead_vecs).imag
        energy_current -= 2 * pi * np.diagonal(out_energy @ dm @ amp_in).real
        energy_current -= 2 * pi * np.diagonal(amp_out @ amp_in @ out_vecs.conj().T).real
        if self.lead_bonds is not None:
            # The currents between the lead levels and the quantum dot are more accurate, see generate_bonds()
            leads = self.lead_bonds.leads
            amp_levels, amp_dot = self.make_bond_amplitudes(self.schur_vecs)
            energy_dm = heff @ dm + amp_in @ lead_vecs.conj().T
            current[leads] = 2 * np.diagonal(amp_levels @ dm @ amp_dot.conj().T).imag
            energy_current[leads] = 2 * np.diagonal(amp_levels @ energy_dm @ amp_dot.conj().T).imag
        return current, energy_current, vecs @ dm @ vecs.conj().T

    def make_leadfct_exceptional(self, heff, mu, T):
        """Makes the function func_landauer_buttiker() of the upper triangular matrix heff."""
        one = np.eye(len(heff))
        arg, fct = 1j * (heff - mu * one), 2 * pi * T
        if np.all(abs(np.diagonal(arg)) > 1e8 * fct):
            return linalg.logm(arg) - 0.5j * pi * one
        return digamma_mtr(0.5 * one + arg / fct) + (np.log(fct) - 0.5j * pi) * one

    # endregion Exceptional points
