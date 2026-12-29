"""
Module containing the Landauer-Buttiker approach with numerical integration over the energy.

It gives the same results as the module landauer_buttiker.py, but does not use its lead levels and digamma functions.
The Green's function of the quantum dot is calculated for many real energies with the self-energy

    Sigma(E) = sum_l g_l(E) * t_l * t_l^dagger,

where g_l(E) is the Green's function of the lead l, and t_l contains its tunneling amplitudes.
"""

import numpy as np
from numpy import pi
from scipy.special import expit

from ...wrappers.mytypes import doublenp

from ...leaddos import InfiniteBand
from ...quadrature import AdaptiveIntegral
from ...quadrature import EnergyParts

from ..noninteracting import ApproachNonInteracting
from ..sweep import SweepPoints
from ..sweep import SweepResults


def abs2(values):
    """Makes the squares of the absolute values without the slow square root of abs()."""
    return values.real**2 + values.imag**2


# ---------------------------------------------------------------------------------------------------
# Landauer-Buttiker approach with numerical integration
# ---------------------------------------------------------------------------------------------------
class ApproachLandauerButtikerIntegral(ApproachNonInteracting):
    """
    Exact stationary transport without interaction, where the integrals over the energy are calculated numerically.

    It is made for comparisons with ApproachLandauerButtiker. It is slower for most systems, but faster for many leads
    with a finite bandwidth. The exact densities of states of the leads are used, also for SharpBand and FittedDensity.

    The arrays are in the basis of the eigenstates of hsingle, because this gives smaller rounding errors for
    narrow levels.

    Attributes
    ----------
    vals : array
        Energies of the nsingle eigenstates of hsingle.
    vecs : array
        nsingle by nsingle array, where the columns are the eigenstates.
    amp_in : array
        nsingle by nleads array containing the tunneling amplitudes from the leads to the eigenstates.
    rates : array
        nleads by nsingle**2 array, where a row contains the matrix t_l * t_l^dagger.
    bands : list
        Densities of states of all leads.
    level_energies : array
        Energies of the levels of the quantum dot coupled to the leads. The integrated functions have peaks there.
        Levels, which are decoupled or outside the bandwidths of all leads, are not included. In dm_single they are
        empty.
    integral : AdaptiveIntegral
        The integral of the last solution. For example, integral.nenergies is the number of the energies.
    """

    kerntype = 'pyLandauerButtikerIntegral'

    def restart(self):
        ApproachNonInteracting.restart(self)
        self.vals, self.vecs = None, None
        self.amp_in, self.rates = None, None
        self.bands = []
        self.level_energies = None
        self.integral = None

    # region Solution

    def solve(self, qdq=True, rotateq=True, masterq=True, currentq=True, *args, **kwargs):
        """
        Calculates the currents and the single-particle density matrix.

        Parameters
        ----------
        qdq : bool
            Find the energies of the levels of the quantum dot coupled to the leads.
        rotateq : bool
            Not used, because the tunneling amplitudes are already included for qdq=True.
        masterq : bool
            Calculate the integrals over the energy.
        currentq : bool
            Save the currents.
        """
        if qdq:
            self.generate_matrices()
            self.generate_level_energies()
        if masterq:
            self.check_temperatures(self.leads.tlst)
            self.prepare_kern()
            current, energy_current, self.dm_single[:] = self.integrate(self.leads.mulst, self.leads.tlst)
            self.success = self.integral.is_accurate
            if currentq:
                self.current[:], self.energy_current[:] = current, energy_current
                self.heat_current[:] = energy_current - self.leads.mulst * current
            if len(self.level_energies) < self.si.nsingle:
                self.print_decoupled_warning()

    def generate_matrices(self, gate=0.0):
        """Generates the arrays for the Green's function. See make_dot_matrices() for gate."""
        self.check_parameters()
        hsingle, tleads = self.make_dot_matrices(gate)
        self.check_matrices(hsingle, tleads)
        # In QmeQ an electron hops from the state i to the state j with the amplitude hsingle[i, j]
        self.vals, self.vecs = np.linalg.eigh(hsingle.T)
        self.amp_in = self.vecs.conj().T @ tleads.T
        rates = np.einsum('il,jl->lij', self.amp_in, self.amp_in.conj())
        self.rates = rates.reshape(self.si.nleads, self.si.nsingle**2)
        self.lead_dos, infinite_band = self.make_lead_dos(), InfiniteBand()
        self.bands = [self.lead_dos.get(lead, infinite_band) for lead in range(self.si.nleads)]

    def generate_level_energies(self):
        """
        Generates the energies of the levels, which are coupled to the leads.

        Such an energy E is equal to the real part of an eigenvalue of the effective Hamiltonian hsingle+Sigma(E).
        When the eigenvalues are sorted, their real parts are continuous functions of E, so there is an energy for
        each of them.
        """
        ind, properties = np.arange(self.si.nsingle), self.funcp.landauer_buttiker_integral
        min_change = properties.min_relative_level_change * abs(self.vals).max()
        min_width = properties.min_relative_width * abs(self.rates).sum()
        energies = self.vals
        for _ in range(properties.max_level_steps):
            lead_green = self.make_lead_green(energies)
            levels, vecs = np.linalg.eig(np.diag(self.vals) + self.make_self_energy(lead_green))
            order = levels.real.argsort(axis=1)
            level_ind = order[ind, ind]
            last_energies, energies = energies, levels.real[ind, level_ind]
            # The amplitudes give more accurate widths of narrow levels than the imaginary parts of the eigenvalues
            amp_out = vecs[ind, :, level_ind] @ self.amp_in.conj()
            widths = -2 * np.sum(lead_green.imag.T * abs(amp_out) ** 2, axis=1)
            max_changes = np.maximum(0.1 * widths, min_change)
            if np.all(abs(energies - last_energies) <= max_changes):
                break
        self.level_energies = energies[widths > min_width]

    def make_lead_green(self, energies):
        """Makes the Green's functions of the leads. The first index is the lead."""
        return np.array([band.make_green(energies) for band in self.bands])

    def make_self_energy(self, lead_green):
        """Makes the matrix Sigma for each energy, which is the first index."""
        self_energy = lead_green.T @ self.rates
        return self_energy.reshape(-1, *self.vecs.shape)

    def integrate(self, mulst, tlst):
        """
        Calculates the integrals over the energy.

        Parameters
        ----------
        mulst, tlst : ndarray
            Chemical potentials and temperatures of the leads.

        Returns
        -------
        current, energy_current : ndarray
            Arrays with nleads entries.
        dm_single : ndarray
            nsingle by nsingle array.
        """
        nleads, nsingle, quadrature = self.si.nleads, self.si.nsingle, self.funcp.quadrature
        max_elements = self.funcp.landauer_buttiker_integral.max_array_elements
        max_nintervals = max(1, max_elements // (quadrature.nnodes * (nsingle**2 + nleads**2)))

        def function(nodes):
            return self.make_interval_integrals(nodes, mulst, tlst)

        parts = self.make_energy_parts(mulst, tlst)
        self.integral = AdaptiveIntegral(function, parts, quadrature, max_nintervals)
        if not self.integral.is_accurate:
            self.print_accuracy_warning()
        values = np.zeros(2 * nleads + nsingle**2, dtype=complex)
        values += self.integral.values
        current, energy_current, dm_single = np.split(values, [nleads, 2 * nleads])
        dm_single = dm_single.reshape(nsingle, nsingle)
        return current.real, energy_current.real, self.vecs @ dm_single @ self.vecs.conj().T

    def make_energy_parts(self, mulst, tlst):
        """Makes the parts of the range of the energies, where at least one lead has a density of states."""
        dmin, dmax = np.array([(band.dmin, band.dmax) for band in self.bands]).T
        max_occupied = mulst + self.funcp.landauer_buttiker_integral.max_fermi_argument * tlst
        lower, upper = dmin.min(), min(dmax.max(), max_occupied.max())
        points = [upper, *mulst, *self.level_energies]
        for band in self.bands:
            points.extend(band.break_points)
        points = np.unique(points)
        points = points[(points >= lower) & (points <= upper)]
        infinite_size = None
        if lower == -np.inf:
            energies = np.concatenate([points, self.vals])
            infinite_size = np.ptp(energies) + abs(self.rates).sum()
        parts = EnergyParts(points, infinite_size)
        centers = parts.anchors + parts.sizes / 2
        is_inside = (dmin[:, None] < centers) & (centers < dmax[:, None])
        parts.select(is_inside.any(axis=0))
        return parts

    def make_interval_integrals(self, nodes, mulst, tlst):
        """
        Makes the integrals over several intervals of the energy.

        Parameters
        ----------
        nodes : EnergyNodes
            Energies and weights.
        mulst, tlst : ndarray
            Chemical potentials and temperatures of the leads.

        Returns
        -------
        values : ndarray
            nintervals by 2*nleads+nsingle**2 array with the currents, energy currents, and the density matrix
            for the eigenstates of hsingle.
        errors, sizes : ndarray
            nintervals by 3 arrays for the currents, energy currents, and occupations.
        """
        energies = nodes.anchors + nodes.distances
        densities, inv_green = self.make_inv_green(nodes.anchors, nodes.distances)
        amplitudes = self.make_amplitudes(inv_green)
        fermi = self.make_fermi(nodes, mulst, tlst)
        occupied = densities * fermi

        flows = self.make_flows(densities, fermi, amplitudes)
        spectrum = flows.sum(axis=2)
        spectrum_size = abs(flows).sum(axis=(1, 2))
        # Occupations of the states by the electrons from all leads
        occupations = np.sum(abs2(amplitudes) * occupied[:, None], axis=2)

        # The integrated functions, and their sizes without cancellation
        egrid = energies.ravel()
        functions = [
            (spectrum, spectrum_size),
            (egrid[:, None] * spectrum, abs(egrid) * spectrum_size),
            (occupations, occupations.sum(axis=1)),
        ]
        integrals, errors, sizes = [], [], []
        for function, size in functions:
            function = function.reshape(*energies.shape, -1)
            integrals.append(np.einsum('ij,ijk->ik', nodes.weights, function))
            error = np.einsum('ij,ijk->ik', nodes.error_weights, function)
            errors.append(abs(error).max(axis=1))
            sizes.append(np.sum(nodes.weights * size.reshape(energies.shape), axis=1))
        current, energy_current, _ = integrals
        dm_single = self.make_interval_dm(nodes.weights, amplitudes, occupied)
        values = np.hstack([current, energy_current, dm_single])
        return values, np.stack(errors, axis=1), np.stack(sizes, axis=1)

    def make_inv_green(self, anchors, distances):
        """
        Makes the inverse of the Green's function of the quantum dot for the eigenstates of hsingle.

        Parameters
        ----------
        anchors, distances : ndarray
            The energies are their sums.

        Returns
        -------
        densities : ndarray
            nenergies by nleads array with the densities of states of the leads.
        inv_green : ndarray
            nenergies by nsingle by nsingle array.
        """
        lead_green = self.make_lead_green((anchors + distances).ravel())
        inv_green = -self.make_self_energy(lead_green)
        ind = np.arange(self.si.nsingle)
        differences = (anchors[..., None] - self.vals) + distances[..., None]
        inv_green[:, ind, ind] += differences.reshape(-1, self.si.nsingle)
        return -lead_green.imag.T / pi, inv_green

    def make_amplitudes(self, inv_green):
        """
        Makes the amplitudes G(E)*t_l of the Green's function multiplied by the tunneling amplitudes.

        The result is a nenergies by nsingle by nleads array.
        """
        amp_in = np.broadcast_to(self.amp_in, (len(inv_green), *self.amp_in.shape))
        try:
            return np.linalg.solve(inv_green, amp_in)
        except np.linalg.LinAlgError:
            return self.make_amplitudes_singular(inv_green)

    def make_amplitudes_singular(self, inv_green):
        """
        The same as make_amplitudes() for the energies of the levels, which are decoupled from the leads.

        Such a level does not contribute, and the pseudoinverse matrix does not include it.
        """
        return np.linalg.pinv(inv_green) @ self.amp_in

    @staticmethod
    def make_fermi(nodes, mulst, tlst):
        """Makes the nenergies by nleads array with the Fermi functions."""
        differences = (mulst - nodes.anchors)[:, None] - nodes.distances[:, :, None]
        # The smallest positive number gives a step for zero temperature
        with np.errstate(over='ignore'):
            args = differences / np.maximum(tlst, np.finfo(float).tiny)
        return expit(args).reshape(-1, len(mulst))

    def make_flows(self, densities, fermi, amplitudes):
        """
        Makes the particle currents for each energy, where flows[:, l, lp] is the current from the lead l to lp.

        The parameters are the results of make_inv_green(), make_fermi(), and make_amplitudes().
        """
        scattering = self.amp_in.conj().T @ amplitudes
        flows = 2 * pi * abs2(scattering)
        flows *= densities[:, :, None] * densities[:, None]
        flows *= fermi[:, :, None] - fermi[:, None]
        return flows

    def make_interval_dm(self, weights, amplitudes, occupied):
        """
        Makes the integrals of the density matrix.

        Parameters
        ----------
        weights : ndarray
            nintervals by nnodes array.
        amplitudes, occupied : ndarray
            Results of make_amplitudes(), and the densities of states multiplied by the Fermi functions.

        Returns
        -------
        ndarray
            nintervals by nsingle**2 array.
        """
        (nintervals, nnodes), nsingle = weights.shape, self.si.nsingle
        # The sum over the energies and leads is one matrix multiplication for each interval
        amplitudes = amplitudes.reshape(nintervals, nnodes, nsingle, -1).swapaxes(1, 2)
        factors = weights[:, :, None] * occupied.reshape(nintervals, nnodes, -1)
        weighted = amplitudes * factors[:, None]
        shape = (nintervals, nsingle, -1)
        dm_single = weighted.reshape(shape) @ amplitudes.conj().reshape(shape).swapaxes(1, 2)
        return dm_single.reshape(nintervals, nsingle**2)

    def print_accuracy_warning(self):
        self.funcp.print_warning(
            3,
            f'WARNING: The integrals over the energy have a relative error of {self.integral.errors.max():.1g} '
            f'with {self.integral.nenergies} energies, so the results are not reliable. '
            'This warning will not be shown again.',
        )

    # endregion Solution

    # region Sweep

    def sweep(self, mulst=None, tlst=None, gate=None, qdq=True, rotateq=True, **options):
        """
        Calculates the currents for all points, see BuilderBase.sweep().

        The arguments after gate are not used. The energies of the levels are found once for each gate voltage.
        """
        points = SweepPoints(self.leads, mulst, tlst, gate)
        self.check_temperatures(points.tlst)
        current, energy_current = np.zeros((2, self.si.nleads, points.size), dtype=doublenp)
        success = np.zeros(points.size, dtype=bool)
        for value in np.unique(points.gate):
            self.generate_matrices(value)
            self.generate_level_energies()
            for i in np.flatnonzero(points.gate == value):
                current[:, i], energy_current[:, i], _ = self.integrate(points.mulst[:, i], points.tlst[:, i])
                success[i] = self.integral.is_accurate
        # Restore the levels without the shift
        self.generate_matrices()
        self.generate_level_energies()
        heat_current = energy_current - points.mulst * current
        return SweepResults(points.shape, current, energy_current, heat_current, success)

    # endregion Sweep

    # region Energy-resolved functions

    def transmission(self, energy):
        """Transmission probabilities between the leads, see ApproachLandauerButtiker.transmission()."""
        self.generate_matrices()
        energy = np.asarray(energy, dtype=doublenp)
        egrid = energy.reshape(-1, 1)
        densities, inv_green = self.make_inv_green(egrid, np.zeros(egrid.shape))
        amplitudes = self.make_amplitudes(inv_green)
        smatrix = self.make_smatrix(densities, amplitudes)
        if not self.is_unitary(smatrix):
            amplitudes = self.make_amplitudes_singular(inv_green)
            smatrix = self.make_smatrix(densities, amplitudes)
        lead = np.arange(self.si.nleads)
        smatrix[lead, lead] += 1
        return abs2(smatrix).reshape(smatrix.shape[:2] + energy.shape)

    def make_smatrix(self, densities, amplitudes):
        """
        Makes the nleads by nleads by nenergies scattering matrix. The identity matrix is not included.

        The parameters are the results of make_inv_green() and make_amplitudes().
        """
        factors = np.sqrt(densities)
        scattering = self.amp_in.conj().T @ amplitudes
        smatrix = -2j * pi * factors[:, :, None] * scattering * factors[:, None]
        return np.moveaxis(smatrix, 0, -1)

    def green_function(self, energy):
        """Retarded Green's function of the quantum dot, see ApproachLandauerButtiker.green_function()."""
        self.generate_matrices()
        energy = np.asarray(energy, dtype=doublenp)
        egrid = energy.reshape(-1, 1)
        _, inv_green = self.make_inv_green(egrid, np.zeros(egrid.shape))
        green = self.vecs @ np.linalg.inv(inv_green) @ self.vecs.conj().T
        return green.reshape(energy.shape + self.vecs.shape)

    # endregion Energy-resolved functions
