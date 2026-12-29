"""
Module for the leads with an energy dependent density of states.

Such a lead gives the same results as a lead with infinite bandwidth, which is coupled to the
quantum dot through a few additional levels. Without interaction, these lead levels are exact for
a Lorentzian density of states, and a very good approximation for a sharp band or a smooth function.

For the integration over the energy, the Green's functions of the leads are given without this approximation.
"""

from functools import cache

import numpy as np

from .wrappers.mytypes import complexnp
from .wrappers.mytypes import doublenp
from .wrappers.mytypes import longnp

from .rationalfit import RationalFit

# Positive zeros and the poles with a positive real part of the electronic filter, which replaces the sharp band from
# -1 to 1. It is scipy.signal.ellip(15, 1e-5, 60, 1, analog=True, output='zpk') with i*s as the energy, scaled so that
# the integral of the density of states is 2. The numbers are given here, because importing scipy.signal is slow
BAND_ZEROS = np.array([
    1.0298560446910974, 1.0434158091768082, 1.0775904152362938, 1.1515820061732227,
    1.3144587888405912, 1.7167646680833264, 3.110689721544206,
])  # fmt: skip
BAND_POLES = np.array([
    0.563846483617248 - 0.7840479336073325j, 0.8530287158680911 - 0.4814816166735699j,
    0.954251021083463 - 0.26145777571100237j, 0.9856888369033713 - 0.13572459226492742j,
    0.9955519490838317 - 0.06821865200085471j, 0.9988120468049119 - 0.031458655676821844j,
    0.9998445080161344 - 0.009093060869408021j,
])  # fmt: skip
# The pole with a zero real part
BAND_CENTRAL_POLE = -0.957729817164815j


class LeadLevels:
    """
    Levels between the quantum dot and a lead with infinite bandwidth.

    Attributes
    ----------
    hsingle : ndarray
        nlevels by nlevels array with the Hamiltonian of the levels. An electron hops from the level i to j with
        the amplitude hsingle[i, j].
    hopping : ndarray
        Array with nlevels entries. An electron hops from the level i to the single-particle state j of the
        quantum dot with the amplitude hopping[i]*tleads[lead, j].
    tleads : ndarray
        Array with nlevels entries containing the tunneling amplitudes from the lead to the levels.
    """

    def __init__(self, hsingle, hopping, tleads):
        self.hsingle = np.asarray(hsingle, dtype=complexnp)
        self.hopping = np.asarray(hopping, dtype=complexnp)
        self.tleads = np.asarray(tleads, dtype=complexnp)

    @classmethod
    def from_poles(cls, poles, energies, amplitudes):
        """
        Makes the levels, for which the density of states is |B(E)|**2, where B(E) is a sum of simple poles.

        Parameters
        ----------
        poles : ndarray
            Energies of the poles with a negative imaginary part.
        energies, amplitudes : ndarray
            Real energies and the values of B(E) there. The number of them has to be at least the number of the poles.
        """
        # The effective Hamiltonian of the levels coupled to the lead is a triangular matrix, and its eigenvalues
        # are the poles
        tleads = np.sqrt(-poles.imag / np.pi)
        lower = np.tril(-1j * np.pi * np.outer(tleads, tleads), -1)
        hamiltonian = np.diag(poles.real) + lower + lower.conj().T
        levels = cls(hamiltonian.T, np.zeros(len(poles)), tleads)
        levels.hopping = np.linalg.lstsq(levels.make_states(energies), amplitudes, rcond=None)[0]
        return levels

    def make_states(self, energies):
        """Makes the amplitudes from the lead to the levels. The first index is the energy."""
        heff = self.hsingle.T - 1j * np.pi * np.outer(self.tleads, self.tleads.conj())
        matrices = np.asarray(energies)[:, None, None] * np.eye(len(self.tleads)) - heff
        return np.linalg.solve(matrices, self.tleads[:, None])[:, :, 0]

    def make_density(self, energies):
        """Makes the density of states for an array of energies."""
        return abs(self.make_states(energies) @ self.hopping) ** 2

    def scale(self, factor):
        """Makes the levels, for which the energies of the density of states are multiplied by the factor."""
        return LeadLevels(factor * self.hsingle, np.sqrt(factor) * self.hopping, np.sqrt(factor) * self.tleads)


class InfiniteBand:
    """Density of states of a lead, which is one for all energies."""

    dmin, dmax = -np.inf, np.inf
    break_points = ()

    def make_green(self, energies):
        """Makes the Green's function of the lead, see make_band_green()."""
        return np.full(energies.shape, -1j * np.pi)


class Lorentzian:
    """
    Lorentzian density of states of a lead, width**2/((E-center)**2 + width**2).

    It multiplies the tunneling rates, so tleads are the amplitudes at the energy center.

    Attributes
    ----------
    center : float
        Energy of the maximum, where the density of states is one.
    width : float
        Half width at half maximum.
    break_points : tuple
        Energies, close to which the Green's function changes fast.
    """

    dmin, dmax = -np.inf, np.inf

    def __init__(self, center, width):
        if not (np.isfinite(center) and np.isfinite(width) and width > 0):
            raise ValueError(f'Lorentzian needs a finite center and a positive width, not {center} and {width}')
        self.center = center
        self.width = width
        self.break_points = (center,)

    def __repr__(self):
        return f'Lorentzian(center={self.center}, width={self.width})'

    def make_levels(self):
        """Makes the level, which gives this density of states."""
        return LeadLevels([[self.center]], [np.sqrt(np.pi * self.width)], [np.sqrt(self.width / np.pi)])

    def make_green(self, energies):
        """Makes the Green's function of the lead, see make_band_green()."""
        return np.pi * self.width / (energies - self.center + 1j * self.width)


def check_band_edges(dmin, dmax):
    """Raises an error if there is no band between dmin and dmax."""
    if not (np.isfinite(dmin) and np.isfinite(dmax) and dmin < dmax):
        raise ValueError(f'The band edges have to be finite, and the first one has to be lower: {dmin} and {dmax}')


def make_band_green(dmin, dmax, energies):
    """
    Makes the Green's function of a lead, which has the density of states one between dmin and dmax.

    The self-energy of the quantum dot is this function multiplied by the tunneling amplitudes. It is the integral of
    the density of states divided by energies-x+i0 over x, so the imaginary part is -pi times the density of states.
    """
    # The function diverges at the edges. There the smallest positive number gives a finite value
    tiny = np.finfo(float).tiny
    green = np.log(np.maximum(abs(energies - dmin), tiny)) - np.log(np.maximum(abs(energies - dmax), tiny))
    return green - 1j * np.pi * ((energies > dmin) & (energies < dmax))


class SharpBand:
    """
    Density of states of a lead, which is one between the energies dmin and dmax, and zero for the other energies.

    The lead levels make the edges smooth, over about 3 % of the half of the bandwidth. The integral of the density
    of states is not changed, so the relative error of the currents is only about 1e-5. It is larger if
    the energies close to the edges contribute to the currents, for example 1e-3 for dmax = -dmin = 3*T.

    Attributes
    ----------
    dmin, dmax : float
        Energies of the band edges.
    break_points : tuple
        Energies, close to which the Green's function changes fast.
    """

    def __init__(self, dmin, dmax):
        check_band_edges(dmin, dmax)
        self.dmin = dmin
        self.dmax = dmax
        self.break_points = (dmin, dmax)

    def __repr__(self):
        return f'SharpBand(dmin={self.dmin}, dmax={self.dmax})'

    def make_levels(self):
        """Makes the levels, which give approximately this density of states."""
        center, scale = (self.dmax + self.dmin) / 2, (self.dmax - self.dmin) / 2
        levels = make_unit_band_levels().scale(scale)
        levels.hsingle += center * np.eye(len(levels.tleads))
        return levels

    def make_green(self, energies):
        """Makes the Green's function of the lead for the exact density of states, see make_band_green()."""
        return make_band_green(self.dmin, self.dmax, energies)


@cache
def make_band_nodes(nintervals, nnodes):
    """
    Makes the nodes and weights for the integral over a band from 0 to 1.

    The nodes are dense close to the edges, where the function can be proportional to the square root of the energy.

    Parameters
    ----------
    nintervals, nnodes : int
        Numbers of the intervals and of the nodes in each interval.

    Returns
    -------
    nodes, weights : ndarray
        Arrays with nintervals*nnodes entries.
    """
    nodes, weights = np.polynomial.legendre.leggauss(nnodes)
    nodes, weights = (nodes + 1) / 2, weights / 2
    starts = np.arange(nintervals)[:, None]
    angles = np.pi * ((starts + nodes) / nintervals).ravel()
    weights = np.tile(weights / nintervals, nintervals)
    return (1 - np.cos(angles)) / 2, np.pi / 2 * np.sin(angles) * weights


@cache
def make_unit_band_levels():
    """Makes LeadLevels for the sharp band from -1 to 1."""
    zeros = np.concatenate([-BAND_ZEROS[::-1], BAND_ZEROS])
    poles = np.concatenate([-BAND_POLES[::-1].conj(), [BAND_CENTRAL_POLE], BAND_POLES])
    # A function with these poles is determined by its values at the same number of energies
    energies = poles.real[:, None]
    amplitudes = np.prod((energies - zeros) / abs(zeros), axis=1) / np.prod((energies - poles) / abs(poles), axis=1)
    return LeadLevels.from_poles(poles, poles.real, amplitudes)


class FittedDensityProperties:
    """
    Class containing the parameters for the fit and for the Green's function of FittedDensity.

    They are used when FittedDensity is made, so they are not a part of FunctionProperties. For example, use
    FittedDensity(function, dmin, dmax, properties=FittedDensityProperties(max_fit_error=0.01)).

    Attributes
    ----------
    max_fit_error : float
        A warning is shown if the error of the fit relative to the maximum of the function is larger than this value.
    ncheck_energies : int
        Number of the energies, where this error is calculated.
    nfit_energies : int
        Number of the energies for the fit. Half of them are between dmin and dmax.
    min_relative_value : float
        The logarithm of the function is needed, so smaller values relative to the maximum are replaced by this value.
    ncoefficients : int
        Size of the matrix with the coefficients of a power series, which gives the first poles. It can be at most a
        quarter of nfit_energies.
    min_relative_singular_value : float
        A singular value of this matrix, which is smaller relative to the largest one, does not need its own pole.
        With more poles some of them become almost equal.
    max_fit_evaluations : int
        Number of the evaluations in the last fit. More of them give only a slightly smaller error.
    nband_intervals, nband_nodes : int
        Numbers of the intervals and of the energies in each interval for the integral over the energies
        between dmin and dmax, which gives the Green's function of the lead.
    """

    def __init__(
        self,
        max_fit_error=0.05,
        ncheck_energies=5001,
        nfit_energies=1024,
        min_relative_value=1e-8,
        ncoefficients=200,
        min_relative_singular_value=5e-5,
        max_fit_evaluations=50,
        nband_intervals=128,
        nband_nodes=8,
    ):
        if 4 * ncoefficients > nfit_energies:
            raise ValueError(f'ncoefficients={ncoefficients} is more than a quarter of nfit_energies={nfit_energies}')
        self.max_fit_error = max_fit_error
        self.ncheck_energies = ncheck_energies
        self.nfit_energies = nfit_energies
        self.min_relative_value = min_relative_value
        self.ncoefficients = ncoefficients
        self.min_relative_singular_value = min_relative_singular_value
        self.max_fit_evaluations = max_fit_evaluations
        self.nband_intervals = nband_intervals
        self.nband_nodes = nband_nodes


class FittedDensity:
    """
    Density of states of a lead, which is given by any function of energy.

    The function is fitted once, when the object is made. The error is small for a smooth function, which is zero
    at dmin and dmax. An edge or a kink gives an error close to it. For a constant density of states, use dband.

    Attributes
    ----------
    function : callable
        Gives the density of states for one energy.
    dmin, dmax : float
        The density of states is zero below dmin and above dmax.
    break_points : tuple
        Energies, close to which the Green's function changes fast.
    properties : FittedDensityProperties
        Parameters for the fit and for the Green's function.
    levels : LeadLevels
        The levels, which give approximately this density of states. For example, levels.make_density(energies)
        can be plotted together with the function.
    nlevels : int
        Number of the levels.
    max_error : float
        The largest difference between the function and the density of states of the levels.
    band_energies, band_weights, band_values : ndarray
        Energies between dmin and dmax, their weights in an integral, and the values of the function there.
        They are used by make_green().
    """

    def __init__(self, function, dmin, dmax, nlevels=15, properties=None):
        """
        Initialization of the FittedDensity class.

        Parameters
        ----------
        function : callable
            Gives the density of states for one energy. It multiplies the tunneling rates.
        dmin, dmax : float
            The function is used only between these energies. Its peaks and steps have to be wider than about
            1/100 of this range.
        nlevels : int
            Largest number of the levels. Fewer of them are used if they give an error of about 3e-5.
        properties : FittedDensityProperties
            Parameters for the fit and for the Green's function. They are needed only for a function, which is
            not fitted well.
        """
        check_band_edges(dmin, dmax)
        if nlevels < 1:
            raise ValueError(f'The number of levels has to be positive, not {nlevels}')
        self.function = function
        self.dmin = dmin
        self.dmax = dmax
        self.break_points = (dmin, dmax)
        self.properties = properties or FittedDensityProperties()
        fit = RationalFit(function, dmin, dmax, nlevels, self.properties)
        self.levels = LeadLevels.from_poles(fit.poles, fit.energies, fit.amplitudes)
        self.nlevels = len(fit.poles)
        self.max_error = self.check_error()
        nodes, weights = make_band_nodes(self.properties.nband_intervals, self.properties.nband_nodes)
        self.band_energies = dmin + (dmax - dmin) * nodes
        self.band_weights = (dmax - dmin) * weights
        self.band_values = self.make_values(self.band_energies)

    def __repr__(self):
        return f'FittedDensity(dmin={self.dmin}, dmax={self.dmax}, nlevels={self.nlevels})'

    def check_error(self):
        """Gives the largest error of the fit, and prints a warning if it is large."""
        # There are more energies than in the fit, so that the errors between them are also found
        margin = (self.dmax - self.dmin) / 4
        energies = np.linspace(self.dmin - margin, self.dmax + margin, self.properties.ncheck_energies)
        values = RationalFit.make_values(self.function, self.dmin, self.dmax, energies)
        errors = abs(self.levels.make_density(energies) - values)
        ind = errors.argmax()
        if errors[ind] > self.properties.max_fit_error * values.max():
            print(
                f'WARNING: The fitted density of states has an error of {errors[ind]:.2g} at the energy '
                f'{energies[ind]:.6g}, and the largest value is {values.max():.2g}. '
                'The results are not reliable, if the energies close to it are important.'
            )
        return errors[ind]

    def make_levels(self):
        """Gives the levels, which are the same for each call."""
        return self.levels

    def make_green(self, energies):
        """Makes the Green's function of the lead for the function, and not for the fit, see make_band_green()."""
        egrid = energies.ravel()
        # Subtracting the value at the same energy removes the singularity of the integral
        nearest = np.clip(egrid, self.dmin, self.dmax)
        densities = self.make_values(nearest)
        differences = self.band_values - densities[:, None]
        integrals = differences / (egrid[:, None] - self.band_energies) @ self.band_weights
        band = make_band_green(self.dmin, self.dmax, egrid)
        return (integrals + densities * band).reshape(energies.shape)

    def make_values(self, energies):
        """Makes the values of the function for the energies between dmin and dmax."""
        return np.array([self.function(energy) for energy in energies], dtype=doublenp)


class LeadBonds:
    """
    The hoppings between the lead levels and the quantum dot, which are used to calculate the currents.

    Attributes
    ----------
    leads : ndarray
        Array with nbonds entries containing the leads, which have lead levels.
    hopping : ndarray
        nbonds by nstates array with LeadLevels.hopping for the lead levels, and zero for the other states.
    tleads : ndarray
        nbonds by nstates array with the tunneling amplitudes of the quantum dot, and zero for the lead levels.
    """

    def __init__(self, leads, nstates):
        self.leads = np.array(leads, dtype=longnp)
        self.hopping = np.zeros((len(leads), nstates), dtype=complexnp)
        self.tleads = np.zeros((len(leads), nstates), dtype=complexnp)


def add_lead_levels(hsingle, tleads, lead_levels):
    """
    Adds the lead levels to the single-particle states of the quantum dot.

    Parameters
    ----------
    hsingle : ndarray
        nsingle by nsingle array with the single-particle Hamiltonian.
    tleads : ndarray
        nleads by nsingle array with the single-particle tunneling amplitudes.
    lead_levels : dict
        lead_levels[lead] is LeadLevels. The other leads stay coupled to the quantum dot directly.

    Returns
    -------
    hsingle_all, tleads_all : ndarray
        The arrays for the states of the quantum dot, which are the first ones, and for the lead levels.
    bonds : LeadBonds
        The hoppings between the lead levels and the quantum dot.
    """
    nleads, nsingle = tleads.shape
    ntotal = nsingle + sum(len(levels.tleads) for levels in lead_levels.values())
    hsingle_all = np.zeros((ntotal, ntotal), dtype=complexnp)
    tleads_all = np.zeros((nleads, ntotal), dtype=complexnp)
    bonds = LeadBonds(list(lead_levels), ntotal)
    hsingle_all[:nsingle, :nsingle] = hsingle
    tleads_all[:, :nsingle] = tleads

    start = nsingle
    for i, (lead, levels) in enumerate(lead_levels.items()):
        stop = start + len(levels.tleads)
        bonds.hopping[i, start:stop] = levels.hopping
        bonds.tleads[i, :nsingle] = tleads[lead]
        hopping = np.outer(levels.hopping, tleads[lead])
        hsingle_all[start:stop, start:stop] = levels.hsingle
        hsingle_all[start:stop, :nsingle] = hopping
        hsingle_all[:nsingle, start:stop] = hopping.conj().T
        tleads_all[lead, :nsingle] = 0
        tleads_all[lead, start:stop] = levels.tleads
        start = stop
    return hsingle_all, tleads_all, bonds
