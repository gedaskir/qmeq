"""
Module for the leads with an energy dependent density of states.

Such a lead gives the same results as a lead with infinite bandwidth, which is coupled to the
quantum dot through a few additional levels. Without interaction, these lead levels are exact for
a Lorentzian density of states, and a very good approximation for a sharp band.
"""

from functools import cache

import numpy as np

from .wrappers.mytypes import complexnp
from .wrappers.mytypes import longnp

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
    """

    def __init__(self, center, width):
        if not (np.isfinite(center) and np.isfinite(width) and width > 0):
            raise ValueError(f'Lorentzian needs a finite center and a positive width, not {center} and {width}')
        self.center = center
        self.width = width

    def __repr__(self):
        return f'Lorentzian(center={self.center}, width={self.width})'

    def make_levels(self):
        """Makes the level, which gives this density of states."""
        return LeadLevels([[self.center]], [np.sqrt(np.pi * self.width)], [np.sqrt(self.width / np.pi)])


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
    """

    def __init__(self, dmin, dmax):
        if not (np.isfinite(dmin) and np.isfinite(dmax) and dmin < dmax):
            raise ValueError(f'The band edges have to be finite, and the first one has to be lower: {dmin} and {dmax}')
        self.dmin = dmin
        self.dmax = dmax

    def __repr__(self):
        return f'SharpBand(dmin={self.dmin}, dmax={self.dmax})'

    def make_levels(self):
        """Makes the levels, which give approximately this density of states."""
        center, scale = (self.dmax + self.dmin) / 2, (self.dmax - self.dmin) / 2
        levels = make_unit_band_levels()
        hsingle = center * np.eye(len(levels.tleads)) + scale * levels.hsingle
        return LeadLevels(hsingle, np.sqrt(scale) * levels.hopping, np.sqrt(scale) * levels.tleads)


@cache
def make_unit_band_levels():
    """Makes LeadLevels for the sharp band from -1 to 1."""
    zeros = np.concatenate([-BAND_ZEROS[::-1], BAND_ZEROS])
    poles = np.concatenate([-BAND_POLES[::-1].conj(), [BAND_CENTRAL_POLE], BAND_POLES])
    # The effective Hamiltonian of the levels coupled to the lead is a triangular matrix, and its eigenvalues are poles
    tleads = np.sqrt(-poles.imag / np.pi)
    lower = np.tril(-1j * np.pi * np.outer(tleads, tleads), -1)
    hamiltonian = np.diag(poles.real) + lower + lower.conj().T
    heff = hamiltonian - 1j * np.pi * np.outer(tleads, tleads)
    # The amplitude from the lead through the levels has to be the filter. A rational function with
    # these poles is determined by its values at nlevels energies
    energies = poles.real[:, None]
    amplitudes = np.prod((energies - zeros) / abs(zeros), axis=1) / np.prod((energies - poles) / abs(poles), axis=1)
    states = [np.linalg.solve(energy * np.eye(len(poles)) - heff, tleads) for energy in poles.real]
    hopping = np.linalg.solve(states, amplitudes)
    return LeadLevels(hamiltonian.T, hopping, tleads)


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
