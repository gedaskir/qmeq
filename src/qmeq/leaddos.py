"""
Module for the leads with an energy dependent density of states.

Such a lead gives the same results as a lead with infinite bandwidth, which is coupled to the
quantum dot through a few additional levels. These lead levels are exact without interaction.
"""

import numpy as np

from .wrappers.mytypes import complexnp
from .wrappers.mytypes import longnp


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
