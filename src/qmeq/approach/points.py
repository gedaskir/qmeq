"""
Module for the solution of a system for many points in one call, see BuilderBase.solve_points().

At each point the leads can have other chemical potentials and temperatures, and all single-particle levels can be
shifted by the same energy (gate voltage). This doesn't change the eigenvectors of the quantum dot.
"""

import numbers
from contextlib import contextmanager

import numpy as np

from ..wrappers.mytypes import doublenp


class Points:
    """
    Parameters of the points of a sweep.

    Attributes
    ----------
    shape : tuple
        Shape of the points, for example (ngate, nbias) for a stability diagram.
    size : int
        Number of points.
    mulst, tlst : ndarray
        size by nleads arrays containing chemical potentials and temperatures of the leads.
    gate : ndarray
        Array with size entries containing the energy which is added to all single-particle levels.
    """

    def __init__(self, leads, mulst=None, tlst=None, gate=None):
        """
        Initialization of the Points class.

        Parameters
        ----------
        leads : LeadsTunneling
            LeadsTunneling object. Its values are used for the leads, which are not in mulst or tlst.
        mulst, tlst : dict, list, array, or number
            New values for the leads. For a dictionary mulst[lead], and for a list or array the entry mulst[lead]
            is a number or an array with the values for all points. One number is used for all leads.
        gate : number or array
            Energy which is added to all single-particle levels.
        """
        mulst = get_values_by_lead('mulst', mulst, leads.si)
        tlst = get_values_by_lead('tlst', tlst, leads.si)
        gate = np.asarray(0.0 if gate is None else gate, dtype=doublenp)
        values = [*mulst.values(), *tlst.values(), gate]
        self.shape = np.broadcast_shapes(*(value.shape for value in values))
        self.size = int(np.prod(self.shape))
        self.mulst = self.make_array(leads.mulst, mulst)
        self.tlst = self.make_array(leads.tlst, tlst)
        self.gate = np.broadcast_to(gate, self.shape).flatten()

    def make_array(self, old_values, new_values):
        values = np.empty((self.size, len(old_values)), dtype=doublenp)
        values[:] = old_values
        for lead, value in new_values.items():
            values[:, lead] = np.broadcast_to(value, self.shape).ravel()
        return values


class PointResults:
    """
    Results of a sweep.

    Attributes
    ----------
    current, energy_current, heat_current : ndarray
        Values of the currents. The first index is the lead, and the others are the indices of the point.
    success : ndarray
        True for the points where the master equation was solved. For the others the currents are zero.
    """

    def __init__(self, shape, nleads):
        self.current = np.zeros((nleads, *shape), dtype=doublenp)
        self.energy_current = np.zeros((nleads, *shape), dtype=doublenp)
        self.heat_current = np.zeros((nleads, *shape), dtype=doublenp)
        self.success = np.zeros(shape, dtype=bool)

    def get_flat(self):
        """The same arrays with one index for all points, to set the values."""
        nleads, size = len(self.current), self.success.size
        currents = (self.current, self.energy_current, self.heat_current)
        return *(current.reshape(nleads, size) for current in currents), self.success.reshape(size)


def get_values_by_lead(name, values, si):
    """
    Converts chemical potentials or temperatures to a dictionary.

    Parameters
    ----------
    name : string
        Name of the parameter for the error messages.
    values : None, dict, list, array, or number
        The values given by the user, see Points.
    si : StateIndexing
        StateIndexing or StateIndexingDM object.

    Returns
    -------
    values_by_lead : dict
        values_by_lead[lead] is an array. For symmetry='spin' it also contains the leads for the other spin.
    """
    nleads = si.nleads_sym
    if values is None:
        values = {}
    elif isinstance(values, numbers.Number):
        values = dict.fromkeys(range(nleads), values)
    elif not isinstance(values, dict):
        if len(values) != nleads:
            raise ValueError(f'{name} has to contain one number or array for each of the {nleads} leads')
        values = dict(enumerate(values))
    values_by_lead = {}
    for lead, value in values.items():
        if lead not in range(nleads):
            raise IndexError(f'There is no lead {lead} for {name}, the number of leads is {nleads}')
        # For symmetry='spin' nleads is a half of all leads
        for i in range(lead, si.nleads, nleads):
            values_by_lead[i] = np.asarray(value, dtype=doublenp)
    return values_by_lead


def get_charges(si):
    """
    Number of electrons in each many-body state.

    For BuilderManyBody it is counted from the smallest charge. This only shifts the energies of all states.
    """
    charges = np.zeros(si.nmany, dtype=doublenp)
    for charge, states in enumerate(si.statesdm):
        charges[states] = charge
    return charges


@contextmanager
def use_own_arrays(appr):
    """
    Gives the approach new arrays for the energies, the parameters of the leads, and the results.

    At the end the system has the old ones again, also after an error. The next solution then prepares the approach
    again, because the compiled approaches keep views of the arrays.
    """
    qd, leads, si = appr.qd, appr.leads, appr.si
    old_values = qd.Ea, leads.mulst, leads.tlst, si.states_changed
    old_attributes, old_success = dict(vars(appr)), getattr(appr, 'success', None)
    qd.Ea, leads.mulst, leads.tlst = (np.array(values, dtype=doublenp) for values in old_values[:3])
    appr.is_prepared = False
    try:
        yield
    finally:
        qd.Ea, leads.mulst, leads.tlst, si.states_changed = old_values
        vars(appr).clear()
        vars(appr).update(old_attributes)
        if old_success is not None:
            appr.success = old_success
        appr.is_prepared = False
