"""
Module for the parameters and the results of a sweep, see BuilderBase.sweep().

A sweep calculates the currents for many points in one call. At each point the leads can have other chemical
potentials and temperatures, and all single-particle levels can be shifted by the same energy (gate voltage).
"""

import numbers

import numpy as np

from ..wrappers.mytypes import doublenp


class SweepPoints:
    """
    Parameters of the points of a sweep.

    Attributes
    ----------
    shape : tuple
        Shape of the points, for example (ngate, nbias) for a stability diagram.
    size : int
        Number of points.
    mulst, tlst : ndarray
        nleads by size arrays containing chemical potentials and temperatures of the leads.
    gate : ndarray
        Array with size entries containing the energy which is added to all single-particle levels.
    """

    def __init__(self, leads, mulst=None, tlst=None, gate=None):
        """
        Initialization of the SweepPoints class.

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
        mulst = self.get_values_by_lead('mulst', mulst, leads.si)
        tlst = self.get_values_by_lead('tlst', tlst, leads.si)
        gate = np.asarray(0.0 if gate is None else gate, dtype=doublenp)
        values = [*mulst.values(), *tlst.values(), gate]
        self.shape = np.broadcast_shapes(*(value.shape for value in values))
        self.size = int(np.prod(self.shape))
        self.mulst = self.make_array(leads.mulst, mulst)
        self.tlst = self.make_array(leads.tlst, tlst)
        self.gate = np.broadcast_to(gate, self.shape).flatten()

    @staticmethod
    def get_values_by_lead(name, values, si):
        """
        Converts chemical potentials or temperatures to a dictionary.

        Parameters
        ----------
        name : string
            Name of the parameter for the error messages.
        values : None, dict, list, array, or number
            The values given by the user, see __init__().
        si : StateIndexing
            StateIndexing object.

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

    def make_array(self, old_values, new_values):
        """Makes the array for all leads and points from the values of leads and from the new values."""
        values = np.empty((len(old_values), self.size), dtype=doublenp)
        for lead, old_value in enumerate(old_values):
            value = new_values.get(lead, old_value)
            values[lead] = np.broadcast_to(value, self.shape).ravel()
        return values


class SweepResults:
    """
    Results of a sweep.

    Attributes
    ----------
    current, energy_current, heat_current : ndarray
        Values of the currents. The first index is the lead, and the others are the indices of the point.
    """

    def __init__(self, points, current, energy_current):
        """
        Initialization of the SweepResults class.

        Parameters
        ----------
        points : SweepPoints
            Parameters of the points.
        current, energy_current : ndarray
            nleads by points.size arrays containing the particle and energy currents.
        """
        shape = (len(current), *points.shape)
        heat_current = energy_current - points.mulst * current
        self.current = current.reshape(shape)
        self.energy_current = energy_current.reshape(shape)
        self.heat_current = heat_current.reshape(shape)
