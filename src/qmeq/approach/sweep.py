# cython: boundscheck=False
# cython: cdivision=True
# cython: initializedcheck=False
# cython: wraparound=False

"""
Module for the solution of a system for many points in one call, see BuilderBase.sweep().

At each point the leads can have other chemical potentials and temperatures, and all single-particle levels can be
shifted by the same energy (gate voltage).

Sweep is a Cython class, and its attributes are declared in sweep.pxd.
"""

import copy
import math
import numbers
from contextlib import contextmanager

import cython
import numpy as np

from ..wrappers.mytypes import doublenp

from cython.cimports.cpython.exc import PyErr_CheckSignals
from cython.cimports.qmeq.wrappers.c_mytypes import double_t
from cython.cimports.qmeq.wrappers.c_mytypes import int_t
from cython.cimports.qmeq.wrappers.c_mytypes import long_t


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
        gate = 0.0 if gate is None else gate
        gate = np.asarray(gate, dtype=doublenp)
        shapes = [value.shape for value in (*mulst.values(), *tlst.values(), gate)]
        self.shape = np.broadcast_shapes(*shapes)
        self.size = math.prod(self.shape)
        self.mulst = self.make_array(leads.mulst, mulst)
        self.tlst = self.make_array(leads.tlst, tlst)
        gate = np.broadcast_to(gate, self.shape)
        self.gate = gate.flatten()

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
            value = np.broadcast_to(value, self.shape)
            values[lead] = value.ravel()
        return values


class SweepResults:
    """
    Results of a sweep.

    Attributes
    ----------
    current, energy_current, heat_current : ndarray
        Values of the currents. The first index is the lead, and the others are the indices of the point.
    success : ndarray
        True for the points where the master equation was solved. For the others the currents are zero.
    """

    def __init__(self, shape, current, energy_current, heat_current, success):
        """
        Initialization of the SweepResults class.

        Parameters
        ----------
        shape : tuple
            Shape of the points.
        current, energy_current, heat_current : ndarray
            nleads by size arrays containing the currents, where size is the number of points.
        success : ndarray
            Array with size entries.
        """
        shape_with_leads = (len(current), *shape)
        self.current = current.reshape(shape_with_leads)
        self.energy_current = energy_current.reshape(shape_with_leads)
        self.heat_current = heat_current.reshape(shape_with_leads)
        self.success = success.reshape(shape)


@cython.cclass
class Sweep:
    """
    Solves a system for all points, one after another.

    Each point is solved by solve() of the approach. So a sweep works for every approach, and gives the same currents
    as change() and solve() for each point.

    Attributes
    ----------
    appr : Approach
        Approach object of the system.
    points : SweepPoints
        Parameters of the points.
    qdq, rotateq : bool
        The same as for solve(). For qdq=False the gate voltage shifts the energies of the many-body states,
        and not the Hamiltonian.
    options : dict
        Other arguments of solve(), for example niter for the 2vN approach.
    """

    def __init__(self, appr, points, qdq=True, rotateq=True, **options):
        self.appr = appr
        self.points = points
        self.qdq = qdq
        self.rotateq = rotateq
        self.options = options

    def solve(self):
        """
        Solves the system for all points.

        Returns
        -------
        results : SweepResults
            Currents for all points.
        """
        with self.keep_results(), self.keep_parameters():
            return self.solve_points()

    @contextmanager
    def keep_results(self):
        """The approach makes new arrays for the sweep. At the end, also after an error, it gets the old ones back."""
        appr, funcp = self.appr, self.appr.funcp
        attributes, success = dict(vars(appr)), getattr(appr, 'success', None)
        # The 2vN approach has a part of its energy grid in funcp. A warning, which is shown once, is not shown again
        settings = {name: value for name, value in vars(funcp).items() if not name.startswith('suppress')}
        appr.is_prepared = False
        try:
            yield
        finally:
            vars(appr).clear()
            vars(appr).update(attributes)
            vars(funcp).update(settings)
            if success is not None:
                appr.success = success
            # The compiled approaches still have views of the arrays of the sweep
            appr.is_prepared = False

    @contextmanager
    def keep_parameters(self):
        """The system has new arrays during the sweep. At the end, also after an error, it gets the old ones back."""
        qd, leads = self.appr.qd, self.appr.leads
        hamlst = copy.deepcopy(qd.hamlst) if self.qdq else None
        old_values = qd.Ea, leads.mulst, leads.tlst
        qd.Ea, leads.mulst, leads.tlst = (np.array(values, dtype=doublenp) for values in old_values)
        try:
            yield
        finally:
            qd.Ea, leads.mulst, leads.tlst = old_values
            if self.qdq:
                qd.hamlst = hamlst
                self.solve_dot()

    def solve_points(self):
        """Solves the dot for each gate voltage, and the master equation for each point. Returns the results."""
        appr, points, options = self.appr, self.points, self.options
        size: long_t = points.size
        gate: double_t[::1] = points.gate
        # Points with the same gate voltage are next to each other in this order
        order: int_t[::1] = np.argsort(points.gate, kind='stable')
        last_gate: double_t = 0.0
        point: long_t
        i: long_t
        current, energy_current, heat_current = np.zeros((3, size, appr.si.nleads), dtype=doublenp)
        success = np.zeros(size, dtype=bool)
        self.mulst, self.tlst = appr.leads.mulst, appr.leads.tlst
        self.all_mulst, self.all_tlst = points.mulst, points.tlst
        self.solve_dot()
        for i in range(size):
            # Allows to stop a long sweep with Ctrl-C
            PyErr_CheckSignals()
            point = order[i]
            if gate[point] != last_gate:
                self.shift_levels(gate[point] - last_gate)
                self.solve_dot()
                last_gate = gate[point]
            self.set_leads(point)
            appr.solve(qdq=False, **options)
            current[point] = appr.current
            energy_current[point] = appr.energy_current
            heat_current[point] = appr.heat_current
            success[point] = getattr(appr, 'success', False)
        return SweepResults(points.shape, current.T, energy_current.T, heat_current.T, success)

    def solve_dot(self):
        """Finds the eigenstates of the dot and rotates the tunneling amplitudes, the same as solve()."""
        if self.qdq:
            self.appr.qd.diagonalise()
            if self.rotateq:
                self.appr.rotate()

    def shift_levels(self, energy):
        """Adds the energy to all single-particle levels."""
        qd, si = self.appr.qd, self.appr.si
        if self.qdq:
            hsingle = {(i, i): energy for i in range(si.nsingle)}
            qd.add(hsingle, updateq=False)
            return
        # Without the Hamiltonian the energies of the many-body states are shifted
        for charge, states in enumerate(si.statesdm):
            qd.Ea[states] += charge * energy

    def set_leads(self, point):
        """Sets the chemical potentials and temperatures of the leads."""
        lead: long_t
        for lead in range(self.mulst.shape[0]):
            self.mulst[lead] = self.all_mulst[lead, point]
        for lead in range(self.tlst.shape[0]):
            self.tlst[lead] = self.all_tlst[lead, point]
