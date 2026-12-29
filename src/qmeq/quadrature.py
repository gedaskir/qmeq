"""
Module for the adaptive integration over the energy.

The functions have narrow peaks and steps at known energies, for example at the levels of the quantum dot
and at the chemical potentials. These break points divide the range of the energies into parts.
"""

from functools import cache

import numpy as np


class QuadratureProperties:
    """
    Class containing the parameters of the integration over the energy.

    They can be changed for each system, for example system.funcp.quadrature.max_relative_error = 1e-10.

    Attributes
    ----------
    nnodes : int
        Number of the energies in each interval. It has to be at least 3.
    power : int
        The energies are dense close to the break points, because their distances to a break point
        are proportional to u**power for equally spaced u.
    max_relative_error : float
        Largest error of the integral over one interval relative to the whole integral.
    max_nenergies : int
        Largest number of the energies for one integral. If it is not enough, the result is not accurate.
    """

    def __init__(self):
        self.nnodes = 20
        self.power = 5
        self.max_relative_error = 1e-8
        self.max_nenergies = 200000


@cache
def make_gauss_rule(nnodes):
    """
    Makes the Gauss-Legendre rule for the interval from 0 to 1.

    Parameters
    ----------
    nnodes : int
        Number of the nodes.

    Returns
    -------
    nodes, weights : ndarray
        Arrays with nnodes entries.
    error_weights : ndarray
        They give the difference from the result of a less accurate rule, which does not use the first and last node.
    """
    nodes, weights = np.polynomial.legendre.leggauss(nnodes)
    # The integrals of the Legendre polynomials from -1 to 1 are zero, except for the first one
    integrals = np.zeros(nnodes - 2)
    integrals[0] = 2
    polynomials = np.polynomial.legendre.legvander(nodes[1:-1], nnodes - 3)
    error_weights = weights.copy()
    error_weights[1:-1] -= np.linalg.solve(polynomials.T, integrals)
    return (nodes + 1) / 2, weights / 2, error_weights / 2


class EnergyParts:
    """
    Parts of the range of the energies. In each of them, the energies are given by the variable u from 0 to 1.

    Attributes
    ----------
    anchors : ndarray
        The break points, which are the energies for u=0.
    sizes : ndarray
        The differences between the energies for u=1 and the break points.
        For an infinite part, it is the difference for u**power = 1/2.
    is_infinite : ndarray
        1 for a part, which has no lower limit, and 0 for the other ones.
    """

    def __init__(self, points, infinite_size=None):
        """
        Initialization of the EnergyParts class.

        Parameters
        ----------
        points : ndarray
            Different break points in increasing order. The last one is the upper limit of the integral.
        infinite_size : None or float
            If None, the first break point is the lower limit of the integral. Otherwise, there is no lower limit,
            and this is the size of the infinite part.
        """
        halves = (points[1:] - points[:-1]) / 2
        # Both halves of the range between two break points begin at the closer one
        self.anchors = np.concatenate([points[:-1], points[1:]])
        self.sizes = np.concatenate([halves, -halves])
        self.is_infinite = np.zeros(len(self.sizes))
        if infinite_size is not None:
            self.anchors = np.append(self.anchors, points[0])
            self.sizes = np.append(self.sizes, -infinite_size)
            self.is_infinite = np.append(self.is_infinite, 1.0)

    def select(self, is_selected):
        """Keeps only the selected parts."""
        self.anchors = self.anchors[is_selected]
        self.sizes = self.sizes[is_selected]
        self.is_infinite = self.is_infinite[is_selected]


class EnergyNodes:
    """
    Energies in several intervals, where the functions are calculated.

    The energies are sums of two numbers. Close to a narrow peak, this gives smaller rounding errors
    for the difference between the energy and the energy of the peak.

    Attributes
    ----------
    anchors : ndarray
        nintervals by 1 array with the break points.
    distances : ndarray
        nintervals by nnodes array with the differences between the energies and the break points.
    weights, error_weights : ndarray
        nintervals by nnodes arrays. The sums of the function values with these weights are the integrals
        and their errors.
    """

    def __init__(self, parts, inds, starts, widths, properties):
        """
        Initialization of the EnergyNodes class.

        Parameters
        ----------
        parts : EnergyParts
            Parts of the range of the energies.
        inds, starts, widths : ndarray
            Arrays with nintervals entries. The variable u of the part inds[i] is from starts[i] to starts[i]+widths[i].
        properties : QuadratureProperties
            Parameters of the integration.
        """
        nodes, weights, error_weights = make_gauss_rule(properties.nnodes)
        self.anchors = parts.anchors[inds, None]
        sizes, is_infinite = parts.sizes[inds, None], parts.is_infinite[inds, None]
        variables = starts[:, None] + widths[:, None] * nodes
        power = properties.power
        powers = variables**power
        # For an infinite part, the energy is infinite for u=1
        divisors = 1 - is_infinite * powers
        self.distances = sizes * powers / divisors
        derivatives = power * abs(sizes) * variables ** (power - 1) / divisors**2
        derivatives *= widths[:, None]
        self.weights = derivatives * weights
        self.error_weights = derivatives * error_weights


class AdaptiveIntegral:
    """
    Integral of several functions of the energy.

    The intervals with a large error are divided into halves until the errors of all of them are small.
    The functions are calculated for many intervals in one call, because this is much faster with NumPy.

    Attributes
    ----------
    values : ndarray
        Integrals of the functions.
    errors : ndarray
        Estimated errors relative to the sizes, see __init__(). The real errors are usually much smaller.
    is_accurate : bool
        False if the largest number of the energies was not enough.
    nenergies : int
        Number of the used energies.
    """

    def __init__(self, function, parts, properties, max_nintervals):
        """
        Calculates the integral.

        Parameters
        ----------
        function : callable
            For an EnergyNodes object, it gives the arrays values, errors, and sizes. The first index
            is the interval, and the second one is the integral. The sizes are the integrals without cancellation
            of positive and negative values, so the errors are compared with them. The number of the errors
            and sizes can be different from the number of the values.
        parts : EnergyParts
            Parts of the range of the energies.
        properties : QuadratureProperties
            Parameters of the integration.
        max_nintervals : int
            Largest number of the intervals for one call of the function.
        """
        self.function = function
        self.parts = parts
        self.properties = properties
        self.max_nintervals = max_nintervals
        self.values, self.errors, self.nenergies = 0.0, 0.0, 0
        self.is_accurate = True

        total_sizes, max_error = 0.0, properties.max_relative_error
        inds = np.arange(len(parts.sizes))
        starts, widths = np.zeros(len(inds)), np.ones(len(inds))
        while len(inds) > 0:
            values, errors, sizes = self.evaluate(inds, starts, widths)
            is_finished = np.all(errors <= max_error * (total_sizes + sizes.sum(axis=0)), axis=1)
            nnext = 2 * properties.nnodes * np.count_nonzero(~is_finished)
            if self.nenergies + nnext > properties.max_nenergies:
                self.is_accurate = False
                is_finished[:] = True
            self.values += values[is_finished].sum(axis=0)
            self.errors += errors[is_finished].sum(axis=0)
            total_sizes += sizes[is_finished].sum(axis=0)
            inds, starts, widths = self.divide(inds[~is_finished], starts[~is_finished], widths[~is_finished])
        self.errors = self.errors / np.maximum(total_sizes, np.finfo(float).tiny)

    def evaluate(self, inds, starts, widths):
        """Calculates the values, errors, and sizes for each interval."""
        self.nenergies += self.properties.nnodes * len(inds)
        results = []
        for start in range(0, len(inds), self.max_nintervals):
            block = slice(start, start + self.max_nintervals)
            nodes = EnergyNodes(self.parts, inds[block], starts[block], widths[block], self.properties)
            results.append(self.function(nodes))
        return [np.concatenate(arrays) for arrays in zip(*results)]

    @staticmethod
    def divide(inds, starts, widths):
        """Divides the intervals into halves."""
        halves = widths / 2
        return np.tile(inds, 2), np.concatenate([starts, starts + halves]), np.tile(halves, 2)
