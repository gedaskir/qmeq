import numpy as np
from numpy import pi
from numpy.testing import assert_allclose
import pytest

from qmeq.quadrature import AdaptiveIntegral
from qmeq.quadrature import EnergyParts
from qmeq.quadrature import QuadratureProperties
from qmeq.quadrature import make_gauss_rule


def integrate(function, parts, **options):
    """Integrates a positive function of the break point and of the distance to it."""
    properties = QuadratureProperties()
    vars(properties).update(options)

    def make_integrals(nodes):
        values = function(nodes.anchors, nodes.distances)
        integrals = np.sum(nodes.weights * values, axis=1, keepdims=True)
        errors = abs(np.sum(nodes.error_weights * values, axis=1, keepdims=True))
        return integrals, errors, integrals

    return AdaptiveIntegral(make_integrals, parts, properties, max_nintervals=3)


@pytest.mark.parametrize('nnodes', [3, 10, 20])
def test_gauss_rule(nnodes):
    nodes, weights, error_weights = make_gauss_rule(nnodes)
    for power in range(2 * nnodes):
        assert_allclose(weights @ nodes**power, 1 / (power + 1), rtol=1e-13)
    # The less accurate rule has two nodes less, and is exact for these powers
    for power in range(nnodes - 2):
        assert_allclose(error_weights @ nodes**power, 0, rtol=0, atol=1e-13)
    assert abs(error_weights @ nodes**nnodes) > 1e-13


@pytest.mark.parametrize('width', [1, 1e-3, 1e-12])
def test_peak(width):
    # The energy of the peak is much larger than its width
    integral = integrate(
        lambda anchors, distances: width / pi / ((anchors - 1 + distances) ** 2 + width**2),
        EnergyParts(np.array([-2.0, 1.0, 5.0]), infinite_size=7.0),
    )
    assert integral.is_accurate
    assert_allclose(integral.values, 0.5 + np.arctan(4 / width) / pi, rtol=1e-10)
    assert integral.errors[0] < 1e-7


def test_logarithm():
    # The function diverges at both limits
    integral = integrate(
        lambda anchors, distances: -np.log(anchors + distances) - np.log(1 - anchors - distances),
        EnergyParts(np.array([0.0, 1.0])),
    )
    assert_allclose(integral.values, 2, rtol=1e-9)


def test_selected_parts():
    parts = EnergyParts(np.array([0.0, 1.0, 3.0, 4.0]))
    centers = parts.anchors + parts.sizes / 2
    parts.select((centers < 1) | (centers > 3))
    assert_allclose(integrate(lambda anchors, distances: anchors + distances, parts).values, 0.5 + 3.5)
    parts.select(np.zeros(len(parts.sizes), dtype=bool))
    integral = integrate(lambda anchors, distances: anchors + distances, parts)
    assert integral.is_accurate and integral.values == 0 and integral.nenergies == 0


def test_not_accurate():
    parts = EnergyParts(np.array([0.0, 1.0]))
    integral = integrate(lambda anchors, distances: 1 + np.sin(1e5 * (anchors + distances)), parts, max_nenergies=1000)
    assert not integral.is_accurate
    assert integral.nenergies <= 1000
    assert integral.errors[0] > 1e-3


def test_properties():
    # Each of the parameters is used, and the results stay accurate
    parts = EnergyParts(np.array([0.0, 1.0, 5.0]))

    def function(anchors, distances):
        return 1 / ((anchors - 1 + distances) ** 2 + 1e-6)

    integral = integrate(function, parts)
    value = 1e3 * (np.arctan(1e3) + np.arctan(4e3))
    for options in [dict(nnodes=12), dict(power=3), dict(max_relative_error=1e-12)]:
        changed = integrate(function, parts, **options)
        assert changed.errors[0] != integral.errors[0]
        assert_allclose(changed.values, value, rtol=1e-8)
