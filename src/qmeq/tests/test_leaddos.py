import numpy as np
from numpy.testing import assert_allclose
import pytest

from qmeq import Lorentzian
from qmeq.leaddos import LeadLevels
from qmeq.leaddos import add_lead_levels


def test_Lorentzian():
    dos = Lorentzian(0.3, 0.5)
    assert repr(dos) == 'Lorentzian(center=0.3, width=0.5)'
    # The amplitude from the lead through its level is the square root of the density of states, except for the phase
    levels = dos.make_levels()
    energy = np.linspace(-2, 2, 9)
    heff = levels.hsingle[0, 0] - 1j * np.pi * abs(levels.tleads[0]) ** 2
    amplitude = levels.hopping[0] * levels.tleads[0] / (energy - heff)
    assert_allclose(abs(amplitude) ** 2, 0.25 / ((energy - 0.3) ** 2 + 0.25), rtol=1e-14)


@pytest.mark.parametrize('center, width', [(0, 0), (0, -1), (0, np.nan), (np.inf, 1), (0, np.inf)])
def test_Lorentzian_wrong_parameters(center, width):
    with pytest.raises(ValueError, match='positive width'):
        Lorentzian(center, width)


def test_add_lead_levels():
    hsingle = np.array([[1, 2j], [-2j, 3]])
    tleads = np.array([[1, 2j], [3, 4], [5, 6]])
    lead_levels = {2: LeadLevels([[7]], [8], [9]), 0: LeadLevels([[1, 1j], [-1j, 2]], [2, 1j], [3, 4])}
    hsingle_all, tleads_all, bonds = add_lead_levels(hsingle, tleads, lead_levels)
    assert hsingle_all.tolist() == [
        [1, 2j, 40, 2, -1j],
        [-2j, 3, 48, -4j, -2],
        [40, 48, 7, 0, 0],
        [2, 4j, 0, 1, 1j],
        [1j, -2, 0, -1j, 2],
    ]
    # The lead 1 is coupled to the quantum dot, and the others only to their levels
    assert tleads_all.tolist() == [[0, 0, 0, 3, 4], [3, 4, 0, 0, 0], [0, 0, 9, 0, 0]]
    assert bonds.leads.tolist() == [2, 0]
    assert bonds.hopping.tolist() == [[0, 0, 8, 0, 0], [0, 0, 0, 2, 1j]]
    assert bonds.tleads.tolist() == [[5, 6, 0, 0, 0], [1, 2j, 0, 0, 0]]
