import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import signal

from qmeq import Lorentzian
from qmeq import leaddos
from qmeq.leaddos import LeadLevels
from qmeq.leaddos import SharpBand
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


def test_SharpBand():
    band = SharpBand(-3.0, 1.0)
    assert repr(band) == 'SharpBand(dmin=-3.0, dmax=1.0)'
    levels = band.make_levels()
    heff = levels.hsingle.T - 1j * np.pi * np.outer(levels.tleads, levels.tleads.conj())
    energy = np.linspace(-1.5, 1.5, 151)
    green = np.linalg.inv((2 * energy[:, None, None] - 1) * np.eye(15) - heff)
    dos = abs(levels.hopping @ green @ levels.tleads) ** 2
    assert_allclose(dos[abs(energy) < 0.97], 1, rtol=0, atol=1e-5)
    assert_allclose(dos[abs(energy) > 1.03], 0, rtol=0, atol=1e-5)
    # The integral of the density of states is the bandwidth
    assert_allclose(np.sum(abs(levels.hopping) ** 2), 4, rtol=1e-14)


def test_SharpBand_filter():
    zeros, poles, _ = signal.ellip(15, 1e-5, 60, 1, analog=True, output='zpk')
    zeros, poles = 1j * zeros, 1j * poles
    scale = leaddos.BAND_CENTRAL_POLE.imag / poles.imag.min()
    zeros, poles = scale * np.sort(zeros[zeros.real > 0]), scale * np.sort(poles[poles.real > 1e-3])
    assert_allclose(leaddos.BAND_ZEROS, zeros, rtol=1e-9)
    assert_allclose(leaddos.BAND_POLES, poles, rtol=1e-9)


@pytest.mark.parametrize('dmin, dmax', [(0, 0), (1, -1), (-np.inf, 1), (0, np.nan)])
def test_SharpBand_wrong_parameters(dmin, dmax):
    with pytest.raises(ValueError, match='band edges'):
        SharpBand(dmin, dmax)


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
