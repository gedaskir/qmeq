import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import signal

from qmeq import FittedDensity
from qmeq import FittedDensityProperties
from qmeq import Lorentzian
from qmeq import leaddos
from qmeq.leaddos import InfiniteBand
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
    energy = np.linspace(-1.5, 1.5, 151)
    dos = levels.make_density(2 * energy - 1)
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


def test_LeadLevels_make_density():
    levels = LeadLevels([[0.1, 0.4j], [-0.4j, 0.3]], [0.5, 0.6j], [0.7, 0.8])
    energies = np.linspace(-2, 2, 5)
    # The amplitude from the lead through the levels
    heff = levels.hsingle.T - 1j * np.pi * np.outer(levels.tleads, levels.tleads)
    greens = [np.linalg.inv(energy * np.eye(2) - heff) for energy in energies]
    density = [abs(levels.hopping @ green @ levels.tleads) ** 2 for green in greens]
    assert_allclose(levels.make_density(energies), density, rtol=1e-14)
    assert_allclose(levels.scale(3).make_density(3 * energies), density, rtol=1e-14)


def gauss(energy):
    return 3 * np.exp(-((energy - 1) ** 2) / 2)


@pytest.mark.parametrize('nlevels, max_error', [(4, 3e-3), (15, 2e-4)])
def test_FittedDensity(nlevels, max_error, capsys):
    dos = FittedDensity(gauss, -6, 8, nlevels)
    # The large number of levels is not needed
    assert dos.nlevels == min(nlevels, 7)
    assert repr(dos) == f'FittedDensity(dmin=-6, dmax=8, nlevels={dos.nlevels})'
    energies = np.linspace(-10, 10, 333)
    assert_allclose(dos.make_levels().make_density(energies), gauss(energies), rtol=0, atol=max_error)
    assert 0 < dos.max_error < max_error
    assert capsys.readouterr().out == ''


def test_FittedDensity_Lorentzian():
    # The level is the same as for Lorentzian, except for the small values below dmin and above dmax
    dos = FittedDensity(lambda energy: 4 / (4 + (energy - 1) ** 2), -199, 201, nlevels=1)
    levels = Lorentzian(1, 2).make_levels()
    assert_allclose(dos.levels.hsingle, levels.hsingle, rtol=1e-5)
    assert_allclose(abs(dos.levels.hopping), levels.hopping, rtol=1e-5)
    assert_allclose(dos.levels.tleads, levels.tleads, rtol=1e-5)


def test_FittedDensity_narrow_peak(capsys):
    # The peak is too narrow for the given range
    FittedDensity(lambda energy: 1 / (1 + energy**2), -1e3, 1e3)
    assert 'at the energy 0,' in capsys.readouterr().out


def test_FittedDensity_edge(capsys):
    # The function is not smooth, and is used only between dmin and dmax
    dos = FittedDensity(lambda energy: {True: 2.0}[-1 <= energy <= 3], -1, 3, nlevels=10)
    assert 'has an error of' in capsys.readouterr().out
    assert dos.max_error > 0.1
    assert_allclose(dos.levels.make_density([-3, -2, 0, 1, 2, 4, 5]), [0, 0, 2, 2, 2, 0, 0], rtol=0, atol=5e-2)


def test_FittedDensity_properties(capsys):
    dos = FittedDensity(gauss, -6, 8)
    # Less accurate parameters give fewer levels and a larger error
    properties = FittedDensityProperties(
        nfit_energies=256, ncoefficients=50, min_relative_singular_value=1e-2, max_fit_error=1e-4
    )
    dos_rough = FittedDensity(gauss, -6, 8, properties=properties)
    assert dos_rough.nlevels < dos.nlevels
    assert 10 * dos.max_error < dos_rough.max_error < 0.1
    assert 'has an error of' in capsys.readouterr().out
    with pytest.raises(ValueError, match='more than a quarter'):
        FittedDensityProperties(ncoefficients=300)


@pytest.mark.parametrize('function', [lambda energy: energy, lambda energy: 0, lambda energy: np.inf])
def test_FittedDensity_wrong_function(function):
    with pytest.raises(ValueError, match='The function has to be finite'):
        FittedDensity(function, -1, 1)


def test_FittedDensity_wrong_parameters():
    with pytest.raises(ValueError, match='band edges'):
        FittedDensity(gauss, 1, -1)
    with pytest.raises(ValueError, match='number of levels'):
        FittedDensity(gauss, -1, 1, nlevels=0)


def test_make_green():
    egrid = np.array([[-7.0, -5.0, -2.3], [0.0, 4.999, 5.0]])
    assert InfiniteBand().make_green(egrid).tolist() == [[-1j * np.pi] * 3] * 2
    # The imaginary part gives the density of states of the Lorentzian
    green = Lorentzian(1.0, 2.0).make_green(egrid)
    assert_allclose(-green.imag / np.pi, 4 / ((egrid - 1) ** 2 + 4), rtol=1e-13)
    # A constant function is the same as the sharp band, also outside the band and at its edges
    band = SharpBand(-5.0, 5.0).make_green(egrid)
    assert (-band.imag / np.pi).tolist() == [[0, 0, 1], [1, 1, 0]]
    assert_allclose(band.real[1, 1], np.log(9.999 / 0.001), rtol=1e-12)
    dos = FittedDensity(lambda energy: 1.0, -5.0, 5.0)
    assert_allclose(dos.make_green(egrid), band, rtol=1e-13)


def test_make_green_semicircle():
    # The Green's function of a semicircle is linear inside the band
    egrid = np.array([-7.0, -5.0, -2.3, 0.0, 4.999, 5.0])
    arg = egrid / 5 + 0j
    green = np.pi * (arg - 1j * np.sqrt(1 - arg) * np.sqrt(1 + arg))
    errors = []
    for properties in (None, FittedDensityProperties(nband_intervals=8, nband_nodes=4)):
        dos = FittedDensity(lambda energy: np.sqrt(1 - (energy / 5) ** 2), -5.0, 5.0, properties=properties)
        errors.append(abs(dos.make_green(egrid) - green).max())
    assert errors[0] < 1e-7
    # Fewer energies give a larger error
    assert 1e-6 < errors[1] < 0.1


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
