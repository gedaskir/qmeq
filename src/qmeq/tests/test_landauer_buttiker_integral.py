import numpy as np
from numpy.testing import assert_allclose
import pytest

from qmeq import Lorentzian
from qmeq.tests.test_landauer_buttiker import CURRENTS
from qmeq.tests.test_landauer_buttiker import assert_same_results
from qmeq.tests.test_landauer_buttiker import integrate_bands
from qmeq.tests.test_landauer_buttiker import make_double_dot
from qmeq.tests.test_landauer_buttiker import make_random_system
from qmeq.tests.test_landauer_buttiker import make_semicircle
from qmeq.tests.test_landauer_buttiker import make_system

KERNTYPE = 'pyLandauerButtikerIntegral'
EPS = 1e-9


def assert_same_kerntypes(make, *args, atol=EPS, **kwargs):
    """Compares with the Landauer-Buttiker approach, which does not use numerical integration."""
    system = make(KERNTYPE, *args, **kwargs)
    assert_same_results(system, make('LandauerButtiker', *args, **kwargs), atol=atol)
    assert system.success
    return system


# ---------------------------------------------------------------------------------------------------
# Exact results of the Landauer-Buttiker approach
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('nsingle, nleads', [(1, 2), (2, 1), (4, 3), (3, 9), (12, 2)])
def test_infinite_band(nsingle, nleads):
    assert_same_kerntypes(make_random_system, nsingle, nleads)


def test_zero_temperature():
    assert_same_kerntypes(make_random_system, 3, 3, tlst=[0, 0.2, 0])
    assert_same_kerntypes(make_random_system, 3, 3, tlst=[0, 0, 0])


@pytest.mark.parametrize('width', [1e-3, 0.1, 10])
def test_lorentzian(width):
    assert_same_kerntypes(make_random_system, 3, 3, lead_dos={0: Lorentzian(0.3, width)})
    assert_same_kerntypes(make_random_system, 3, 2, lead_dos=dict.fromkeys(range(2), Lorentzian(0.3, width)))


@pytest.mark.parametrize('tun', [1e-2, 1e-4, 1e-6])
def test_narrow_levels(tun):
    # The energies of the levels are much larger than their widths
    par = dict(hsingle={(0, 0): 100.1, (1, 1): 100.2, (0, 1): 0.3}, tleads={(0, 0): tun, (1, 1): 0.5 * tun})
    system = make_double_dot(KERNTYPE, mulst=[100.5, 99.5], **par)
    system_ref = make_double_dot('LandauerButtiker', mulst=[100.5, 99.5], **par)
    assert_same_results(system, system_ref)
    assert_allclose(system.current, system_ref.current, rtol=EPS)
    assert_allclose(system.heat_current, system_ref.heat_current, rtol=EPS)


def test_narrow_leads():
    # Narrow Lorentzian leads make the widths of the levels about 1e-9, but the levels still have to be found
    lead_dos = {0: Lorentzian(-0.6, 1e-5), 1: Lorentzian(0.1, 1e-4)}
    system = assert_same_kerntypes(make_random_system, 4, 2, lead_dos=lead_dos)
    assert len(system.appr.level_energies) == 4


def test_decoupled_level():
    # The antisymmetric state is decoupled, and its energy is in the middle between the chemical potentials
    par = dict(hsingle={(0, 0): 0.3, (1, 1): 0.3, (0, 1): 0.3}, tleads=0.2 * np.ones((2, 2)))
    system = assert_same_kerntypes(make_double_dot, **par)
    assert_allclose(system.dm_single[0, 0], system.dm_single[0, 1], rtol=0, atol=EPS)
    assert len(system.appr.level_energies) == 1


@pytest.mark.parametrize('energy, has_warning', [(0.9, False), (3.0, True)])
def test_decoupled_warning(energy, has_warning, capsys):
    # The level at the energy 3 is outside the bands, and at 0.9 it is inside
    system = make_double_dot(KERNTYPE, hsingle={(1, 1): energy}, tleads=0.1 * np.eye(2), itype=0, dband=2.0)
    system.solve()
    assert ('decoupled from all the leads' in capsys.readouterr().out) == has_warning
    assert (len(system.appr.level_energies) == 1) == has_warning
    system.solve()
    assert capsys.readouterr().out == ''


def test_no_coupling():
    system = make_double_dot(KERNTYPE, tleads={})
    system.solve()
    assert system.success
    for attr in [*CURRENTS, 'dm_single']:
        assert_allclose(getattr(system, attr), 0, rtol=0, atol=1e-14)


def test_symmetry_spin():
    par = dict(
        nsingle=4,
        nleads=4,
        mulst={0: 0.5, 1: -0.5},
        tlst={0: 0.1, 1: 0.1},
        symmetry='spin',
        itype=0,
        dband={0: 50.0, 1: 50.0},
        lead_dos={1: Lorentzian(0.1, 2.0)},
    )
    system = assert_same_kerntypes(make_double_dot, atol=1e-7, **par)
    assert system.appr.lead_dos[3] is system.lead_dos[1]


# ---------------------------------------------------------------------------------------------------
# Finite bandwidth
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('dband', [2.0, 10.0, {0: (-3.0, 1.0), 1: (-0.5, 4.0), 2: 5.0}])
def test_band(dband):
    # The edges of the bands are exact, so the errors are smaller than for the Landauer-Buttiker approach
    system = make_random_system(KERNTYPE, 3, 3, itype=0, dband=dband)
    system.solve()
    current, energy_current, dm_single = integrate_bands(system, npoints=10001)
    assert_allclose(system.current, current, rtol=0, atol=EPS)
    assert_allclose(system.energy_current, energy_current, rtol=0, atol=EPS)
    assert_allclose(system.dm_single, dm_single, rtol=0, atol=EPS)

    system_ref = make_random_system('LandauerButtiker', 3, 3, itype=0, dband=dband)
    system_ref.solve()
    assert_allclose(system.current, system_ref.current, rtol=0, atol=1e-4)


def test_band_gap():
    # Both levels are between the bands, so they are empty
    system = make_double_dot(KERNTYPE, itype=0, dband={0: (-5.0, -2.0), 1: (2.0, 5.0)})
    system.solve()
    assert_allclose(system.current, 0, rtol=0, atol=1e-14)
    assert abs(system.dm_single).max() < 0.1
    # There are no electrons in the bands
    system.change(mulst={0: -100, 1: -100})
    system.solve()
    assert system.success
    assert_allclose(system.dm_single, 0, rtol=0, atol=1e-14)


def test_fitted_density():
    # The function is used, and not its fit with the error 3e-5
    dos = make_semicircle(5.0)
    system = make_random_system(KERNTYPE, 3, 2, itype=0, dband=5.0, lead_dos=dict.fromkeys(range(2), dos))
    system.solve()
    current, energy_current, dm_single = integrate_bands(system)
    assert_allclose(system.current, current, rtol=0, atol=1e-8)
    assert_allclose(system.energy_current, energy_current, rtol=0, atol=1e-8)
    assert_allclose(system.dm_single, dm_single, rtol=0, atol=1e-8)


# ---------------------------------------------------------------------------------------------------
# Energy-resolved functions and sweep
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('lead_dos', [{}, {0: Lorentzian(0.3, 2.0), 1: Lorentzian(-0.3, 1.0)}])
def test_transmission(lead_dos):
    egrid = np.linspace(-3, 3, 6).reshape(2, 3)
    system = make_random_system(KERNTYPE, 4, 3, lead_dos=lead_dos)
    system_ref = make_random_system('LandauerButtiker', 4, 3, lead_dos=lead_dos)
    for energy in (egrid, 0.3):
        assert_allclose(system.transmission(energy), system_ref.transmission(energy), rtol=0, atol=1e-12)
        assert_allclose(system.green_function(energy), system_ref.green_function(energy), rtol=0, atol=1e-12)


def test_transmission_decoupled_level():
    # At this energy the matrix, which gives the Green's function, has no inverse
    system = make_double_dot(KERNTYPE, hsingle={}, tleads=0.2 * np.ones((2, 2)))
    assert_allclose(system.transmission(0.0), [[0, 1], [1, 0]], rtol=0, atol=1e-12)
    # Here the matrix is not exactly singular, but the rounding errors can be large
    for seed in range(200):
        rng = np.random.default_rng(seed)
        hsingle = np.diag([0.3, 0.3, *rng.normal(size=4)])
        tleads = 0.3 * (rng.normal(size=(1, 6)) + 1j * rng.normal(size=(1, 6)))
        system = make_system(KERNTYPE, hsingle, tleads, [0], [0.1])
        assert_allclose(system.transmission([0.1, 0.3]), 1, rtol=0, atol=EPS)


@pytest.mark.parametrize('leads', [dict(), dict(itype=0, dband=3.0)])
def test_sweep(leads):
    bias, gate = np.array([0.0, 0.7]), np.array([[-0.4], [0.0], [0.5]])
    system = make_double_dot(KERNTYPE, **leads)
    results = system.sweep(mulst=[bias / 2, -bias / 2], tlst={0: 0.3}, gate=gate)
    assert results.current.shape == (2, 3, 2)
    assert results.success.tolist() == [[True, True]] * 3
    for i, j in np.ndindex(3, 2):
        hsingle = {(0, 0): 0.1 + gate[i, 0], (1, 1): 0.2 + gate[i, 0], (0, 1): 0.3}
        point = make_double_dot(KERNTYPE, hsingle=hsingle, mulst=[bias[j] / 2, -bias[j] / 2], tlst=[0.3, 0.1], **leads)
        point.solve()
        for attr in CURRENTS:
            assert_allclose(getattr(results, attr)[:, i, j], getattr(point, attr), rtol=0, atol=EPS)
    # The system is not changed
    system.solve(qdq=False)
    assert_same_results(system, make_double_dot(KERNTYPE, **leads))


# ---------------------------------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------------------------------
def test_change():
    system = make_double_dot('LandauerButtiker')
    system.solve()
    system.kerntype = KERNTYPE
    system.change(hsingle={(0, 0): 0.4}, mulst={0: 0.8}, tleads={(0, 0): 0.3})
    par = dict(hsingle={(0, 0): 0.4, (1, 1): 0.2, (0, 1): 0.3}, tleads={(0, 0): 0.3, (1, 1): 0.1}, mulst=[0.8, -0.5])
    assert_same_results(system, make_double_dot('LandauerButtiker', **par), atol=EPS)
    assert system.kerntype == KERNTYPE


def test_accuracy_warning(capsys):
    system = make_double_dot(KERNTYPE)
    system.solve()
    assert system.success and capsys.readouterr().out == ''
    system.funcp.quadrature.max_nenergies = 300
    system.solve()
    assert not system.success
    assert 'integrals over the energy have a relative error' in capsys.readouterr().out
    assert system.appr.integral.nenergies <= 300
    assert not system.sweep().success


def test_properties():
    # The accuracy can be changed for each system
    nenergies = []
    for max_error in (1e-4, 1e-8, 1e-12):
        system = make_double_dot(KERNTYPE)
        system.funcp.quadrature.max_relative_error = max_error
        assert_same_results(system, make_double_dot('LandauerButtiker'), atol=10 * max_error)
        nenergies.append(system.appr.integral.nenergies)
    assert nenergies[0] < nenergies[1] < nenergies[2]
    # The results do not depend on the size of the blocks
    system.funcp.landauer_buttiker_integral.max_array_elements = 1
    assert_same_results(system, make_double_dot('LandauerButtiker'), atol=1e-11)
    assert system.appr.integral.max_nintervals == 1


def test_wrong_parameters():
    for par, message in [
        (dict(coulomb={(0, 1, 1, 0): 1.0}), 'works only without interaction'),
        (dict(hsingle={(0, 0): np.nan}), 'finite'),
        (dict(tlst=[0.1, -0.1]), 'negative'),
        (dict(itype=0, dband={0: (1, -1), 1: 1}), 'band edges'),
    ]:
        with pytest.raises(ValueError, match=message):
            make_double_dot(KERNTYPE, **par).solve()
    with pytest.raises(ValueError, match='negative'):
        make_double_dot(KERNTYPE).sweep(tlst=[-0.1, 0.1])
