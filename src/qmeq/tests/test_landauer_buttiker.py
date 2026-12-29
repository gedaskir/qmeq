from functools import cache

import numpy as np
from numpy import pi
from numpy.testing import assert_allclose
import pytest
from scipy.special import psi

import qmeq
from qmeq import FittedDensity
from qmeq import Lorentzian
from qmeq.qdot import make_hsingle_mtr

EPS = 1e-11
CURRENTS = ['current', 'energy_current', 'heat_current']


@pytest.fixture(params=['pyLandauerButtiker', 'LandauerButtiker'])
def kerntype(request):
    """Every test is performed for the Python and for the Cython version."""
    return request.param


def fermi(energy, mu, temp):
    return 0.5 * (1 - np.tanh((energy - mu) / (2 * temp)))


def make_system(kerntype, hsingle, tleads, mulst, tlst, **kwargs):
    """Without other parameters, the bandwidth is infinite."""
    nleads, nsingle = np.shape(tleads)
    par = dict(hsingle=np.array(hsingle), tleads=np.array(tleads), mulst=list(mulst), tlst=list(tlst), itype=3)
    par.update(kwargs)
    return qmeq.Builder(nsingle=nsingle, nleads=nleads, kerntype=kerntype, **par)


def make_random_system(kerntype, nsingle, nleads, seed=0, tlst=None, **kwargs):
    """Many leads and complex parameters, so that time reversal symmetry is broken."""
    rng = np.random.default_rng(seed)
    hsingle = rng.normal(size=(nsingle, nsingle)) + 1j * rng.normal(size=(nsingle, nsingle))
    tleads = 0.2 * (rng.normal(size=(nleads, nsingle)) + 1j * rng.normal(size=(nleads, nsingle)))
    mulst = rng.normal(size=nleads)
    tlst = rng.uniform(0.1, 0.5, size=nleads) if tlst is None else tlst
    return make_system(kerntype, hsingle + hsingle.conj().T, tleads, mulst, tlst, **kwargs)


def make_serial_dot(kerntype, hopping, gamma_l=1.0, gamma_r=0.2, tlst=(0.1, 0.2)):
    """Serial double dot. Its exceptional point is at hopping = |gamma_l-gamma_r|/4."""
    hsingle = [[0.1, hopping], [hopping, 0.1]]
    tleads = np.diag(np.sqrt([gamma_l / (2 * pi), gamma_r / (2 * pi)]))
    return make_system(kerntype, hsingle, tleads, [0.3, -0.3], tlst)


def make_double_dot(kerntype, **kwargs):
    """Without other parameters, the bandwidth is infinite."""
    par = dict(
        nsingle=2,
        hsingle={(0, 0): 0.1, (1, 1): 0.2, (0, 1): 0.3},
        nleads=2,
        tleads={(0, 0): 0.2, (1, 1): 0.1},
        mulst=[0.5, -0.5],
        tlst=[0.1, 0.1],
        dband=50.0,
        itype=3,
    )
    par.update(kwargs)
    return qmeq.Builder(kerntype=kerntype, **par)


def integrate(system):
    """
    Integrates the transmission over the energy with the trapezoidal rule,
    which converges exponentially for these integrands.
    """
    egrid, step = np.linspace(-40, 40, 4001, retstep=True)
    trans = system.transmission(egrid)
    fct = np.array([fermi(egrid, mu, temp) for mu, temp in zip(system.mulst, system.tlst)])
    current = np.sum(trans * (fct[:, None] - fct), axis=1) / (2 * pi)
    return step * current.sum(axis=-1), step * (egrid * current).sum(axis=-1)


def make_lead_functions(system, energy):
    """
    Integrals of the densities of states of the leads divided by energy-x+i0, which multiply the tunneling amplitudes
    in the self-energy. The imaginary part is the density of states multiplied by -pi.
    """
    functions = np.full((system.nleads, len(energy)), -1j * pi)
    if system.itype != 3:
        dmin, dmax = system.leads.dlst.T[..., None]
        functions[(energy < dmin) | (energy > dmax)] = 0
        functions += np.log(abs((energy - dmin) / (energy - dmax)))
    for lead, dos in system.lead_dos.items():
        if isinstance(dos, FittedDensity):
            # Only make_semicircle() is used
            arg = energy / dos.dmax + 0j
            functions[lead] = pi * (arg - 1j * np.sqrt(1 - arg) * np.sqrt(1 + arg))
        else:
            functions[lead] = pi * dos.width / (energy - dos.center + 1j * dos.width)
    return functions


@cache
def make_semicircle(dband):
    """Density of states of a lead, which is a chain of sites."""
    return FittedDensity(lambda energy: np.sqrt(1 - (energy / dband) ** 2), -dband, dband)


def make_green_amplitudes(system, energy):
    """Green's function, and its product with the tunneling amplitudes, from the energy dependent self-energy."""
    hsingle = make_hsingle_mtr(system.hsingle, system.nsingle, complex).T
    tleads = system.leads.tleads_array
    self_energy = np.einsum('le,li,lj->eij', make_lead_functions(system, energy), tleads, tleads.conj())
    green = np.linalg.inv(energy[:, None, None] * np.eye(system.nsingle) - hsingle - self_energy)
    return green, green @ tleads.T


def integrate_bands(system, npoints=1001):
    """
    Integrates the currents and the density matrix over the energy, if the bandwidth of all leads is finite.

    The function tanh(pi/2*sinh(x)) between the band edges gives exponential convergence also for the logarithmic
    singularities at these edges.
    """
    xgrid, step = np.linspace(-3, 3, npoints, retstep=True)
    arg = pi / 2 * np.sinh(xgrid)
    edges = np.unique(system.leads.dlst)[:, None]
    center, half = (edges[1:] + edges[:-1]) / 2, (edges[1:] - edges[:-1]) / 2
    egrid = (center + half * np.tanh(arg)).ravel()
    weights = (half * step * pi / 2 * np.cosh(xgrid) / np.cosh(arg) ** 2).ravel()

    _, amp = make_green_amplitudes(system, egrid)
    dos = -make_lead_functions(system, egrid).imag / pi
    fct = np.array([fermi(egrid, mu, temp) for mu, temp in zip(system.mulst, system.tlst)])
    trans = 2 * pi * dos[:, None] * dos * abs(np.einsum('li,eim->lme', system.leads.tleads_array.conj(), amp)) ** 2
    current = np.sum(trans * (fct[:, None] - fct), axis=1)
    dm_single = np.einsum('eil,ejl,le->ij', amp, amp.conj(), dos * fct * weights)
    return current @ weights, current @ (egrid * weights), dm_single


def assert_same_results(system, system_ref, atol=EPS):
    system.solve()
    system_ref.solve()
    for attr in [*CURRENTS, 'dm_single']:
        assert_allclose(getattr(system, attr), getattr(system_ref, attr), rtol=0, atol=atol)


# ---------------------------------------------------------------------------------------------------
# Energy-resolved functions
# ---------------------------------------------------------------------------------------------------
def test_transmission_trace_formula(kerntype):
    system = make_random_system(kerntype, 4, 5)
    egrid = np.linspace(-3, 3, 6)
    trans = system.transmission(egrid)
    assert trans.shape == (5, 5, 6)
    assert system.transmission(0.3).shape == (5, 5)
    assert_allclose(system.transmission(egrid.reshape(2, 3)), trans.reshape(5, 5, 2, 3), rtol=0, atol=EPS)

    green = system.green_function(egrid)
    assert green.shape == (6, 4, 4)
    tleads = system.leads.tleads_array
    gamma = 2 * pi * np.einsum('li,lj->lij', tleads, tleads.conj())
    trace = np.einsum('aij,ejk,bkl,eil->abe', gamma, green, gamma, green.conj()).real
    offdiag = ~np.eye(5, dtype=bool)
    assert_allclose(trans[offdiag], trace[offdiag], rtol=0, atol=EPS)

    # Conservation of particles, and no currents in equilibrium
    assert_allclose(trans.sum(axis=0), 1, rtol=0, atol=EPS)
    assert_allclose(trans.sum(axis=1), 1, rtol=0, atol=EPS)


def test_transmission_time_reversal(kerntype):
    system = make_random_system(kerntype, 3, 3)
    trans = system.transmission(0.2)
    assert abs(trans[0, 1] - trans[1, 0]) > 1e-4
    # Reversed magnetic field
    system.change(
        hsingle={key: np.conj(value) for key, value in system.hsingle.items()},
        tleads={key: np.conj(value) for key, value in system.tleads.items()},
    )
    assert_allclose(system.transmission(0.2), trans.T, rtol=0, atol=EPS)


def test_transmission_few_energies(kerntype):
    # For a few energies and many levels, the transmission is calculated without the levels
    system, system_ref = make_random_system(kerntype, 60, 2), make_random_system(kerntype, 60, 2)
    system_ref.solve()
    nenergies = system.funcp.landauer_buttiker.max_linear_solve_energies
    egrid = np.linspace(-1, 1, nenergies)
    assert_allclose(system.transmission(egrid), system_ref.transmission(egrid), rtol=0, atol=EPS)
    assert not system.appr.has_levels
    # All energies are counted for the same Hamiltonian
    system.change(hsingle={(0, 0): 0.5})
    system.transmission(egrid)
    assert not system.appr.has_levels
    system.transmission(0.1)
    assert system.appr.has_levels


def test_transmission_few_energies_decoupled_level(kerntype):
    # The equations are singular at the energies of the decoupled levels, here for all levels except the first one
    tleads = np.zeros((2, 60))
    tleads[:, 0] = 0.1
    system = make_system(kerntype, 0.5 * np.eye(60), tleads, [0, 0], [0.1, 0.1])
    assert_allclose(system.transmission(0.5), [[0, 1], [1, 0]], rtol=0, atol=EPS)
    assert system.appr.has_levels


def test_transmission_few_energies_degenerate_levels(kerntype):
    # One combination of the two levels at the energy 0.3 is decoupled from the lead. The equations are not exactly
    # singular there, but the rounding errors can be large
    for seed in range(200):
        rng = np.random.default_rng(seed)
        hsingle = np.diag([0.3, 0.3, *rng.normal(size=4)])
        tleads = 0.3 * (rng.normal(size=(1, 6)) + 1j * rng.normal(size=(1, 6)))
        system = make_system(kerntype, hsingle, tleads, [0], [0.1])
        system.funcp.landauer_buttiker.min_linear_solve_levels = 1
        # All electrons are reflected to the same lead
        assert_allclose(system.transmission([0.1, 0.3]), 1, rtol=0, atol=EPS)


# ---------------------------------------------------------------------------------------------------
# Currents and density matrix
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('nsingle, nleads', [(1, 2), (2, 3), (4, 5), (3, 1), (8, 12)])
def test_currents_integrals(kerntype, nsingle, nleads):
    system = make_random_system(kerntype, nsingle, nleads, seed=nsingle)
    system.solve()
    assert system.success
    current, energy_current = integrate(system)
    assert_allclose(system.current, current, rtol=0, atol=EPS)
    assert_allclose(system.energy_current, energy_current, rtol=0, atol=EPS)
    assert_allclose(system.heat_current, energy_current - system.mulst * current, rtol=0, atol=EPS)
    assert_allclose(system.current.sum(), 0, atol=EPS)
    assert_allclose(system.energy_current.sum(), 0, atol=EPS)


def test_density_matrix_integral(kerntype):
    system = make_random_system(kerntype, 3, 4)
    system.solve()
    # The integrand decays as 1/E^2. Use E = tan(x) for the infinite range
    xgrid, step = np.linspace(-pi / 2, pi / 2, 200002, retstep=True)
    xgrid = 0.5 * (xgrid[1:] + xgrid[:-1])
    egrid = np.tan(xgrid)
    amp = system.green_function(egrid) @ system.leads.tleads_array.T
    fct = np.array([fermi(egrid, mu, temp) for mu, temp in zip(system.mulst, system.tlst)])
    dm_single = step * np.einsum('eil,ejl,le->ij', amp, amp.conj(), fct / np.cos(xgrid) ** 2)
    assert_allclose(system.dm_single, dm_single, rtol=0, atol=1e-8)

    # Equilibrium with a filled band
    system.change(mulst=[1e9] * 4)
    system.solve()
    assert_allclose(system.dm_single, np.eye(3), rtol=0, atol=1e-8)
    assert_allclose(system.current, 0, atol=1e-8)


def test_zero_temperature(kerntype):
    eps, mul, mur, gamma_l, gamma_r = 0.2, 0.5, -0.4, 0.3, 0.7
    tleads = np.sqrt(np.array([[gamma_l], [gamma_r]]) / (2 * pi))
    gamma = gamma_l + gamma_r
    system = make_system(kerntype, [[eps]], tleads, [mul, mur], [0, 0])
    system.solve()

    xl, xr = 2 * (mul - eps) / gamma, 2 * (mur - eps) / gamma
    current = gamma_l * gamma_r / (pi * gamma) * (np.arctan(xl) - np.arctan(xr))
    energy_current = eps * current + gamma_l * gamma_r / (4 * pi) * np.log((1 + xl**2) / (1 + xr**2))
    occupation = 0.5 + (gamma_l * np.arctan(xl) + gamma_r * np.arctan(xr)) / (pi * gamma)
    assert_allclose(system.current, [current, -current], rtol=0, atol=EPS)
    assert_allclose(system.energy_current, [energy_current, -energy_current], rtol=0, atol=EPS)
    assert_allclose(system.dm_single, [[occupation]], rtol=0, atol=EPS)

    # Low temperatures approach this limit
    system_low = make_system(kerntype, [[eps]], tleads, [mul, mur], [1e-7, 1e-7])
    assert_same_results(system_low, system)


@pytest.mark.parametrize('temp', [1e-300, 1e-8, 1e-2, 0.05, 0.3, 1.0, 1e3])
def test_occupation(kerntype, temp):
    # The occupation of one level is given by the digamma function
    width, mulst = 0.6, np.linspace(-3, 3, 61)
    system = make_system(kerntype, [[0.0]], [[np.sqrt(width / (2 * pi))]], [0], [temp])
    occupation = []
    for mu in mulst:
        system.change(mulst={0: mu})
        system.solve()
        occupation.append(system.dm_single[0, 0].real)
    arg = 0.5 + (0.5 * width - 1j * mulst) / (2 * pi * temp) if temp > 1e-9 else None
    occupation_ref = 0.5 + (np.arctan(2 * mulst / width) if arg is None else -psi(arg).imag) / pi
    assert_allclose(occupation, occupation_ref, rtol=0, atol=1e-14)


def test_many_levels(kerntype):
    # The number of the many-body states 2**100 is much larger than any C integer
    nsingle, hopping = 100, 1.0
    hsingle = hopping * (np.eye(nsingle, k=1) + np.eye(nsingle, k=-1))
    tleads = np.zeros((2, nsingle))
    # An ideal chain between leads, which are the same as the chain at the energy 0
    tleads[0, 0] = tleads[1, -1] = np.sqrt(hopping / pi)
    system = make_system(kerntype, hsingle, tleads, [1e-3, -1e-3], [0, 0])
    system.solve()
    assert_allclose(system.current, [1e-3 / pi, -1e-3 / pi], rtol=1e-3)
    assert_allclose(np.trace(system.dm_single), nsingle / 2, rtol=0, atol=1e-3)


# ---------------------------------------------------------------------------------------------------
# Exceptional points and decoupled levels
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('tlst', [(0.1, 0.2), (0.0, 0.0)])
def test_exceptional_point(kerntype, tlst):
    # The effective Hamiltonian cannot be diagonalized
    system = make_serial_dot(kerntype, 0.2, tlst=tlst)
    system.solve()
    assert system.appr.is_exceptional

    # The average over two close points, where it can be diagonalized
    step = 1e-4
    systems = [make_serial_dot(kerntype, hopping, tlst=tlst) for hopping in (0.2 - step, 0.2 + step)]
    for system_close in systems:
        system_close.solve()
        assert not system_close.appr.is_exceptional
    for attr in [*CURRENTS, 'dm_single']:
        average = 0.5 * (getattr(systems[0], attr) + getattr(systems[1], attr))
        assert_allclose(getattr(system, attr), average, rtol=0, atol=1e-7)

    if tlst[0] > 0:
        current, energy_current = integrate(system)
        assert_allclose(system.current, current, rtol=0, atol=EPS)
        assert_allclose(system.energy_current, energy_current, rtol=0, atol=EPS)
    assert_allclose(system.transmission(0.4).sum(axis=0), 1, rtol=0, atol=EPS)


@pytest.mark.parametrize('seed', range(5))
def test_exceptional_methods(kerntype, seed):
    # The methods for exceptional points have to give the same results for any other parameters
    tlst = [0.0, 0.2, 0.3]
    system_ref = make_random_system(kerntype, 4, 3, seed=seed, tlst=tlst)
    system_ref.solve()
    assert not system_ref.appr.is_exceptional
    system = make_random_system(kerntype, 4, 3, seed=seed, tlst=tlst)
    system.funcp.landauer_buttiker.max_condition_number = 0
    system.solve()
    assert system.appr.is_exceptional
    assert_same_results(system, system_ref)
    egrid = np.linspace(-1, 1, 3)
    assert_allclose(system.transmission(egrid), system_ref.transmission(egrid), rtol=0, atol=EPS)


@pytest.mark.parametrize('max_cond', [0, 1e3])
def test_decoupled_level(kerntype, max_cond):
    # Both levels couple to the leads with the same ratio, so one of their superpositions is decoupled
    energy = 0.2
    amplitudes = np.array([[0.1], [0.2]])
    system = make_system(kerntype, energy * np.eye(2), amplitudes * [1, 1], [0.5, -0.5], [0.1, 0.2])
    single = make_system(kerntype, [[energy]], amplitudes * np.sqrt(2), [0.5, -0.5], [0.1, 0.2])
    for dot in (system, single):
        dot.funcp.landauer_buttiker.max_condition_number = max_cond
        dot.solve()

    assert system.appr.ndecoupled == 1
    assert single.appr.ndecoupled == 0
    assert_allclose(system.current, single.current, rtol=0, atol=EPS)
    assert_allclose(system.energy_current, single.energy_current, rtol=0, atol=EPS)
    assert_allclose(system.dm_single, single.dm_single[0, 0] / 2 * np.ones((2, 2)), rtol=0, atol=EPS)
    assert_allclose(system.transmission(energy), single.transmission(energy), rtol=0, atol=EPS)


def test_decoupled_level_at_exceptional_point(kerntype):
    serial = make_serial_dot(kerntype, 0.2)
    serial.solve()
    hsingle = np.array([[0.1, 0.2, 0.0], [0.2, 0.1, 0.0], [0.0, 0.0, 0.05]])
    tleads = np.hstack([serial.leads.tleads_array.real, np.zeros((2, 1))])
    # Mix the levels
    rot = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    system = make_system(kerntype, rot @ hsingle @ rot.T, tleads @ rot.T, serial.mulst, serial.tlst)
    system.solve()

    assert system.appr.is_exceptional
    assert system.appr.ndecoupled == 1
    assert_allclose(system.current, serial.current, rtol=0, atol=1e-9)
    assert_allclose(system.energy_current, serial.energy_current, rtol=0, atol=1e-9)
    dm_single = rot.T @ system.dm_single @ rot
    assert_allclose(dm_single[:2, :2], serial.dm_single, rtol=0, atol=1e-6)
    assert_allclose(dm_single[2], 0, atol=1e-6)


def test_no_coupling(kerntype):
    system = make_system(kerntype, np.diag([0.1, 0.2]), np.zeros((3, 2)), [1, 0, -1], [0.1, 0.1, 0.0])
    system.solve()
    assert system.appr.ndecoupled == 2
    assert_allclose(system.current, 0, atol=EPS)
    assert_allclose(system.dm_single, 0, atol=EPS)
    assert_allclose(system.transmission(0.1), np.eye(3), atol=EPS)


def test_decoupled_warning(kerntype, capsys):
    system = make_double_dot(kerntype, hsingle={}, tleads={(0, 0): 0.1, (0, 1): 0.1, (1, 0): 0.1, (1, 1): 0.1})
    capsys.readouterr()
    system.solve()
    assert 'decoupled' in capsys.readouterr().out
    system.solve()
    assert capsys.readouterr().out == ''
    assert system.success


# ---------------------------------------------------------------------------------------------------
# Density of states of the leads
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('max_cond', [0, 1e3])
def test_lead_dos(kerntype, max_cond):
    # For max_cond=0 the methods for exceptional points are used. Two of the leads have infinite bandwidth
    system = make_random_system(kerntype, 3, 4)
    system.funcp.landauer_buttiker.max_condition_number = max_cond
    system.lead_dos = {0: Lorentzian(0.3, 0.5), 2: Lorentzian(-1.0, 3.0)}
    system.solve()
    assert system.dm_single.shape == (3, 3)

    egrid = np.linspace(-3, 3, 6)
    green, amp = make_green_amplitudes(system, egrid)
    assert_allclose(system.green_function(egrid), green, rtol=0, atol=EPS)
    dos = -make_lead_functions(system, egrid).imag / pi
    trans = 4 * pi**2 * dos[:, None] * dos * abs(np.einsum('li,eim->lme', system.leads.tleads_array.conj(), amp)) ** 2
    offdiag = ~np.eye(4, dtype=bool)
    assert_allclose(system.transmission(egrid)[offdiag], trans[offdiag], rtol=0, atol=EPS)
    assert_allclose(system.transmission(egrid).sum(axis=0), 1, rtol=0, atol=EPS)

    current, energy_current = integrate(system)
    assert_allclose(system.current, current, rtol=0, atol=EPS)
    assert_allclose(system.energy_current, energy_current, rtol=0, atol=EPS)

    # The integrand decays as 1/E^2. Use E = tan(x) for the infinite range
    xgrid, step = np.linspace(-pi / 2, pi / 2, 100002, retstep=True)
    xgrid = 0.5 * (xgrid[1:] + xgrid[:-1])
    egrid = np.tan(xgrid)
    _, amp = make_green_amplitudes(system, egrid)
    dos = -make_lead_functions(system, egrid).imag / pi
    fct = np.array([fermi(egrid, mu, temp) for mu, temp in zip(system.mulst, system.tlst)])
    dm_single = step * np.einsum('eil,ejl,le->ij', amp, amp.conj(), dos * fct / np.cos(xgrid) ** 2)
    assert_allclose(system.dm_single, dm_single, rtol=0, atol=1e-8)


def test_lead_dos_wide(kerntype):
    # A wide density of states is the same as infinite bandwidth, with corrections proportional to 1/width
    system, system_wide = make_double_dot(kerntype), make_double_dot(kerntype)
    system_wide.lead_dos = dict.fromkeys(range(2), Lorentzian(0.0, 1e8))
    assert_same_results(system_wide, system, atol=1e-8)


@pytest.mark.parametrize('itype, rtol', [(3, 1e-9), (0, 1e-5)])
@pytest.mark.parametrize('gamma, max_cond', [(1e-6, 1e3), (1e-12, 1e3), (1e-6, 0)])
def test_lead_dos_weak_coupling(kerntype, gamma, max_cond, itype, rtol):
    # The relative rounding errors have to be small also for weak tunneling
    energy, mulst, tlst = 0.3, [0.5, -0.5, 0.1], [0.1, 0.2, 0.3]
    lead_dos = {0: Lorentzian(-1.0, 2.0), 1: Lorentzian(0.0, 1e3)}
    tleads = np.sqrt(gamma / (2 * pi)) * np.ones((3, 1))
    system = make_system(kerntype, [[energy]], tleads, mulst, tlst, lead_dos=lead_dos, itype=itype, dband=5)
    system.funcp.landauer_buttiker.max_condition_number = max_cond
    system.solve()
    # The rates between the level and the leads
    rates = -gamma / pi * make_lead_functions(system, np.array([energy]))[:, 0].imag
    occupations = np.array([fermi(energy, mu, temp) for mu, temp in zip(mulst, tlst)])
    current = rates * (occupations - rates @ occupations / rates.sum())
    assert_allclose(system.current, current, rtol=1e2 * gamma + rtol)
    assert_allclose(system.energy_current, energy * current, rtol=1e2 * gamma + rtol)


def test_lead_dos_many_leads(kerntype):
    # Many leads with the same parameters are the same as two leads with stronger tunneling
    lead_dos = dict.fromkeys(range(50), Lorentzian(0.1, 0.5))
    system = make_system(kerntype, [[0.2]], [[0.2], [0.2]], [0.5, -0.5], [0.1, 0.2])
    system.lead_dos = {0: lead_dos[0], 1: lead_dos[1]}
    system.solve()
    mulst, tlst = np.repeat([0.5, -0.5], 25), np.repeat([0.1, 0.2], 25)
    system_many = make_system(kerntype, [[0.2]], np.full((50, 1), 0.04), mulst, tlst, lead_dos=lead_dos)
    system_many.solve()
    assert_allclose(system_many.current, np.repeat(system.current / 25, 25), rtol=0, atol=EPS)
    assert_allclose(system_many.dm_single, system.dm_single, rtol=0, atol=EPS)


def test_lead_dos_decoupled_level(kerntype):
    lead_dos = {0: Lorentzian(0.1, 0.7)}
    amplitudes = np.array([[0.1], [0.2]])
    system = make_system(kerntype, 0.2 * np.eye(2), amplitudes * [1, 1], [0.5, -0.5], [0.1, 0.2], lead_dos=lead_dos)
    system.solve()
    assert system.appr.ndecoupled == 1
    single = make_system(kerntype, [[0.2]], amplitudes * np.sqrt(2), [0.5, -0.5], [0.1, 0.2], lead_dos=lead_dos)
    single.solve()
    assert_allclose(system.current, single.current, rtol=0, atol=EPS)
    assert_allclose(system.dm_single, single.dm_single[0, 0] / 2 * np.ones((2, 2)), rtol=0, atol=EPS)


def test_lead_dos_change(kerntype):
    lead_dos = {1: Lorentzian(0.1, 0.5)}
    system, system_ref = make_double_dot(kerntype), make_double_dot(kerntype, lead_dos=lead_dos)
    system.solve()
    current = system.current.copy()
    system.lead_dos = lead_dos
    assert_same_results(system, system_ref)
    assert abs(system.current[0] - current[0]) > 1e-3
    system.lead_dos = {}
    system.solve()
    assert_allclose(system.current, current, rtol=0, atol=1e-15)


def test_lead_dos_symmetry_spin(kerntype):
    lead_dos = {1: Lorentzian(0.1, 0.5)}
    system = make_double_dot(kerntype, lead_dos=lead_dos)
    system.solve()
    system_spin = make_double_dot(
        kerntype, nsingle=4, nleads=4, mulst={0: 0.5, 1: -0.5}, tlst={0: 0.1, 1: 0.1}, dband={},
        symmetry='spin', lead_dos=lead_dos,
    )  # fmt: skip
    system_spin.solve()
    assert_allclose(system_spin.current, np.tile(system.current, 2), rtol=0, atol=EPS)
    assert_allclose(system_spin.dm_single, np.kron(np.eye(2), system.dm_single), rtol=0, atol=EPS)


def test_lead_dos_wrong_parameters(kerntype):
    lead_dos = {0: Lorentzian(0.0, 1.0)}
    with pytest.raises(IndexError, match='no lead 2 for lead_dos'):
        make_double_dot(kerntype, lead_dos={2: Lorentzian(0.0, 1.0)})
    # The other approaches cannot use it
    with pytest.raises(ValueError, match="kerntype='Pauli' does not support lead_dos"):
        make_double_dot('Pauli', lead_dos=lead_dos)
    system = make_double_dot('py1vN')
    with pytest.raises(ValueError, match="kerntype='py1vN' does not support lead_dos"):
        system.lead_dos = lead_dos
    system = make_double_dot(kerntype, lead_dos=lead_dos)
    with pytest.raises(ValueError, match="kerntype='Pauli' does not support lead_dos"):
        system.kerntype = 'Pauli'
    assert system.kerntype == kerntype
    system.lead_dos = {}
    system.kerntype = 'Pauli'
    system.solve()


@pytest.mark.parametrize('max_cond', [0, 1e3])
def test_lead_dos_fitted(kerntype, max_cond):
    # For max_cond=0 the methods for exceptional points are used. The lead 1 has a sharp band
    lead_dos = {0: make_semicircle(8.0), 2: make_semicircle(10.0)}
    system = make_random_system(kerntype, 3, 3, itype=0, dband=[8, 9, 10], lead_dos=lead_dos)
    system.funcp.landauer_buttiker.max_condition_number = max_cond
    system.solve()
    current, energy_current, dm_single = integrate_bands(system)
    assert_allclose(system.current, current, rtol=0, atol=1e-5)
    assert_allclose(system.energy_current, energy_current, rtol=0, atol=1e-5)
    assert_allclose(system.dm_single, dm_single, rtol=0, atol=1e-5)


def test_lead_dos_fitted_Lorentzians(kerntype):
    # A sum of Lorentzians is the same as one lead for each of them with the same chemical potential and temperature
    def density(energy):
        return 0.7 / (1 + (energy - 0.5) ** 2) + 1.3 / (1 + (energy + 1) ** 2 / 4)

    lead_dos = {0: Lorentzian(0.5, 1.0), 1: Lorentzian(-1.0, 2.0)}
    tleads, tleads_ref = [[0.2], [0.3]], [[0.2 * np.sqrt(0.7)], [0.2 * np.sqrt(1.3)], [0.3]]
    system_ref = make_system(kerntype, [[0.2]], tleads_ref, [0.5, 0.5, -0.5], [0.1, 0.1, 0.2], lead_dos=lead_dos)
    system_ref.solve()
    lead_dos = {0: FittedDensity(density, -200, 200)}
    system = make_system(kerntype, [[0.2]], tleads, [0.5, -0.5], [0.1, 0.2], lead_dos=lead_dos)
    system.solve()
    current, energy_current = system_ref.current, system_ref.energy_current
    assert_allclose(system.current, [current[0] + current[1], current[2]], rtol=0, atol=1e-6)
    assert_allclose(system.energy_current, [energy_current[0] + energy_current[1], energy_current[2]], atol=1e-6)
    assert_allclose(system.dm_single, system_ref.dm_single, rtol=0, atol=1e-6)


# ---------------------------------------------------------------------------------------------------
# Bandwidth of the leads
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('max_cond', [0, 1e3])
@pytest.mark.parametrize('dband, atol', [([(-8, 8), (-6, 9), (-10, 7)], 1e-5), ([4, 4, 5], 1e-3)])
def test_band(kerntype, dband, atol, max_cond):
    # For max_cond=0 the methods for exceptional points are used. The last bands end close to the levels
    system = make_random_system(kerntype, 3, 3, itype=0, dband=dband)
    system.funcp.landauer_buttiker.max_condition_number = max_cond
    system.solve()
    current, energy_current, dm_single = integrate_bands(system)
    assert_allclose(system.current, current, rtol=0, atol=atol)
    assert_allclose(system.energy_current, energy_current, rtol=0, atol=atol)
    assert_allclose(system.dm_single, dm_single, rtol=0, atol=atol)
    egrid = np.linspace(-3, 3, 6)
    green, _ = make_green_amplitudes(system, egrid)
    assert_allclose(system.green_function(egrid), green, rtol=0, atol=10 * atol)


def test_band_wide(kerntype):
    # The corrections to infinite bandwidth are proportional to 1/dband
    system, system_wide = make_double_dot(kerntype), make_double_dot(kerntype, itype=0, dband=1e6)
    assert_same_results(system_wide, system, atol=1e-7)


@pytest.mark.parametrize('dband', [{}, 0.0, np.inf])
def test_band_infinite(kerntype, dband):
    system, system_ref = make_double_dot(kerntype, itype=0, dband=dband), make_double_dot(kerntype)
    assert_same_results(system, system_ref, atol=0)
    assert system.appr.nstates == system.nsingle


@pytest.mark.parametrize('is_fitted', [False, True])
def test_band_many_leads(kerntype, is_fitted):
    # Many leads with the same parameters are the same as two leads with stronger tunneling
    lead_dos = dict.fromkeys(range(8), make_semicircle(5.0)) if is_fitted else {}
    system = make_system(kerntype, [[0.2]], [[0.2], [0.2]], [0.5, -0.5], [0.1, 0.2], itype=0, dband=5)
    system.lead_dos = {lead: dos for lead, dos in lead_dos.items() if lead < 2}
    system.solve()
    mulst, tlst, tleads = np.repeat([0.5, -0.5], 4), np.repeat([0.1, 0.2], 4), np.full((8, 1), 0.1)
    system_many = make_system(kerntype, [[0.2]], tleads, mulst, tlst, itype=0, dband=5, lead_dos=lead_dos)
    system_many.solve()
    assert not system_many.appr.is_exceptional
    assert_allclose(system_many.current, np.repeat(system.current / 4, 4), rtol=0, atol=1e-7)
    assert_allclose(system_many.dm_single, system.dm_single, rtol=0, atol=1e-7)


def test_band_change(kerntype):
    system, system_ref = make_double_dot(kerntype, itype=0), make_double_dot(kerntype, itype=0, dband=[2, 3])
    system.solve()
    current = system.current.copy()
    system.dband = [2, 3]
    assert_same_results(system, system_ref)
    assert abs(system.current[0] - current[0]) > 1e-5
    # A density of states replaces the band of its lead
    lead_dos = {0: Lorentzian(0.1, 0.5), 1: Lorentzian(0.0, 2.0)}
    system.lead_dos = lead_dos
    assert_same_results(system, make_double_dot(kerntype, lead_dos=lead_dos))
    system.lead_dos = {}
    system.itype = 3
    assert_same_results(system, make_double_dot(kerntype))


def test_band_symmetry_spin(kerntype):
    system = make_double_dot(kerntype, itype=0, dband=[2, 3])
    system.solve()
    system_spin = make_double_dot(
        kerntype, nsingle=4, nleads=4, mulst={0: 0.5, 1: -0.5}, tlst={0: 0.1, 1: 0.1}, dband={0: 2, 1: 3},
        symmetry='spin', itype=0,
    )  # fmt: skip
    system_spin.solve()
    assert_allclose(system_spin.current, np.tile(system.current, 2), rtol=0, atol=1e-7)
    assert_allclose(system_spin.dm_single, np.kron(np.eye(2), system.dm_single), rtol=0, atol=1e-7)


@pytest.mark.parametrize('max_cond', [0, 1e3])
@pytest.mark.parametrize('energy', [-3.0, 3.0])
def test_band_outside_warning(kerntype, energy, max_cond, capsys):
    # The second level is outside the bandwidths of both leads
    hsingle = {(0, 0): 0.1, (1, 1): energy}
    system = make_double_dot(kerntype, hsingle=hsingle, tleads={(0, 0): 0.1, (1, 0): 0.1, (1, 1): 0.1}, itype=0)
    system.funcp.landauer_buttiker.max_condition_number = max_cond
    capsys.readouterr()
    system.solve()
    assert capsys.readouterr().out == ''
    system.dband = [2, 2.5]
    system.solve()
    assert 'outside the bandwidths of the leads' in capsys.readouterr().out
    assert_allclose(system.appr.outside_weight, 1, rtol=0, atol=2e-2)
    system.solve()
    assert capsys.readouterr().out == ''
    # The same for a function, which is zero at the energy of the level
    system.lead_dos = dict.fromkeys(range(2), make_semicircle(2.0))
    system.solve()
    assert_allclose(system.appr.outside_weight, 1, rtol=0, atol=2e-2)


@pytest.mark.parametrize('dband', [[(1, -1), 1], [(2, 2), 1], [(-np.inf, 5), 1], [(-1, np.nan), 1]])
def test_band_wrong_parameters(kerntype, dband):
    with pytest.raises(ValueError, match='band edges'):
        make_double_dot(kerntype, itype=0, dband=dict(enumerate(dband))).solve()


# ---------------------------------------------------------------------------------------------------
# Comparison with the other approaches
# ---------------------------------------------------------------------------------------------------
def test_weak_coupling(kerntype):
    # Three levels with a magnetic flux, coupled to three leads.
    # The direction of the complex hoppings in hsingle has to be the same as in the other approaches
    gamma = 1e-5
    tun = np.sqrt(gamma / (2 * pi))
    par = dict(
        nsingle=3,
        hsingle={(0, 0): 0.0, (1, 1): 0.1, (2, 2): -0.1, (0, 1): -0.3 * np.exp(0.7j), (1, 2): -0.3, (0, 2): -0.3},
        nleads=3,
        tleads={(0, 0): tun, (1, 1): tun, (2, 2): tun, (0, 1): 0.5j * tun},
        mulst=[0.2, -0.2, 0.05],
        tlst=[0.1, 0.2, 0.15],
        dband=1e3,
    )
    system = qmeq.Builder(kerntype=kerntype, itype=3, **par)
    system.solve()
    system_ref = qmeq.Builder(kerntype='Pauli', itype=3, **par)
    system_ref.solve()
    for attr in CURRENTS:
        assert_allclose(getattr(system, attr) / gamma, getattr(system_ref, attr) / gamma, rtol=0, atol=1e-4)


def test_2vN(kerntype):
    # Without interaction, 2vN approach is exact
    tun = np.sqrt(1 / (2 * pi))
    par = dict(
        nsingle=2,
        hsingle={(0, 0): 0.5, (1, 1): -0.3, (0, 1): 0.4},
        nleads=3,
        tleads={(0, 0): tun, (1, 1): tun, (2, 0): 0.6 * tun},
        mulst=[1, -1, 0.2],
        tlst=[1, 0.5, 1],
        dband=60,
    )
    system = qmeq.Builder(kerntype=kerntype, **par)
    system.solve()
    system_ref = qmeq.Builder(kerntype='2vN', kpnt=512, **par)
    system_ref.solve(niter=7)
    assert_allclose(system.current, system_ref.current, rtol=0, atol=5e-4)
    assert_allclose(system.energy_current, system_ref.energy_current, rtol=0, atol=5e-4)


# ---------------------------------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------------------------------
def test_symmetry_spin(kerntype):
    system = make_double_dot(kerntype)
    system.solve()
    system_spin = make_double_dot(
        kerntype, nsingle=4, nleads=4,
        mulst={0: 0.5, 1: -0.5}, tlst={0: 0.1, 1: 0.1}, dband={}, symmetry='spin',
    )  # fmt: skip
    system_spin.solve()
    assert_allclose(system_spin.current, np.tile(system.current, 2), rtol=0, atol=EPS)
    assert_allclose(system_spin.dm_single, np.kron(np.eye(2), system.dm_single), rtol=0, atol=EPS)


def test_herm_hs(kerntype):
    system = make_double_dot(kerntype, hsingle={(0, 0): 0.1, (0, 1): 0.1j})
    system.solve()
    system_full = make_double_dot(kerntype, hsingle={(0, 0): 0.1, (0, 1): 0.1j, (1, 0): -0.1j}, herm_hs=False)
    system_full.solve()
    assert_allclose(system_full.dm_single, system.dm_single, rtol=0, atol=EPS)


def test_change(kerntype):
    system = make_double_dot(kerntype)
    system.solve()
    system.change(hsingle={(0, 1): 0.1}, tleads={(0, 0): 0.4}, mulst={0: 0.7}, tlst={1: 0.3})
    system.add(hsingle={(0, 0): 0.05})
    system_ref = make_double_dot(
        kerntype, hsingle={(0, 0): 0.15, (1, 1): 0.2, (0, 1): 0.1}, tleads={(0, 0): 0.4, (1, 1): 0.1},
        mulst=[0.7, -0.5], tlst=[0.1, 0.3],
    )  # fmt: skip
    assert_same_results(system, system_ref)

    current = system.current
    system.kerntype = 'Pauli'
    system.solve()
    assert abs(system.current[0] - current[0]) > 1e-4
    system.kerntype = kerntype
    assert system.current is None and system.dm_single is None and not system.success
    assert_same_results(system, system_ref)


def test_solve_steps(kerntype):
    system = make_double_dot(kerntype)
    system.solve(masterq=False)
    assert system.current is None and system.dm_single is None
    assert system.appr.has_levels
    system.solve(currentq=False)
    assert abs(system.dm_single[0, 0]) > 0.1
    assert system.current.tolist() == [0, 0]
    system.solve()
    current = system.current.copy()
    assert current[0] > 1e-3
    # The old levels are used for qdq=False
    system.change(hsingle={(0, 1): 0.1})
    system.solve(qdq=False)
    assert_allclose(system.current, current, rtol=0, atol=1e-15)
    system.solve()
    assert abs(system.current[0] - current[0]) > 1e-3


def test_keep_levels(kerntype):
    system = make_double_dot(kerntype)
    system.solve()
    vals = system.appr.vals
    # The levels do not depend on the chemical potentials and temperatures
    system.change(mulst={0: 0.7}, tlst={1: 0.3})
    system_ref = make_double_dot(kerntype, mulst=[0.7, -0.5], tlst=[0.1, 0.3])
    assert_same_results(system, system_ref, atol=1e-15)
    assert system.appr.vals is vals
    # The transmission is calculated for the new levels, and dm_single belongs to the last call of solve()
    system.change(hsingle={(0, 0): 0.3})
    system_ref.change(hsingle={(0, 0): 0.3})
    assert_allclose(system.transmission(0.1), system_ref.transmission(0.1), rtol=0, atol=1e-15)
    assert_allclose(system.dm_single, system_ref.dm_single, rtol=0, atol=1e-15)
    #
    for change in [dict(hsingle={(0, 0): 0.4}), dict(tleads={(0, 0): 0.3})]:
        vals = system.appr.vals
        system.change(**change)
        system.solve()
        assert system.appr.vals is not vals


def test_reuse_levels(kerntype):
    system = make_double_dot(kerntype)
    system.funcp.landauer_buttiker.reuse_levels = False
    system.solve()
    heff, vals = system.appr.heff, system.appr.vals
    system.change(mulst={0: 0.7}, tlst={1: 0.3})
    system_ref = make_double_dot(kerntype, mulst=[0.7, -0.5], tlst=[0.1, 0.3])
    assert_same_results(system, system_ref, atol=0)
    assert system.appr.heff is not heff
    assert system.appr.vals is not vals
    assert_allclose(system.transmission(0.1), system_ref.transmission(0.1), rtol=0, atol=0)


def test_change_limits(kerntype):
    system = make_double_dot(kerntype)
    system.solve()
    assert system.appr.ndecoupled == 0
    current = system.current.copy()
    # The levels are found again, also if only the limits are changed
    system.funcp.landauer_buttiker.min_relative_width = 2
    system.solve()
    assert system.appr.ndecoupled == 2
    assert_allclose(system.current, 0, atol=EPS)
    system.funcp.landauer_buttiker.min_relative_width = 1e-20
    system.solve()
    assert_allclose(system.current, current, rtol=0, atol=1e-15)


def test_wrong_parameters(kerntype):
    for par, message in [
        (dict(coulomb={(0, 1, 1, 0): 1.0}), 'without interaction'),
        (dict(hsingle={(0, 1): 0.1j}, herm_hs=False), 'Hermitian'),
        (dict(hsingle={(0, 0): np.nan}), 'finite'),
        (dict(tleads={(0, 0): np.inf}), 'finite'),
        (dict(tlst=[0.1, -0.1]), 'negative'),
    ]:
        with pytest.raises(ValueError, match=message):
            make_double_dot(kerntype, **par).solve()
    # Interaction can be zero, also after a change
    system = make_double_dot(kerntype, coulomb={(0, 1, 1, 0): 1.0})
    system.change(coulomb={(0, 1, 1, 0): 0.0})
    assert_same_results(system, make_double_dot(kerntype))


def test_wrong_states(kerntype):
    system = make_double_dot('Pauli')
    system.solve()
    system.remove_states(0.3)
    system.kerntype = kerntype
    with pytest.raises(ValueError, match='removed'):
        system.solve()
    system.use_all_states()
    system.solve()

    system = make_double_dot(kerntype)
    system.remove_fock_states([3])
    with pytest.raises(ValueError, match='removed'):
        system.solve()

    system = qmeq.BuilderManyBody(
        Ea=[0, 0.1], Na=[0, 1], Tba=0.1 * np.ones((2, 2, 2)),
        mulst=[0.5, -0.5], tlst=[0.1, 0.1], dband=50, kerntype=kerntype,
    )  # fmt: skip
    with pytest.raises(ValueError, match='hsingle'):
        system.solve()
