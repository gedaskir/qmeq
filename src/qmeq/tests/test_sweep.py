import numpy as np
from numpy.testing import assert_allclose
import pytest

import qmeq
from qmeq.approach.base import transmission
from qmeq.approach.sweep import SweepPoints

CURRENTS = ['current', 'energy_current', 'heat_current']


@pytest.fixture(params=['pyTransmission', 'Transmission'])
def kerntype(request):
    """Every test is performed for the Python and for the Cython version."""
    return request.param


def make_system(kerntype, **kwargs):
    """Without other parameters, the bandwidth is infinite."""
    par = dict(
        nsingle=3,
        hsingle={(0, 0): 0.1, (1, 1): 0.2, (0, 1): 0.3j, (1, 2): 0.5},
        nleads=3,
        tleads={(0, 0): 0.2, (1, 1): 0.1, (2, 2): 0.3, (2, 0): 0.1j},
        mulst=[0.5, -0.5, 0.2],
        tlst=[0.1, 0.2, 0.3],
        dband=5.0,
        itype=3,
    )
    par.update(kwargs)
    return qmeq.Builder(kerntype=kerntype, **par)


def assert_same_as_solve(results, system, mulst, tlst, gate):
    """Compares with change() and solve() for each point."""
    shape = results.current.shape[1:]
    nsingle = system.nsingle
    last_gate = 0
    for ind in np.ndindex(shape):
        point_gate = np.broadcast_to(gate, shape)[ind]
        system.add(hsingle={(i, i): point_gate - last_gate for i in range(nsingle)})
        last_gate = point_gate
        system.change(
            mulst={lead: np.broadcast_to(value, shape)[ind] for lead, value in mulst.items()},
            tlst={lead: np.broadcast_to(value, shape)[ind] for lead, value in tlst.items()},
        )
        system.solve()
        for attr in CURRENTS:
            assert_allclose(getattr(results, attr)[:, *ind], getattr(system, attr), rtol=0, atol=1e-12)


@pytest.mark.parametrize('leads', [dict(), dict(lead_dos={0: qmeq.Lorentzian(0.1, 0.5)}), dict(itype=0)])
@pytest.mark.parametrize('max_cond', [0, 1e3])
def test_sweep(kerntype, max_cond, leads, monkeypatch):
    # For max_cond=0 the methods for exceptional points are used
    monkeypatch.setattr(transmission, 'MAX_COND', max_cond)
    system = make_system(kerntype, **leads)
    system.solve()
    current, mulst_ref = system.current.copy(), system.mulst.copy()

    # The lead 2 has the values of the system, and the arrays have different shapes
    mulst = {0: np.array([1.0, 0.0, -0.3]), 1: 0.4}
    tlst = {0: np.array([[0.0], [0.7]])}
    gate = np.array([[0.2], [-0.5]])
    results = system.sweep(mulst, tlst, gate)
    assert results.current.shape == (3, 2, 3)

    # The system is not changed, also not its levels
    assert_allclose(system.current, current, rtol=0, atol=0)
    system.solve(qdq=False)
    assert_allclose(system.current, current, rtol=0, atol=1e-15)
    assert_allclose(system.mulst, mulst_ref, rtol=0, atol=0)
    assert_same_as_solve(results, system, mulst, tlst, gate)


def test_sweep_one_point(kerntype):
    system = make_system(kerntype)
    system.solve()
    results = system.sweep()
    for attr in CURRENTS:
        assert getattr(results, attr).shape == (3,)
        assert_allclose(getattr(results, attr), getattr(system, attr), rtol=0, atol=1e-14)
    # The same chemical potential and temperature for all leads
    results = system.sweep(mulst=0.3, tlst=0.2)
    for attr in CURRENTS:
        assert_allclose(getattr(results, attr), 0, atol=1e-14)


def test_sweep_many_points(kerntype, monkeypatch):
    system = make_system(kerntype)
    bias = np.linspace(-1, 1, 23)
    results_ref = system.sweep(mulst={0: bias})
    # The points are calculated in blocks. The last value is too small for one point
    for nelements in [10 * system.nsingle**2, 1]:
        monkeypatch.setattr(transmission, 'MAX_SWEEP_ELEMENTS', nelements)
        results = system.sweep(mulst={0: bias})
        for attr in CURRENTS:
            assert_allclose(getattr(results, attr), getattr(results_ref, attr), rtol=0, atol=1e-14)


def test_sweep_symmetry_spin(kerntype):
    par = dict(hsingle={(0, 0): 0.1, (0, 1): 0.3, (1, 1): 0.2}, tleads={(0, 0): 0.2, (1, 1): 0.1})
    system = make_system(kerntype, nsingle=2, nleads=2, mulst=[0, 0], tlst=[0.1, 0.1], **par)
    system_spin = make_system(
        kerntype, nsingle=4, nleads=4, mulst={0: 0, 1: 0}, tlst={0: 0.1, 1: 0.1}, dband={},
        symmetry='spin', **par,
    )  # fmt: skip
    bias = np.linspace(-1, 1, 5)
    results, results_spin = (s.sweep(mulst=[bias, -bias], gate=0.1) for s in (system, system_spin))
    assert_allclose(results_spin.current, np.tile(results.current, (2, 1)), rtol=0, atol=1e-13)


def test_sweep_wrong_parameters(kerntype):
    system = make_system(kerntype)
    with pytest.raises(ValueError, match='mulst has to contain .* 3 leads'):
        system.sweep(mulst=[0, 1])
    with pytest.raises(IndexError, match='no lead 3 for tlst'):
        system.sweep(tlst={3: 0.1})
    with pytest.raises(ValueError, match='negative'):
        system.sweep(tlst={0: np.array([0.1, -0.1])})
    with pytest.raises(ValueError, match='shape'):
        system.sweep(mulst={0: np.zeros(2)}, gate=np.zeros(3))


@pytest.mark.parametrize('kerntype', ['Pauli', 'pyPauli', 'Redfield', '2vN', 'RTD'])
def test_sweep_not_available(kerntype):
    par = dict(itype=1, kpnt=16) if kerntype == '2vN' else dict(itype=1)
    system = make_system(kerntype, **par)
    with pytest.raises(NotImplementedError, match=f"kerntype='{kerntype}'"):
        system.sweep(gate=np.linspace(0, 1, 3))


def test_SweepPoints():
    leads = make_system('Transmission').leads
    points = SweepPoints(leads, mulst={1: np.array([[1], [2]])}, tlst=0.4, gate=[3, 4, 5])
    assert points.shape == (2, 3)
    assert points.size == 6
    assert points.mulst.tolist() == [[0.5] * 6, [1, 1, 1, 2, 2, 2], [0.2] * 6]
    assert points.tlst.tolist() == [[0.4] * 6] * 3
    assert points.gate.tolist() == [3, 4, 5, 3, 4, 5]
    # The values of the leads are copied
    points.mulst[:] = 0
    assert leads.mulst.tolist() == [0.5, -0.5, 0.2]
