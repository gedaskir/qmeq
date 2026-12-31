import _thread
import threading
import time

import numpy as np
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal
import pytest

import qmeq
from qmeq.approach.aprclass import Approach
from qmeq.approach.sweep import SweepPoints

FIRST_ORDER = ['Pauli', 'Lindblad', 'Redfield', '1vN', 'pyPauli', 'pyLindblad', 'pyRedfield', 'py1vN']
RTD = ['RTD', 'pyRTD']
SECOND_ORDER_VON_NEUMANN = ['2vN', 'py2vN']
CURRENTS = ['current', 'energy_current', 'heat_current']

# Three bias voltages for two gate voltages. Lead 2 has the values of the system
BIAS = np.array([-1.0, 0.5, 2.0])
GATE = np.array([[-1.0], [0.3]])
POINTS = dict(mulst={0: BIAS / 2, 1: -BIAS / 2}, tlst={1: 0.8}, gate=GATE)


def make_system(kerntype='Pauli', phonons=False, **kwargs):
    """Two levels between three leads."""
    is_2vN = '2vN' in kerntype
    parameters = dict(
        nsingle=2,
        hsingle={(0, 0): 0.1, (1, 1): 0.4, (0, 1): 0.2},
        coulomb={(0, 1, 1, 0): 2.0},
        nleads=3,
        tleads={(0, 0): 0.1, (1, 1): 0.15, (0, 1): 0.05, (2, 0): 0.07, (2, 1): 0.02},
        mulst=[0.4, -0.4, 0.1],
        tlst=[0.5, 0.6, 0.7],
        # With a few energies in a large band, rounding errors of the levels change the currents of 2vN
        dband=5.0 if is_2vN else 60.0,
        kpnt=9 if is_2vN else None,
        itype=1,
        kerntype=kerntype,
    )
    if phonons:
        velph = {(0, 0, 1): 0.1, (0, 1, 1): 0.05}
        parameters |= dict(nbaths=1, velph=velph, tlst_ph=[0.5], dband_ph=[60.0], itype_ph=2)
        return qmeq.BuilderElPh(**(parameters | kwargs))
    return qmeq.Builder(**(parameters | kwargs))


def make_spin_system(kerntype='Pauli', **kwargs):
    """Two levels with spin between two leads."""
    parameters = dict(
        nsingle=4,
        hsingle={(0, 0): 0.1, (1, 1): 0.4, (0, 1): 0.2},
        coulomb={(0, 0, 0, 0): 2.0, (1, 1, 1, 1): 2.5, (0, 1, 1, 0): 0.5},
        nleads=4,
        tleads={(0, 0): 0.1, (1, 1): 0.15, (0, 1): 0.05},
        mulst=[0.4, -0.4],
        tlst=[0.5, 0.6],
        dband=60.0,
        itype=1,
        kerntype=kerntype,
        symmetry='spin',
    )
    return qmeq.Builder(**(parameters | kwargs))


def assert_same_as_solve(results, system, mulst, tlst, gate, rtol=1e-10, **options):
    """
    Compares with change() and solve() for each point.

    The system is solved first, because then both ways use the same eigenvectors. Lindblad with phonons depends on
    their signs.
    """
    shape = results.success.shape
    levels = {(i, i): system.hsingle[i, i] for i in range(system.si.nsingle_sym)}
    system.solve(masterq=False)
    for point in np.ndindex(shape):
        energy = np.broadcast_to(gate, shape)[point]
        system.change(
            hsingle={key: level + energy for key, level in levels.items()},
            mulst={lead: np.broadcast_to(value, shape)[point] for lead, value in mulst.items()},
            tlst={lead: np.broadcast_to(value, shape)[point] for lead, value in tlst.items()},
        )
        system.solve(**options)
        for name in CURRENTS:
            values = getattr(results, name)
            assert_allclose(values[:, *point], getattr(system, name), rtol=rtol, atol=1e-13)
    assert results.success.all()
    assert abs(results.current).max() > 1e-4


# region Approaches


@pytest.mark.parametrize('kerntype', FIRST_ORDER + RTD)
def test_approaches(kerntype):
    results = make_system(kerntype).sweep(**POINTS)
    assert results.current.shape == (3, 2, 3)
    assert_same_as_solve(results, make_system(kerntype), **POINTS)


@pytest.mark.parametrize('kerntype', SECOND_ORDER_VON_NEUMANN)
def test_2vN(kerntype):
    results = make_system(kerntype).sweep(**POINTS, niter=2)
    assert_same_as_solve(results, make_system(kerntype), **POINTS, niter=2)
    # The iterations are important
    results_one_iteration = make_system(kerntype).sweep(**POINTS, niter=1)
    assert abs(results.current - results_one_iteration.current).max() > 1e-6


def test_2vN_func_iter():
    niter = []
    make_system('2vN').sweep(gate=BIAS, niter=2, func_iter=lambda appr: niter.append(appr.niter))
    assert niter == [0, 1] * 3


@pytest.mark.parametrize('kerntype', FIRST_ORDER)
def test_approaches_with_phonons(kerntype):
    results = make_system(kerntype, phonons=True).sweep(**POINTS)
    assert_same_as_solve(results, make_system(kerntype, phonons=True), **POINTS)


def test_own_approach():
    """An approach of a user can have its own solve()."""

    class ApproachOwn(Approach):
        kerntype = 'own'

        def solve(self, qdq=True, rotateq=True):
            if qdq:
                self.qd.diagonalise()
            self.current = 2 * self.leads.mulst
            self.energy_current = self.qd.Ea[:3].copy()
            self.heat_current = self.leads.tlst.copy()

    system = make_system()
    system.kerntype = ApproachOwn
    results = system.sweep(mulst=0.5, tlst={0: BIAS}, gate=GATE)
    assert_allclose(results.current, 1.0)
    assert_allclose(results.heat_current[0], [BIAS, BIAS])
    # The states without electrons and with one electron
    system.solve()
    assert_allclose(results.energy_current[0], 0.0)
    assert_allclose(results.energy_current[1], system.Ea[1] + GATE * np.ones(3))


# endregion
# region Options of the system


@pytest.mark.parametrize('kerntype', ['Pauli', '1vN', 'pyPauli'])
@pytest.mark.parametrize('indexing', ['Lin', 'charge', 'sz', 'ssq'])
def test_symmetry_spin(kerntype, indexing):
    results = make_spin_system(kerntype, indexing=indexing).sweep(**POINTS)
    assert results.current.shape == (4, 2, 3)
    assert_same_as_solve(results, make_spin_system(kerntype, indexing=indexing), **POINTS)


@pytest.mark.parametrize('kerntype', ['Pauli', '1vN', 'pyPauli'])
def test_symq(kerntype):
    results = make_system(kerntype, symq=False).sweep(**POINTS)
    assert_same_as_solve(results, make_system(kerntype, symq=False), **POINTS)


@pytest.mark.parametrize('kerntype', ['Pauli', '1vN', 'pyPauli'])
def test_matrix_free(kerntype):
    size = 4 if 'Pauli' in kerntype else 6
    phi0_init = np.zeros(size)
    phi0_init[0] = 1.0
    results = make_system(kerntype, mfreeq=True, phi0_init=phi0_init).sweep(**POINTS)
    assert results.success.all()
    assert_allclose(results.current, make_system(kerntype).sweep(**POINTS).current, rtol=1e-3)


# The compiled RTD is not tested, because with several threads solve() is wrong for BuilderManyBody
@pytest.mark.parametrize('kerntype', ['Pauli', 'pyPauli', '1vN', 'pyRTD', '2vN'])
def test_many_body_states(kerntype):
    options = dict(niter=2) if kerntype == '2vN' else {}
    reference = make_system(kerntype)
    reference.solve(masterq=False)
    system = qmeq.BuilderManyBody(
        # A list is possible too
        Ea=list(reference.Ea),
        Na=[0, 1, 1, 2],
        Tba=np.array(reference.Tba),
        mulst=reference.mulst,
        tlst=reference.tlst,
        dband=reference.dband,
        kpnt=9,
        itype=1,
        kerntype=kerntype,
    )
    # RTD needs the single-particle amplitudes for the energy current
    system.tleads_array, system.nsingle = reference.tleads_array, reference.nsingle
    energies = system.Ea
    results, expected = system.sweep(**POINTS, qdq=False, **options), reference.sweep(**POINTS, **options)
    for name in CURRENTS:
        assert_allclose(getattr(results, name), getattr(expected, name), rtol=1e-10, atol=1e-13)
    assert system.Ea is energies


@pytest.mark.parametrize('kerntype', ['Pauli', 'py1vN'])
def test_reuse_eigenvectors_after_shift(kerntype):
    system = make_system(kerntype)
    results = system.sweep(**POINTS)
    ndiagonalised = system.qd.ndiagonalised

    # There are three matrices for the charges 0, 1, and 2. The one for charge 0 is not changed by the gate voltage
    system_ref = make_system(kerntype, reuse_eigenvectors_after_shift=False)
    results_ref = system_ref.sweep(**POINTS)
    assert ndiagonalised == 3
    # The system before the sweep, two gate voltages, and the system after the sweep
    assert system_ref.qd.ndiagonalised == 3 + 2 * 2 + 2
    assert_allclose(results.current, results_ref.current, rtol=1e-10)


# endregion
# region Points


@pytest.mark.parametrize('kerntype', ['Pauli', 'pyPauli'])
def test_order_of_points(kerntype):
    """The dot is solved once for each gate voltage, also if the gate voltage is changed in the inner loop."""
    ncalls = 0

    def diagonalise():
        nonlocal ncalls
        ncalls += 1
        type(system.qd).diagonalise(system.qd)

    system = make_system(kerntype)
    system.qd.diagonalise = diagonalise
    results = system.sweep(mulst={0: BIAS[:, np.newaxis]}, gate=[0.3, -1.0, 0.3, 0.0])
    # Three gate voltages, and the parameters of the system at the beginning and at the end
    assert ncalls == 5
    results_ref = make_system(kerntype).sweep(mulst={0: BIAS}, gate=[[0.3], [-1.0], [0.3], [0.0]])
    for name in CURRENTS:
        expected = getattr(results_ref, name)
        assert_allclose(getattr(results, name), expected.swapaxes(1, 2), rtol=1e-12)


def test_forms_of_parameters():
    system = make_system()
    results = system.sweep(mulst={0: BIAS, 2: 0.3}, tlst={0: 0.7, 1: 0.7, 2: 0.7})
    assert results.current.shape == (3, 3)
    # Lead 1 has the value of the system
    for mulst in ([BIAS, -0.4, 0.3], np.array([BIAS, [-0.4] * 3, [0.3] * 3])):
        assert_array_equal(system.sweep(mulst, tlst=0.7).current, results.current)


def test_one_point_and_no_points():
    system = make_system()
    system.solve()
    results = system.sweep()
    assert_array_equal(results.current, system.current)
    assert results.success.shape == ()
    assert system.sweep(gate=[]).current.shape == (3, 0)


def test_wrong_parameters():
    system = make_system()
    with pytest.raises(ValueError, match='mulst has to contain .* 3 leads'):
        system.sweep(mulst=[0, 1])
    with pytest.raises(IndexError, match='no lead 3 for tlst'):
        system.sweep(tlst={3: 0.1})
    with pytest.raises(ValueError, match='shape'):
        system.sweep(mulst={0: np.zeros(2)}, gate=np.zeros(3))
    with pytest.raises(TypeError, match='hsingle'):
        system.sweep(hsingle={(0, 0): GATE})
    with pytest.raises(ValueError, match='niter needs to be specified'):
        make_system('2vN').sweep(gate=BIAS)


def test_SweepPoints():
    points = SweepPoints(make_system().leads, mulst={1: np.array([[1], [2]])}, tlst=0.4, gate=[3, 4, 5])
    assert points.shape == (2, 3)
    assert points.size == 6
    assert points.mulst.tolist() == [[0.4] * 6, [1, 1, 1, 2, 2, 2], [0.1] * 6]
    assert points.tlst.tolist() == [[0.4] * 6] * 3
    assert points.gate.tolist() == [3, 4, 5, 3, 4, 5]


@pytest.mark.parametrize('kerntype', ['Pauli', 'pyPauli'])
def test_singular_matrix(kerntype, capsys):
    # At the second point all energies are outside of the bandwidth
    system = make_system(kerntype, dband=5.0, itype=2)
    results = system.sweep(gate=[0.0, 100.0, 0.1])
    assert results.success.tolist() == [True, False, True]
    assert np.all(results.current[:, 1] == 0)
    assert np.all(results.current[0, results.success] != 0)
    # The warning is shown only once
    system.sweep(gate=100.0)
    assert capsys.readouterr().out.count('Could not solve') == 1


# endregion
# region The system stays the same


def get_state(system):
    names = ('mulst', 'tlst', 'Ea', 'Tba', 'phi0', 'kern', 'success', *CURRENTS)
    states = [np.array(getattr(system, name)) for name in names]
    return states + [np.array(matrix) for matrix in system.qd.hamlst + system.qd.vecslst + system.qd.valslst]


@pytest.mark.parametrize('kerntype', FIRST_ORDER + RTD + SECOND_ORDER_VON_NEUMANN)
@pytest.mark.parametrize('reuse', [True, False])
def test_system_stays_the_same(kerntype, reuse):
    options = dict(niter=1) if '2vN' in kerntype else {}
    system = make_system(kerntype, reuse_eigenvectors_after_shift=reuse)
    system.sweep(gate=BIAS, **options)
    assert system.current is None
    assert system.phi0 is None
    system.solve(**options)
    hsingle, before = dict(system.hsingle), get_state(system)
    system.sweep(**POINTS, **options)
    assert system.hsingle == hsingle
    for old, new in zip(before, get_state(system)):
        assert_array_equal(old, new)
    system.solve(**options)
    for old, new in zip(before, get_state(system)):
        assert_allclose(old, new, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize('kerntype', ['Pauli', 'pyPauli', 'RTD'])
def test_changes_after_sweep(kerntype):
    system = make_system(kerntype)
    system.solve()
    system.sweep(**POINTS)
    system.change(mulst={0: 0.7}, hsingle={(0, 0): 0.2})
    system.solve()
    expected = make_system(kerntype, mulst=[0.7, -0.4, 0.1], hsingle={(0, 0): 0.2, (1, 1): 0.4, (0, 1): 0.2})
    expected.solve()
    assert_allclose(system.current, expected.current, rtol=1e-10)


@pytest.mark.parametrize('kerntype', SECOND_ORDER_VON_NEUMANN)
def test_2vN_continues_after_sweep(kerntype):
    system, system_ref = make_system(kerntype), make_system(kerntype)
    system.solve(niter=1)
    # Negative energies of the dot extend the energy grid to the left, so its first energy gets another index
    system.sweep(gate=-50.0, niter=2)
    system.solve(niter=2, restartq=False)
    system_ref.solve(niter=3)
    assert system.niter == system_ref.niter
    assert_allclose(system.current, system_ref.current, rtol=1e-12)


def test_error_in_a_point():
    system = make_system('pyPauli', reuse_eigenvectors_after_shift=False)
    system.solve()
    before = get_state(system)
    system.appr.generate_current = None
    with pytest.raises(TypeError):
        system.sweep(gate=BIAS)
    del system.appr.generate_current
    for old, new in zip(before, get_state(system)):
        assert_array_equal(old, new)


def test_keyboard_interrupt():
    """Ctrl-C stops a sweep, in which all steps are compiled."""
    system = make_system('Pauli')
    system.solve()
    before = get_state(system)
    timer = threading.Timer(0.1, _thread.interrupt_main)
    prepare_solver = system.appr.prepare_solver

    def prepare_solver_and_start_timer():
        prepare_solver()
        timer.start()

    # This step is done only for the first point, so the interrupt comes when the loop is running
    system.appr.prepare_solver = prepare_solver_and_start_timer
    # All points take several seconds
    bias = np.linspace(-1, 1, 1000000)
    start = time.perf_counter()
    with pytest.raises(KeyboardInterrupt):
        system.sweep(mulst={0: bias})
    assert time.perf_counter() - start < 2.0
    for old, new in zip(before, get_state(system)):
        assert_array_equal(old, new)


# endregion
# region Changes by the user


@pytest.mark.parametrize('kerntype', ['Pauli', 'pyPauli'])
def test_removed_states(kerntype):
    system = make_system(kerntype)
    system.solve()
    # The state with two electrons
    system.remove_states(2.0)
    results = system.sweep(**POINTS)
    system.solve()
    assert len(system.phi0) == 3
    assert_same_as_solve(results, system, **POINTS)


@pytest.mark.parametrize('kerntype', ['Pauli', 'pyPauli'])
def test_new_hamiltonian(kerntype):
    """A matrix, which is set by the user, stays also after a sweep."""
    expected = make_system(kerntype, hsingle={(0, 0): 0.7, (1, 1): 1.1})
    system = make_system(kerntype)
    system.qd.hamlst = expected.qd.hamlst
    results = system.sweep(**POINTS)
    assert_allclose(results.current, expected.sweep(**POINTS).current, rtol=1e-10)
    for matrix, expected_matrix in zip(system.qd.hamlst, expected.qd.hamlst):
        assert_array_equal(matrix, expected_matrix)


@pytest.mark.parametrize('kerntype', ['Pauli', 'pyPauli'])
def test_own_function(kerntype):
    """An own function sees the parameters of the point in the system."""
    points = []

    def generate_current():
        points.append((system.mulst[0], system.tlst[1], system.Ea[-1] - 2 * system.Ea[1]))
        type(system.appr).generate_current(system.appr)

    system = make_system(kerntype)
    system.appr.generate_current = generate_current
    results = system.sweep(mulst={0: BIAS}, tlst={1: BIAS + 2}, gate=0.0)
    mulst, tlst, difference = np.transpose(points)
    assert_array_equal(mulst, BIAS)
    assert_array_equal(tlst, BIAS + 2)
    assert np.ptp(difference) == 0
    assert system.appr.generate_current is generate_current
    assert_same_as_solve(results, make_system(kerntype), {0: BIAS}, {1: BIAS + 2}, 0.0)


# endregion
