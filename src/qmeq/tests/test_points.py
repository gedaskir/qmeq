import numpy as np
import pytest
import qmeq

COMPILED = ['Pauli', 'Lindblad', 'Redfield', '1vN', 'RTD']
PYTHON = ['pyPauli', 'pyLindblad', 'pyRedfield', 'py1vN', 'pyRTD']
CURRENTS = ['current', 'energy_current', 'heat_current']


def make_system(kerntype='Pauli', phonons=False, **kwargs):
    """Two levels between three leads."""
    parameters = dict(
        nsingle=2, hsingle={(0, 0): 0.1, (1, 1): 0.4, (0, 1): 0.2}, coulomb={(0, 1, 1, 0): 2.0},
        nleads=3, tleads={(0, 0): 0.1, (1, 1): 0.15, (0, 1): 0.05, (2, 0): 0.07, (2, 1): 0.02},
        mulst=[0.4, -0.4, 0.1], tlst=[0.5, 0.6, 0.7], dband=60.0, itype=1, kerntype=kerntype,
    )  # fmt: skip
    if phonons:
        parameters |= dict(nbaths=1, velph={(0, 0, 1): 0.1, (0, 1, 1): 0.05}, tlst_ph=[0.5], dband_ph=[60.0])
        return qmeq.BuilderElPh(**(parameters | dict(itype_ph=2) | kwargs))
    return qmeq.Builder(**(parameters | kwargs))


def make_spin_system(kerntype='Pauli', **kwargs):
    """Two levels with spin between two leads."""
    parameters = dict(
        nsingle=4, hsingle={(0, 0): 0.1, (1, 1): 0.4, (0, 1): 0.2},
        coulomb={(0, 0, 0, 0): 2.0, (1, 1, 1, 1): 2.5, (0, 1, 1, 0): 0.5},
        nleads=4, tleads={(0, 0): 0.1, (1, 1): 0.15, (0, 1): 0.05},
        mulst=[0.4, -0.4], tlst=[0.5, 0.6], dband=60.0, itype=1, kerntype=kerntype, symmetry='spin',
    )  # fmt: skip
    return qmeq.Builder(**(parameters | kwargs))


def solve_with_change(system, mulst, tlst, gate, qdq=True):
    """The same as solve_points() with change() and solve() for each point."""
    shape = np.broadcast_shapes(*(np.shape(value) for value in (*mulst.values(), *tlst.values(), gate)))
    hsingle = {(i, i): system.hsingle[i, i] for i in range(system.si.nsingle_sym)}
    # Then both ways have the same eigenvectors. 'Lindblad' with phonons depends on their signs
    system.solve()
    currents = np.zeros((3, system.nleads, *shape))
    for point in np.ndindex(shape):
        system.change(
            hsingle={key: value + np.broadcast_to(gate, shape)[point] for key, value in hsingle.items()},
            mulst={lead: np.broadcast_to(value, shape)[point] for lead, value in mulst.items()},
            tlst={lead: np.broadcast_to(value, shape)[point] for lead, value in tlst.items()},
        )
        system.solve(qdq=qdq)
        for i, name in enumerate(CURRENTS):
            currents[(i, slice(None), *point)] = getattr(system, name)
    return currents


def check_points(make, mulst, tlst, gate, **kwargs):
    results = make(**kwargs).solve_points(mulst, tlst, gate)
    expected = solve_with_change(make(**kwargs), mulst, tlst, gate)
    for name, values in zip(CURRENTS, expected):
        assert getattr(results, name).shape == values.shape
        assert np.allclose(getattr(results, name), values, rtol=1e-10, atol=1e-13)
    assert abs(results.current).max() > 1e-4
    assert results.success.shape == values.shape[1:]
    assert results.success.all()


BIAS = np.array([-1.0, 0.5, 2.0])
POINTS = dict(mulst={0: BIAS / 2, 1: -BIAS / 2}, tlst={1: 0.8}, gate=np.array([[-1.0], [0.3]]))


@pytest.mark.parametrize('kerntype', COMPILED + PYTHON)
def test_approaches(kerntype):
    check_points(make_system, **POINTS, kerntype=kerntype)


@pytest.mark.parametrize('kerntype', ['Pauli', 'Lindblad', 'Redfield', '1vN', 'pyPauli', 'pyLindblad'])
def test_approaches_with_phonons(kerntype):
    check_points(make_system, **POINTS, kerntype=kerntype, phonons=True)


@pytest.mark.parametrize('kerntype', ['Pauli', '1vN', 'pyPauli'])
@pytest.mark.parametrize('indexing', ['Lin', 'charge', 'sz', 'ssq'])
def test_symmetry_spin(kerntype, indexing):
    check_points(make_spin_system, **POINTS, kerntype=kerntype, indexing=indexing)


@pytest.mark.parametrize('kerntype', ['Pauli', '1vN', 'pyPauli'])
def test_symq(kerntype):
    check_points(make_system, **POINTS, kerntype=kerntype, symq=False)


@pytest.mark.parametrize('kerntype', ['Pauli', '1vN', 'pyPauli'])
def test_matrix_free(kerntype):
    parameters = dict(mfreeq=True, phi0_init=np.eye(1, 4 if 'Pauli' in kerntype else 6).ravel())
    results = make_system(kerntype, **parameters).solve_points(**POINTS)
    expected = make_system(kerntype).solve_points(**POINTS)
    assert results.success.all()
    assert np.allclose(results.current, expected.current, rtol=1e-3)


@pytest.mark.parametrize('kerntype', ['Pauli', '1vN', 'pyPauli'])
def test_many_body_states(kerntype):
    reference = make_system(kerntype)
    reference.solve()
    system = qmeq.BuilderManyBody(
        Ea=np.array(reference.Ea), Na=[0, 1, 1, 2], Tba=np.array(reference.Tba), mulst=reference.mulst,
        tlst=reference.tlst, dband=60.0, itype=1, kerntype=kerntype,
    )  # fmt: skip
    results, expected = system.solve_points(**POINTS, qdq=False), reference.solve_points(**POINTS)
    for name in CURRENTS:
        assert np.allclose(getattr(results, name), getattr(expected, name), rtol=1e-10, atol=1e-13)


def test_forms_of_parameters():
    system = make_system()
    bias = np.linspace(-1, 1, 5)
    results = system.solve_points(mulst={0: bias, 2: 0.3}, tlst={0: 0.7, 1: 0.7, 2: 0.7})
    assert results.current.shape == (3, 5)
    # Lead 1 has the value of the system
    for mulst in ([bias, -0.4, 0.3], np.array([bias, 0 * bias - 0.4, 0 * bias + 0.3])):
        assert np.array_equal(system.solve_points(mulst, tlst=0.7).current, results.current)
    # One point, and no points
    system.solve()
    assert np.array_equal(system.solve_points().current, system.current)
    assert system.solve_points(gate=[]).current.shape == (3, 0)


def test_wrong_input():
    system = make_system()
    with pytest.raises(ValueError, match='mulst has to contain'):
        system.solve_points(mulst=np.linspace(-1, 1, 5))
    with pytest.raises(IndexError, match='There is no lead 3'):
        system.solve_points(tlst={3: 1.0})
    with pytest.raises(ValueError, match='shape mismatch'):
        system.solve_points(mulst={0: [0.1, 0.2, 0.3]}, gate=[0.1, 0.2])
    with pytest.raises(NotImplementedError, match='2vN'):
        make_system('2vN', kpnt=9).solve_points()


@pytest.mark.parametrize('kerntype', ['Pauli', '1vN', 'RTD', 'pyPauli'])
def test_system_stays_the_same(kerntype):
    def get_state(system):
        names = ('mulst', 'tlst', 'Ea', 'phi0', 'kern', 'success', *CURRENTS)
        return [np.array(getattr(system, name)) for name in names]

    system = make_system(kerntype)
    system.solve_points(gate=BIAS)
    assert system.current is None and system.phi0 is None
    system.solve()
    before = get_state(system)
    system.solve_points(**POINTS)
    assert all(np.array_equal(old, new) for old, new in zip(before, get_state(system)))
    system.solve()
    assert all(np.array_equal(old, new) for old, new in zip(before, get_state(system)))
    # The next changes are used
    system.change(mulst={0: 0.7}, hsingle={(0, 0): 0.2})
    system.solve()
    expected = make_system(kerntype, mulst=[0.7, -0.4, 0.1], hsingle={(0, 0): 0.2, (1, 1): 0.4, (0, 1): 0.2})
    expected.solve()
    assert np.allclose(system.current, expected.current, rtol=1e-10)


@pytest.mark.parametrize('kerntype', ['Pauli', 'pyPauli'])
def test_changes_before_the_points(kerntype):
    system = make_system(kerntype)
    system.solve()
    system.change(hsingle={(0, 1): 0.3}, mulst={0: 0.6})
    # The state with two electrons
    system.remove_states(2.0)
    results = system.solve_points(gate=BIAS)
    # The solution for one point also uses the new number of states
    for i, gate in enumerate(BIAS):
        system.change(hsingle={(0, 0): 0.1 + gate, (1, 1): 0.4 + gate})
        system.solve()
        assert len(system.phi0) == 3
        assert np.allclose(results.current[:, i], system.current, rtol=1e-10)


def test_error_in_a_point():
    system = make_system('pyPauli')
    system.solve()
    before = system.current.copy()
    system.appr.generate_current = None
    with pytest.raises(TypeError):
        system.solve_points(gate=BIAS)
    del system.appr.generate_current
    system.solve()
    assert np.array_equal(system.current, before)


@pytest.mark.parametrize('kerntype', ['Pauli', 'pyPauli'])
def test_singular_matrix(kerntype, capsys):
    # At the second point all energies are outside of the bandwidth
    system = make_system(kerntype, dband=5.0, itype=2)
    results = system.solve_points(gate=[0.0, 100.0, 0.1])
    assert results.success.tolist() == [True, False, True]
    assert np.all(results.current[:, 1] == 0) and np.all(results.current[0, ::2] != 0)
    assert capsys.readouterr().out.count('Could not solve') == 1
