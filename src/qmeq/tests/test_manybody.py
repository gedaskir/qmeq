"""
Tests of the many-body states and matrices, which don't depend on how they are calculated.

The matrices are compared with the ones from the Jordan-Wigner transformation, and changed systems with new systems.
"""

import copy
import itertools
import pickle
from operator import setitem

import numpy as np
import pytest

from qmeq import Builder
from qmeq import BuilderElPh
from qmeq import BuilderManyBody
from qmeq import LeadsTunneling
from qmeq import QuantumDot
from qmeq import StateIndexing
from qmeq import StateIndexingDM
from qmeq import StateIndexingDMc
from qmeq import StateIndexingPauli
from qmeq.indexing import szrange
from qmeq.leadstun import construct_full_pmtr
from qmeq.operators import add_operator
from qmeq.qdot import operator_sm
from qmeq.qdot import operator_sp
from qmeq.qdot import operator_ssquare
from qmeq.rotation import flatten_arrays

EPS = 1e-13
INDEXINGS = ['Lin', 'charge', 'sz', 'ssq']


def make_annihilation_operators(nsingle):
    """Matrices of the annihilation operators from the Jordan-Wigner transformation, ordered by the Lin index."""
    operators = []
    for i in range(nsingle):
        op = np.ones((1, 1))
        for j in range(nsingle):
            op = np.kron(op, np.diag([1, -1]) if j < i else [[0, 1], [0, 0]] if j == i else np.eye(2))
        operators.append(op)
    return operators


def make_parameters(nsingle=4, seed=0):
    """Random parameters of a system without any symmetry."""
    rng = np.random.default_rng(seed)
    hsingle = {(i, j): complex(*rng.normal(size=2)) for i in range(nsingle) for j in range(i + 1, nsingle)}
    hsingle.update({(i, i): rng.normal() for i in range(nsingle)})
    coulomb = {(i, j, j, i): rng.uniform(1, 3) for i in range(nsingle) for j in range(i + 1, nsingle)}
    coulomb.update({(0, 1, 3, 2): 0.3 + 0.2j, (0, 2, 3, 1): 0.1})
    tleads = {(lead, i): 0.1 * complex(*rng.normal(size=2)) for lead in range(2) for i in range(nsingle)}
    return dict(
        nsingle=nsingle,
        hsingle=hsingle,
        coulomb=coulomb,
        nleads=2,
        tleads=tleads,
        mulst={0: 0.3, 1: -0.3},
        tlst={0: 0.5, 1: 0.7},
        dband=50.0,
        herm_c=True,
    )


def make_spinful_parameters():
    """Parameters of a double dot with spin."""
    hsingle = {(0, 0): -1.0, (1, 1): -0.5, (0, 1): 0.4, (2, 2): -1.0, (3, 3): -0.5, (2, 3): 0.4}
    coulomb = {(0, 2, 2, 0): 4.0, (1, 3, 3, 1): 4.0}
    coulomb.update({(0, 1, 1, 0): 1.0, (0, 3, 3, 0): 1.0, (1, 2, 2, 1): 1.0, (2, 3, 3, 2): 1.0})
    return dict(
        nsingle=4,
        hsingle=hsingle,
        coulomb=coulomb,
        nleads=4,
        tleads={(0, 0): 0.1, (1, 1): 0.2, (2, 2): 0.1, (3, 3): 0.2},
        mulst={0: 0.3, 1: -0.3, 2: 0.3, 3: -0.3},
        tlst=dict.fromkeys(range(4), 0.5),
        dband=50.0,
    )


def make_phonon_parameters():
    """Parameters of the coupling between the levels and the phonons, for four single-particle states."""
    velph = {(0, i, i): 0.1 * i for i in range(4)} | {(0, 0, 1): 0.2 + 0.1j, (0, 3, 2): 0.3}
    return dict(nbaths=1, velph=velph, tlst_ph={0: 0.4}, dband_ph={0: 60.0})


def check_like_new(system, **parameters):
    """Checks that the results are the same as for a new system with the same parameters."""
    new = Builder(**parameters)
    new.solve()
    assert np.allclose(system.Ea, new.Ea, atol=EPS, rtol=0)
    assert np.allclose(system.current, new.current, atol=EPS, rtol=0)
    assert np.allclose(system.energy_current, new.energy_current, atol=EPS, rtol=0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.complex64, np.complex128])
def test_add_operator(dtype):
    si = StateIndexing(3, indexing='Lin')
    states = list(range(8))
    d = make_annihilation_operators(3)
    matrix = np.ones((8, 8), dtype=dtype)
    # The order of the operators determines the sign
    add_operator(matrix, [((0, 2), (1,), 2.0), ((), (2, 0), 0.5), ((1,), (1,), 0.25)], states, states, si)
    expected = 1 + 2 * d[1].T @ d[2] @ d[0] + 0.5 * d[0].T @ d[2].T + 0.25 * d[1].T @ d[1]
    assert np.array_equal(matrix, expected)
    # An electron can't be removed or added twice
    add_operator(matrix, [((0, 0), (), 1.0), ((), (1, 1), 1.0)], states, states, si)
    assert np.array_equal(matrix, expected)
    # Only some rows and columns
    matrix = np.zeros((2, 3), dtype=dtype)
    add_operator(matrix, [((0,), (2,), 1.0)], [3, 1], [6, 5, 4], si)
    assert np.array_equal(matrix, (d[2].T @ d[0])[np.ix_([3, 1], [6, 5, 4])])


def test_add_operator_with_wrong_input():
    si = StateIndexing(4, indexing='sz')
    states = si.get_lst(1, 1)
    with pytest.raises(ValueError, match=r'state \|1000> is coupled to \|0010>, which has different quantum numbers'):
        add_operator(np.zeros((2, 2)), [((0,), (2,), 1.0)], states, states, si)
    with pytest.raises(IndexError, match='The single-particle state 4 is out of range, because nsingle=4'):
        add_operator(np.zeros((2, 2)), [((0,), (4,), 1.0)], states, states, si)
    with pytest.raises(ValueError, match=r'The matrix \(2, 1\) is for 2 and 2 states'):
        add_operator(np.zeros((2, 1)), [((0,), (1,), 1.0)], states, states, si)
    matrix = np.zeros((2, 2))
    with pytest.warns(Warning, match='discards the imaginary part'):
        add_operator(matrix, [((0,), (1,), 1.0 + 2.0j)], states, states, si)
    assert np.array_equal(abs(matrix).sum(), 1.0)


@pytest.mark.parametrize('indexing', ['Lin', 'charge'])
def test_matrices_from_jordan_wigner_transformation(indexing):
    parameters = make_parameters() | make_phonon_parameters()
    system = BuilderElPh(**parameters, indexing=indexing)
    d = make_annihilation_operators(4)
    lin = system.si.i

    ham = np.zeros((16, 16), dtype=complex)
    for (i, j), amp in parameters['hsingle'].items():
        # The amplitude (i, j) is for the electron going from the state i to the state j
        term = amp * d[j].T @ d[i]
        ham += term if i == j else term + term.conj().T
    for (m, n, k, l), amp in parameters['coulomb'].items():
        term = amp * d[m].T @ d[n].T @ d[k] @ d[l]
        ham += term if (m, n) == (l, k) else term + term.conj().T
    for charge, ham_charge in enumerate(system.qd.hamlst):
        states = [lin[state] for state in system.si.chargelst[charge]]
        assert np.allclose(ham_charge, ham[np.ix_(states, states)], atol=EPS, rtol=0)

    for lead in range(2):
        tunneling = sum(parameters['tleads'][lead, i] * d[i].T for i in range(4))
        tunneling = tunneling + tunneling.conj().T
        assert np.allclose(system.leads.Tba0[lead], tunneling[np.ix_(lin, lin)], atol=EPS, rtol=0)

    # The amplitude (0, i, j) is for the electron going from the state j to the state i
    coupling = sum(amp * d[i].T @ d[j] for (_, i, j), amp in system.baths.velph.items())
    assert np.allclose(system.baths.Vbbp0[0], coupling[np.ix_(lin, lin)], atol=EPS, rtol=0)


def test_spin_operators_from_jordan_wigner_transformation():
    si = StateIndexing(6, indexing='sz')
    d = make_annihilation_operators(6)
    # These operators act on sz, which is two times the spin projection
    sm = sum(2 * d[i + 3].T @ d[i] for i in range(3))
    ssquare = (sm @ sm.T + sm.T @ sm) / 2 + sum(d[i].T @ d[i] - d[i + 3].T @ d[i + 3] for i in range(3)) ** 2
    for charge in range(7):
        states = {sz: [si.i[state] for state in si.get_lst(charge, sz)] for sz in szrange(charge, 6)}
        for sz, columns in states.items():
            assert np.allclose(operator_ssquare(charge, sz, si), ssquare[np.ix_(columns, columns)])
            for operator, matrix, sz_new in ((operator_sm, sm, sz - 2), (operator_sp, sm.T, sz + 2)):
                expected = matrix[np.ix_(states[sz_new], columns)] if sz_new in states else 0
                assert np.array_equal(operator(charge, sz, si), expected)


def test_lists_of_states_are_made_when_used():
    # There are 2**40 states, so there is no memory for a list of them
    for indexing in INDEXINGS:
        si = StateIndexing(40, indexing=indexing)
        assert si.nmany == 2**40
        assert si.get_state(5, linq=True)[-3:] == [1, 0, 1]


def number_elements(si, diagonal, conjugates):
    """Numbers the density matrix elements one by one. It is slow, but follows the definition."""
    numbers, used, pairs = {}, {}, {}

    def add_element(num, b, bp, is_used):
        numbers[b, bp], used[b, bp] = num, is_used
        if is_used:
            pairs[num] = (b, bp)

    def get_multiplet(b):
        """The states, which have the same energy as the state b, because only their sz is different."""
        if si.indexing != 'ssq':
            return [b]
        charge, sz, ssq, alpha = si.ind_qn[b]
        return [si.qn_ind[charge, szp, ssq, alpha] for szp in range(-ssq, ssq + 1, 2)] if sz == -ssq else []

    for states in si.statesdm:
        for b in states:
            for k, b1 in enumerate(get_multiplet(b)):
                # The other states of the multiplet have the same number as the first one
                add_element(len(pairs) - bool(k), b1, b1, k == 0)
    npauli = len(pairs)
    for states in [] if diagonal else si.statesdm:
        for b, bp in itertools.combinations(states, 2) if conjugates else itertools.permutations(states, 2):
            # The states have to be equal in all quantum numbers except the last one
            if si.ind_qn[b][:-1] != si.ind_qn[bp][:-1]:
                continue
            for k, (b1, b1p) in enumerate(zip(get_multiplet(b), get_multiplet(bp))):
                num = len(pairs) - bool(k)
                if conjugates:
                    add_element(num, b1p, b1, False)
                add_element(num, b1, b1p, k == 0)
    return numbers, used, pairs, npauli


@pytest.mark.parametrize('indexing', INDEXINGS)
@pytest.mark.parametrize('class_name', [StateIndexingPauli, StateIndexingDM, StateIndexingDMc])
@pytest.mark.parametrize('states', ['all', 'low charge', 'without Fock states'])
def test_numbers_of_density_matrix_elements(indexing, class_name, states):
    si = class_name(4, indexing=indexing)
    if states == 'low charge':
        si.set_statesdm([*(list(states) for states in si.chargelst[:3]), [], []])
    elif states == 'without Fock states':
        si.remove_fock_states([3, 7, 9])
    diagonal, conjugates = class_name is StateIndexingPauli, class_name is StateIndexingDM
    numbers, used, pairs, npauli = number_elements(si, diagonal, conjugates)
    assert si.npauli == npauli
    if not diagonal:
        assert si.ndm0 == len(pairs)
        assert si.ndm0r == 2 * len(pairs) - npauli
        assert si.inddm0 == pairs
    for charge, charge_states in enumerate(si.statesdm[:-1]):
        for b, bp in itertools.product(charge_states, repeat=2):
            if diagonal and b != bp:
                continue
            assert si.get_ind_dm0(b, bp, charge, 1) == numbers.get((b, bp), -1)
            assert si.get_ind_dm0(b, bp, charge, 2) == used.get((b, bp), False)
            if conjugates:
                # The element is the complex conjugate of the one with the same number, if bp is before b
                is_first = charge_states.index(b) <= charge_states.index(bp)
                assert si.get_ind_dm0(b, bp, charge, 3) == ((b, bp) in numbers and is_first)


@pytest.mark.parametrize('indexing', INDEXINGS)
def test_rotated_matrices(indexing):
    velph = {(0, 0, 1): 0.2 + 0.1j, (0, 2, 3): 0.2 + 0.1j, (0, 1, 1): 0.3, (0, 3, 3): 0.3}
    parameters = make_spinful_parameters() | make_phonon_parameters() | {'velph': velph}
    parameters['tleads'][0, 1] = 0.05 + 0.02j
    # The eigenvectors are complex, because the hopping is complex
    parameters['hsingle'].update({(0, 1): 0.4 + 0.1j, (2, 3): 0.4 + 0.1j})
    system = BuilderElPh(**parameters, indexing=indexing, kerntype='Pauli')
    system.solve(masterq=False)
    vecs = construct_full_pmtr(system.qd.vecslst, system.si, complex)
    assert np.allclose(system.Tba, vecs.conj().T @ system.leads.Tba0 @ vecs, atol=EPS, rtol=0)
    assert np.allclose(system.baths.Vbbp, vecs.conj().T @ system.baths.Vbbp0 @ vecs, atol=EPS, rtol=0)


@pytest.mark.parametrize('indexing', ['Lin', 'charge'])
def test_changed_system_is_like_new(indexing):
    parameters = make_parameters() | {'indexing': indexing, 'kerntype': '1vN'}
    system = Builder(**parameters)
    # Changes before the first solution
    system.add(hsingle={(0, 0): 0.1}, tleads={(0, 0): 0.1})
    system.change(hsingle={(1, 2): 0.7}, coulomb={(0, 1, 1, 0): 3.0}, tleads={(1, 2): 0.3})
    parameters['hsingle'][0, 0] += 0.1
    parameters['hsingle'][1, 2] = 0.7
    parameters['coulomb'][0, 1, 1, 0] = 3.0
    parameters['tleads'][0, 0] += 0.1
    parameters['tleads'][1, 2] = 0.3
    system.solve()
    check_like_new(system, **parameters)
    # Changes of only the leads
    parameters['mulst'] = {0: 0.7, 1: -0.1}
    parameters['tleads'][0, 1] = 0.25
    system.change(mulst=parameters['mulst'], tleads={(0, 1): 0.25})
    system.solve()
    check_like_new(system, **parameters)
    # A gate voltage, which shifts all levels
    for gate in (0.1, 0.5, -3.7):
        hsingle = dict(parameters['hsingle'])
        hsingle.update({(i, i): hsingle[i, i] + gate for i in range(4)})
        system.change(hsingle=hsingle)
        system.solve()
        check_like_new(system, **parameters | {'hsingle': hsingle})
    # Changes of the hopping and of the interaction
    parameters['hsingle'] = hsingle | {(0, 1): 0.123}
    parameters['coulomb'][0, 1, 1, 0] += 0.2
    system.change(hsingle={(0, 1): 0.123})
    system.add(coulomb={(0, 1, 1, 0): 0.2})
    system.solve()
    check_like_new(system, **parameters)


@pytest.mark.parametrize('indexing', INDEXINGS)
def test_changed_system_with_spin_is_like_new(indexing):
    parameters = make_spinful_parameters() | {'indexing': indexing}
    system = Builder(**parameters)
    system.solve()
    for i in range(4):
        parameters['hsingle'][i, i] += 0.3
    system.change(hsingle={(i, i): parameters['hsingle'][i, i] for i in range(4)}, mulst={0: 0.1})
    system.solve()
    parameters['mulst'][0] = 0.1
    check_like_new(system, **parameters)

    for state in ((0, 1), (2, 3)):
        parameters['hsingle'][state] = 0.6
    system.change(hsingle={(0, 1): 0.6, (2, 3): 0.6})
    system.solve()
    check_like_new(system, **parameters)


@pytest.mark.parametrize('kerntype', ['Pauli', '1vN'])
def test_changed_system_with_phonons_is_like_new(kerntype):
    parameters = make_parameters() | make_phonon_parameters() | {'kerntype': kerntype}
    system = BuilderElPh(**parameters)
    system.solve()
    system.change(velph={(0, 0, 1): 0.4}, hsingle={(0, 1): 0.2})
    system.solve()
    parameters['velph'][0, 0, 1] = 0.4
    parameters['hsingle'][0, 1] = 0.2
    new = BuilderElPh(**parameters)
    new.solve()
    assert np.allclose(system.current, new.current, atol=EPS, rtol=0)
    # The phases of the eigenstates are arbitrary
    assert np.allclose(abs(system.baths.Vbbp), abs(new.baths.Vbbp), atol=EPS, rtol=0)


def test_matrices_are_made_when_used():
    # There are 2**40 states, so there is no memory for a matrix or a list of them
    si = StateIndexing(40)
    qd = QuantumDot({(0, 0): 1.0}, {}, si)
    leads = LeadsTunneling(1, {(0, 0): 0.1}, si, [0.0], [1.0], [60.0])
    qd.add(hsingle={(0, 0): 0.5})
    qd.change(hsingle={(0, 39): 0.3}, coulomb={(0, 1, 1, 0): 2.0})
    leads.add(tleads={(0, 0): 0.1})
    leads.change(tleads={(0, 39): 0.4})
    assert qd.hsingle == {(0, 0): 1.5, (0, 39): 0.3}
    assert qd.coulomb == {(0, 1, 1, 0): 2.0}
    assert leads.tleads == {(0, 0): 0.2, (0, 39): 0.4}


@pytest.mark.parametrize('indexing', INDEXINGS)
def test_changes_before_matrices_are_made(indexing):
    systems = [BuilderElPh(**make_spinful_parameters() | make_phonon_parameters(), indexing=indexing) for _ in range(2)]
    # The second system has the matrices before the changes
    assert len(systems[1].qd.hamlst) == 5
    assert systems[1].leads.Tba0.shape == (4, 16, 16) and systems[1].baths.Vbbp0.shape == (1, 16, 16)
    for system in systems:
        system.add(hsingle={(0, 0): 0.1, (2, 2): 0.1}, coulomb={(0, 2, 2, 0): 0.5}, tleads={(0, 0): 0.1})
        system.change(hsingle={(0, 1): 0.7, (2, 3): 0.7}, coulomb={(0, 1, 1, 0): 3.0}, tleads={(1, 1): 0.3})
        system.add(velph={(0, 0, 0): 0.2})
        system.change(velph={(0, 1, 1): 0.3})
        # These values are only in the matrices, and not in the dictionaries
        system.qd.add(hsingle={(1, 1): 0.2}, coulomb={}, updateq=False)
        system.qd.change(hsingle={(0, 0): 0.6}, updateq=False)
        system.leads.add(tleads={(0, 0): 0.2}, updateq=False)
        system.qd.diagonalise()
    assert systems[0].hsingle == systems[1].hsingle and systems[0].tleads == systems[1].tleads
    assert np.allclose(systems[0].Ea, systems[1].Ea, atol=EPS, rtol=0)
    assert np.allclose(systems[0].leads.Tba0, systems[1].leads.Tba0, atol=EPS, rtol=0)
    assert np.allclose(systems[0].baths.Vbbp0, systems[1].baths.Vbbp0, atol=EPS, rtol=0)


def test_changes_with_wrong_input():
    system = BuilderElPh(**make_parameters(), **make_phonon_parameters())
    system.solve()
    for wrong in (
        {'hsingle': {(0, 4): 0.1}},
        {'tleads': {(2, 0): 0.1}},
        {'tleads': {(0, 4): 0.1}},
        {'velph': {(1, 0, 0): 0.1}},
        {'velph': {(0, 0, 4): 0.1}},
    ):
        with pytest.raises(IndexError):
            system.change(**wrong)


def make_three_levels(dtype, **options):
    hsingle = {(0, 0): 1.0, (1, 1): 2.0, (2, 2): 4.0, (0, 1): 0.2, (1, 2): 0.3}
    si = StateIndexing(3, indexing='charge')
    return QuantumDot(hsingle, {}, si, mtype=dtype, **options)


def count_diagonalised(qd, change):
    """Number of new diagonalisations, if the matrix of the states with one electron is changed for a short time."""
    qd.diagonalise()
    number = qd.ndiagonalised
    ham = qd.hamlst[1]
    original = ham.copy()
    ham[:] = original + change
    qd.diagonalise()
    vals, vecs = qd.valslst[1], qd.vecslst[1]
    assert np.allclose(vecs @ np.diag(vals) @ vecs.conj().T, ham, atol=EPS, rtol=0)
    ham[:] = original
    return qd.ndiagonalised - number


@pytest.mark.parametrize('dtype', [np.float64, np.complex128])
def test_changed_hamiltonian(dtype):
    qd = make_three_levels(dtype)
    change = np.zeros((3, 3))
    assert count_diagonalised(qd, change) == 0
    # Also a very small change of one element is noticed
    for i, j in itertools.combinations_with_replacement(range(3), 2):
        change = np.zeros((3, 3))
        change[i, j] = change[j, i] = 1e-12 if i == j else 1e-16
        assert count_diagonalised(qd, change) == 1


@pytest.mark.parametrize('reuse', [True, False])
@pytest.mark.parametrize('dtype', [np.float64, np.complex128])
def test_shifted_hamiltonian(dtype, reuse):
    qd = make_three_levels(dtype, reuse_eigenvectors_after_shift=reuse)
    # The diagonal elements can also have rounding errors
    rounding_error = np.diag([1e-15, 0.0, 0.0])
    for change in (0.7 * np.eye(3), -30.0 * np.eye(3), rounding_error):
        assert count_diagonalised(qd, change) == (not reuse)


def test_wrong_hamiltonian():
    qd = QuantumDot({(i, i): i for i in range(3)}, {}, StateIndexing(3, indexing='charge'))
    qd.diagonalise()
    qd.hamlst[1][:] = np.nan
    # The second time is not taken as the unchanged matrix
    for _ in range(2):
        with pytest.raises(np.linalg.LinAlgError):
            qd.diagonalise()
    qd.hamlst[1][:] = np.eye(3)
    qd.diagonalise()
    assert np.allclose(qd.valslst[1], 1.0, atol=EPS, rtol=0)


@pytest.mark.parametrize('size', [2, 5, 13])
@pytest.mark.parametrize('dtype', [np.float64, np.complex128])
def test_eigenstates_of_matrices(size, dtype):
    # Large matrices without an imaginary part are diagonalised with real numbers
    ham = np.random.default_rng(0).normal(size=(size, size)).astype(dtype)
    ham += ham.T
    matrices = [ham]
    if dtype == np.complex128:
        # A small imaginary part is not lost
        matrices.append(ham.copy())
        matrices[1][0, 1] += 1e-3j
        matrices[1][1, 0] -= 1e-3j
    for matrix in matrices:
        hsingle = {(i, j): matrix[j, i] for i in range(size) for j in range(i, size)}
        qd = QuantumDot(hsingle, {}, StateIndexing(size, indexing='charge'), mtype=dtype)
        vals, vecs = qd.diagonalise_charge(1)
        ham1 = qd.hamlst[1]
        assert vecs.dtype == dtype and ham1.dtype == dtype
        assert np.allclose(vals, np.linalg.eigvalsh(matrix), atol=EPS * size, rtol=0)
        assert np.allclose(vecs @ np.diag(vals) @ vecs.conj().T, ham1, atol=EPS * size, rtol=0)
        assert np.allclose(vecs.conj().T @ vecs, np.eye(size), atol=EPS, rtol=0)


def test_real_and_complex_parameters():
    # The phases of the levels don't change the currents, but then the Hamiltonian is complex
    nsingle = 6
    rng = np.random.default_rng(0)
    hsingle = {(i, j): rng.normal() for i in range(nsingle) for j in range(i, nsingle)}
    tleads = {(lead, i): 0.1 * rng.normal() for lead in range(2) for i in range(nsingle)}
    currents = []
    for phases in (np.ones(nsingle), np.exp(1j * rng.normal(size=nsingle))):
        system = Builder(
            nsingle=nsingle, nleads=2, mulst=[0.3, -0.3], tlst=[0.5, 0.7], dband=50.0,
            hsingle={(i, j): value * phases[i] * phases[j].conjugate() for (i, j), value in hsingle.items()},
            coulomb={(i, j, j, i): 2.0 for i in range(nsingle) for j in range(i + 1, nsingle)},
            tleads={(lead, i): value * phases[i].conjugate() for (lead, i), value in tleads.items()},
        )  # fmt: skip
        system.solve()
        assert any(np.any(ham.imag != 0) for ham in system.qd.hamlst) == (len(currents) > 0)
        currents.append(system.current)
    assert np.allclose(*currents, atol=EPS, rtol=0)


@pytest.mark.parametrize('indexing', INDEXINGS)
def test_eigenstates_are_used_again(indexing):
    parameters = make_spinful_parameters() | {'indexing': indexing, 'kerntype': '1vN'}
    system = Builder(**parameters)
    system.solve()
    # The leads and the tunneling don't change the eigenstates
    number = system.qd.ndiagonalised
    parameters['mulst'][0] = 0.1
    parameters['tleads'][1, 1] = 0.25
    system.change(mulst={0: 0.1}, tleads={(1, 1): 0.25})
    system.solve()
    assert system.qd.ndiagonalised == number
    check_like_new(system, **parameters)

    parameters['hsingle'].update({(0, 1): 0.6, (2, 3): 0.6})
    system.change(hsingle={(0, 1): 0.6, (2, 3): 0.6})
    number = system.qd.ndiagonalised
    system.solve()
    assert system.qd.ndiagonalised > number
    check_like_new(system, **parameters)


@pytest.mark.parametrize('reuse', [True, False])
@pytest.mark.parametrize('indexing', INDEXINGS)
def test_gate_voltage(indexing, reuse):
    parameters = make_spinful_parameters() | {'indexing': indexing, 'kerntype': '1vN'}
    parameters['reuse_eigenvectors_after_shift'] = reuse
    system = Builder(**parameters)
    system.solve()
    # A gate voltage shifts all energies with the same charge by the same number
    for gate in (0.1, 0.5, -3.7):
        hsingle = {(i, i): parameters['hsingle'][i, i] + gate for i in range(4)}
        parameters['hsingle'].update(hsingle)
        system.change(hsingle=hsingle)
        number = system.qd.ndiagonalised
        system.solve()
        assert (system.qd.ndiagonalised == number) == reuse
        check_like_new(system, **parameters)


@pytest.mark.parametrize('make', [Builder, BuilderElPh])
def test_option_reuse_eigenvectors_after_shift(make):
    parameters = make_parameters() | (make_phonon_parameters() if make is BuilderElPh else {})
    system = make(**parameters)
    assert system.reuse_eigenvectors_after_shift
    system = make(**parameters, reuse_eigenvectors_after_shift=False)
    pickled = pickle.dumps(system.qd)
    for qd in (copy.deepcopy(system.qd), pickle.loads(pickled)):
        assert not qd.reuse_eigenvectors_after_shift
    system.solve()
    number = system.qd.ndiagonalised
    # The block without electrons is not changed
    for reuse, expected in ((False, 2 * number - 1), (True, 2 * number - 1), (False, 3 * number - 2)):
        system.reuse_eigenvectors_after_shift = reuse
        system.add(hsingle={(i, i): 0.1 for i in range(4)})
        system.solve()
        assert system.qd.ndiagonalised == expected


@pytest.mark.parametrize('indexing', INDEXINGS)
def test_rotated_matrices_are_used_again(indexing):
    parameters = make_spinful_parameters() | make_phonon_parameters() | {'indexing': indexing}
    parameters['velph'] = {(0, 0, 1): 0.2, (0, 2, 3): 0.2}
    system = BuilderElPh(**parameters)
    hsingle = {(i, i): parameters['hsingle'][i, i] + 0.3 for i in range(4)}
    for change, expected in (
        ({}, (1, 1)),
        ({'mulst': {0: 0.1}, 'tlst': {1: 0.7}, 'tlst_ph': {0: 0.6}}, (0, 0)),
        ({'hsingle': hsingle}, (0, 0)),
        ({'tleads': {(0, 0): 0.3}}, (1, 0)),
        ({'velph': {(0, 0, 1): 0.1, (0, 2, 3): 0.1}}, (0, 1)),
        ({'hsingle': {(0, 1): 0.7, (2, 3): 0.7}}, (1, 1)),
    ):
        before = system.leads.nrotations, system.baths.nrotations
        system.change(**change)
        system.solve()
        assert (system.leads.nrotations - before[0], system.baths.nrotations - before[1]) == expected
        for name, values in change.items():
            parameters[name].update(values)
        new = BuilderElPh(**parameters)
        new.solve()
        assert np.allclose(system.current, new.current, atol=EPS, rtol=0)


def test_arrays_changed_by_user():
    system = Builder(**make_parameters())
    system.solve()
    current, Ea, Tba = system.current.copy(), system.Ea.copy(), system.Tba.copy()

    # The results are overwritten by the next solution
    system.Ea[:] = 1.0
    system.Tba[:] = 0.0
    for vals, vecs in zip(system.qd.valslst, system.qd.vecslst):
        vals[:] = 2.0
        vecs[:] = 3.0
    system.solve()
    assert np.allclose(system.Ea, Ea, atol=EPS, rtol=0)
    assert np.allclose(system.Tba, Tba, atol=EPS, rtol=0)
    assert np.allclose(system.current, current, atol=EPS, rtol=0)

    # The Hamiltonian and the tunneling amplitudes in Fock basis are used by the next solution
    system.qd.hamlst[1][0, 0] += 0.5
    system.leads.Tba0[:] *= 2.0
    system.solve()
    assert np.allclose(system.qd.valslst[1], np.linalg.eigvalsh(system.qd.hamlst[1]), atol=EPS, rtol=0)
    vecs = construct_full_pmtr(system.qd.vecslst, system.si, complex)
    assert np.allclose(system.Tba, vecs.conj().T @ system.leads.Tba0 @ vecs, atol=EPS, rtol=0)


def test_copies_and_use_Tba0():
    system = Builder(**make_parameters())
    qd, si = copy.deepcopy(system.qd), copy.deepcopy(system.si)
    system.solve()
    qd.diagonalise()
    assert np.allclose(qd.Ea, system.Ea, atol=EPS, rtol=0)
    assert si.chargelst == system.si.chargelst

    system.leads.use_Tba0()
    assert np.array_equal(system.Tba, system.leads.Tba0)
    system.leads.rotate(system.qd.vecslst)
    assert not np.allclose(system.Tba, system.leads.Tba0)


def make_solved_system():
    system = Builder(**make_parameters() | {'mulst': [0.3, -0.3]})
    system.solve()
    return system


def set_wrong_number_of_leads(system):
    system.si.nleads = 50


@pytest.mark.parametrize(
    'change, error',
    [
        (lambda system: setattr(system.leads, 'mulst', np.zeros(1)), IndexError),
        (lambda system: system.change(mulst={2: 0.1}), IndexError),
        (lambda system: system.change(mulst={-3: 0.1}), IndexError),
        (lambda system: setattr(system.qd, 'Ea', np.zeros(2)), ValueError),
        (lambda system: setattr(system.leads, 'Tba0', np.zeros((1, 2, 2))), ValueError),
        (lambda system: setattr(system.leads, 'Tba', np.zeros((1, 2, 2), dtype=complex)), ValueError),
        (set_wrong_number_of_leads, IndexError),
        (lambda system: system.si.remove_fock_states([1, 2, 3, 7]), ValueError),
        (lambda system: system.leads.rotate(system.qd.vecslst[:2]), ValueError),
        (lambda system: system.leads.rotate([vecs[:1] for vecs in system.qd.vecslst]), ValueError),
        (lambda system: setitem(system.qd.hamlst, 1, np.eye(3)), ValueError),
        (lambda system: setattr(system.qd, 'hamlst', [np.eye(4)]), ValueError),
        (lambda system: system.qd.diagonalise_charge(17), IndexError),
        (lambda system: setattr(system.qd, 'si', StateIndexingDM(2, 'charge')), IndexError),
    ],
)
def test_wrong_input(change, error):
    # The compiled classes don't check the indices of the arrays, so they have to check the input
    system = make_solved_system()
    with pytest.raises(error):
        change(system)
        system.change(mulst={1: 0.2})
        system.solve()


def test_other_arrays_of_energies():
    expected = make_solved_system().Ea
    for energies in ([0.0] * 16, np.zeros(32)[::2], np.zeros(16, dtype=np.float32)):
        system = make_solved_system()
        system.qd.Ea = energies
        system.qd.diagonalise()
        assert system.qd.Ea is energies
        assert np.allclose(energies, expected, atol=1e-6, rtol=0)


def test_states_without_hamiltonian():
    Tba = np.zeros((2, 2, 2), dtype=complex)
    Tba[:, 0, 1] = Tba[:, 1, 0] = 0.1
    system = BuilderManyBody(Ea=np.array([0.0, 0.1]), Na=[0, 1], Tba=Tba, mulst=[0.3, 0], tlst=[1.0, 1.0], dband=50.0)
    system.solve(qdq=False)
    assert abs(system.current[0]) > 1e-3
    with pytest.raises(IndexError):
        system.solve()
    assert system.Ea.tolist() == [0.0, 0.1]


def make_phonon_system():
    system = BuilderElPh(**make_parameters() | make_phonon_parameters())
    system.solve()
    return system


@pytest.mark.parametrize('copied', [copy.deepcopy, lambda part: pickle.loads(pickle.dumps(part))])
def test_copies_of_solved_system(copied):
    system = make_phonon_system()
    system.qd.note, system.leads.note, system.baths.note = 'dot', 'leads', 'baths'
    qd, leads, baths = copied(system.qd), copied(system.leads), copied(system.baths)
    assert (qd.note, leads.note, baths.note) == ('dot', 'leads', 'baths')
    qd.diagonalise()
    leads.rotate(qd.vecslst)
    baths.rotate(qd.vecslst)
    assert np.allclose(qd.Ea, system.qd.Ea, atol=EPS, rtol=0)
    assert np.allclose(abs(leads.Tba), abs(system.leads.Tba), atol=EPS, rtol=0)
    assert np.allclose(abs(baths.Vbbp), abs(system.baths.Vbbp), atol=EPS, rtol=0)


@pytest.mark.parametrize('indexing', INDEXINGS)
def test_new_matrices_of_the_user(indexing):
    # A new matrix is used in the same way as changed elements
    systems = [Builder(**make_spinful_parameters() | {'indexing': indexing}) for _ in range(3)]
    for system in systems:
        system.solve()
    hamlst = copy.deepcopy(systems[0].qd.hamlst)
    for ham in flatten_arrays(hamlst):
        if ham is not None:
            ham += 0.3 * np.diag(np.arange(len(ham)))
    for charge, ham in enumerate(hamlst):
        systems[0].qd.hamlst[charge] = ham
    systems[1].qd.hamlst = hamlst
    for old, new in zip(flatten_arrays(systems[2].qd.hamlst), flatten_arrays(hamlst)):
        if old is not None:
            old[:] = new
    energies = systems[2].Ea.copy()
    for system in systems:
        system.solve()
    assert np.allclose(systems[0].Ea, systems[2].Ea, atol=EPS, rtol=0)
    assert np.allclose(systems[1].Ea, systems[2].Ea, atol=EPS, rtol=0)
    assert not np.allclose(systems[2].Ea, energies)


def test_methods_of_the_user():
    # A function of the user, and a method of a subclass, are used by solve()
    calls = []
    system = make_phonon_system()
    system.qd.diagonalise = lambda: calls.append('dot')
    system.leads.rotate = lambda vecslst: calls.append('leads')
    system.baths.rotate = lambda vecslst: calls.append('baths')
    system.solve()
    assert calls == ['dot', 'leads', 'baths']

    class MyLeads(LeadsTunneling):
        def rotate(self, vecslst, indexing=None):
            calls.append('subclass')
            super().rotate(vecslst, indexing)

    system = make_solved_system()
    expected, old = system.current.copy(), system.leads
    system.leads = MyLeads(2, old.tleads, system.si, old.mulst, old.tlst, old.dlst)
    system.appr = system.Approach(system)
    system.solve()
    assert calls[3:] == ['subclass']
    assert np.allclose(system.current, expected, atol=EPS, rtol=0)
