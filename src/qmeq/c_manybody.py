# cython: boundscheck=False
# cython: cdivision=True
# cython: initializedcheck=False
# cython: wraparound=False

"""
Module containing operators, which act on many-body (Fock) states.

A state is given by its Lin index, which is an integer with one bit for each single-particle state.
The single-particle state 0 is the highest bit.

The module is written in the Python syntax of Cython 3 and compiled during the installation.
After it is edited, it has to be compiled again, otherwise the old version is used.
"""

import cython
import numpy as np

# These are used instead of the row number for the states, which are not in the matrix
REMOVED_STATE = -1
OTHER_STATE = -2


@cython.cfunc
@cython.inline
@cython.nogil
@cython.exceptval(check=False)
def is_odd(bits: cython.longlong) -> cython.bint:
    """Checks if the number of the bits, which are equal to one, is odd."""
    # Each line moves the parity of two halves to the lower half
    bits ^= bits >> 32
    bits ^= bits >> 16
    bits ^= bits >> 8
    bits ^= bits >> 4
    bits ^= bits >> 2
    bits ^= bits >> 1
    return bits & 1


@cython.final
@cython.cclass
class OperatorTerm:
    """
    Product of annihilation and creation operators, which is multiplied by a number.

    Parameters
    ----------
    removed : tuple
        Single-particle states, from which the electrons are removed, in the given order.
    added : tuple
        Single-particle states, to which the electrons are added after that, in the given order.
    value : complex
        The number.
    nsingle : int
        Number of single-particle states.
    """

    nsingle: cython.longlong
    removed: cython.longlong
    added: cython.longlong
    sign_bits: cython.longlong
    value: cython.doublecomplex

    def __init__(self, removed, added, value, nsingle):
        self.nsingle = nsingle
        self.value = value
        # The bits of the states in removed and added, and the bits which determine the fermion sign
        self.removed, self.added, self.sign_bits = 0, 0, 0
        for i in removed:
            self.append_annihilation(self.get_bit(i))
        for i in added:
            self.append_creation(self.get_bit(i))

    @cython.cfunc
    @cython.exceptval(-1)
    def get_bit(self, i: cython.longlong) -> cython.longlong:
        """Gives the bit of the single-particle state i."""
        # Negative numbers count from the last state, as in a list
        position: cython.longlong = i if i >= 0 else i + self.nsingle
        if not 0 <= position < self.nsingle:
            raise IndexError(f'The single-particle state {i} is out of range, because nsingle={self.nsingle}')
        one: cython.longlong = 1
        return one << (self.nsingle - 1 - position)

    @cython.cfunc
    def append_annihilation(self, bit: cython.longlong):
        """Removes an electron after the previous operators. It can't be removed twice."""
        self.append_sign(bit)
        if self.removed & bit:
            self.value = 0
        self.removed |= bit

    @cython.cfunc
    def append_creation(self, bit: cython.longlong):
        """Adds an electron after the previous operators. It can't be added twice."""
        self.append_sign(bit)
        if self.added & bit:
            self.value = 0
        self.added |= bit

    @cython.cfunc
    def append_sign(self, bit: cython.longlong):
        """Includes the fermion sign, which is minus for an odd number of electrons in the higher bits."""
        higher: cython.longlong = -2 * bit
        # The electrons, which were there from the beginning, and the ones added by the previous operators
        self.sign_bits ^= higher & ~self.removed
        if is_odd(higher & self.added):
            self.value = -self.value

    @cython.cfunc
    @cython.inline
    @cython.exceptval(check=False)
    def acts_on(self, state: cython.longlong) -> cython.bint:
        """Checks if the electrons can be removed from the state and added to it."""
        return state & self.removed == self.removed and state & ~self.removed & self.added == 0

    @cython.cfunc
    @cython.inline
    @cython.exceptval(check=False)
    def get_state(self, state: cython.longlong) -> cython.longlong:
        """Gives the state after the electrons are removed and added."""
        return state & ~self.removed | self.added

    @cython.cfunc
    @cython.inline
    @cython.exceptval(check=False)
    def get_value(self, state: cython.longlong) -> cython.doublecomplex:
        """Gives the matrix element between the state and get_state(state)."""
        return -self.value if is_odd(state & self.sign_bits) else self.value


@cython.cfunc
def add_term(
    matrix: cython.doublecomplex[:, :], term: OperatorTerm, states: cython.longlong[::1], rows: cython.longlong[::1]
):
    """
    Adds the matrix elements of one term of an operator.

    Parameters
    ----------
    matrix : ndarray
        (Modifies) Matrix of the operator.
    term : OperatorTerm
        The term.
    states : ndarray
        States for the columns of the matrix.
    rows : ndarray
        rows[state] is the row number of the state, REMOVED_STATE, or OTHER_STATE.
    """
    col: cython.Py_ssize_t
    for col in range(states.shape[0]):
        state: cython.longlong = states[col]
        if not term.acts_on(state):
            continue
        new_state: cython.longlong = term.get_state(state)
        row: cython.longlong = rows[new_state]
        if row >= 0:
            matrix[row, col] += term.get_value(state)
        elif row == OTHER_STATE:
            raise ValueError(
                f'The state |{state:0{term.nsingle}b}> is coupled to |{new_state:0{term.nsingle}b}>, '
                'which has different quantum numbers. This is not possible for the used indexing'
            )


def number_rows(row_states, si):
    """
    Finds the rows of a matrix, which correspond to the Fock states.

    Parameters
    ----------
    row_states : list
        Indices of the many-body states for the rows.
    si : StateIndexing
        StateIndexing or StateIndexingDM object.

    Returns
    -------
    rows : ndarray
        rows[state] is the row number of the state, REMOVED_STATE, or OTHER_STATE.
    """
    rows_np = np.empty(2**si.nsingle, dtype=np.int64)
    rows: cython.longlong[::1] = rows_np
    rows[:] = OTHER_STATE
    if si.removed_fock_states is not None:
        rows_np[si.removed_fock_states == 1] = REMOVED_STATE
    for row, ind in enumerate(row_states):
        rows[si.i[ind]] = row
    return rows_np


def add_operator(matrix, terms, row_states, col_states, si):
    r"""
    Adds the matrix elements of an operator between many-body states to a matrix.

    Parameters
    ----------
    matrix : ndarray
        (Modifies) Array with the dimensions len(row_states) and len(col_states).
    terms : list
        List of (removed, added, value), which are described in OperatorTerm.
        For example, :math:`U d_m^{\dagger} d_n^{\dagger} d_k d_l` is ((l, k), (n, m), U).
    row_states, col_states : list
        Indices of the many-body states for the rows and the columns.
    si : StateIndexing
        StateIndexing or StateIndexingDM object.
    """
    if matrix.shape != (len(row_states), len(col_states)):
        raise ValueError(f'The matrix {matrix.shape} is for {len(row_states)} and {len(col_states)} states')
    if not terms:
        return
    result = matrix if matrix.dtype == complex else matrix.astype(complex)
    result_view: cython.doublecomplex[:, :] = result
    states: cython.longlong[::1] = np.empty(len(col_states), dtype=np.int64)
    for col, ind in enumerate(col_states):
        states[col] = si.i[ind]
    rows: cython.longlong[::1] = number_rows(row_states, si)
    for removed, added, value in terms:
        term = OperatorTerm(removed, added, value, si.nsingle)
        if term.value != 0:
            add_term(result_view, term, states, rows)
    if result is not matrix:
        # NumPy warns, if the imaginary part of a complex number is discarded
        matrix[...] = result if np.iscomplexobj(matrix) or result.imag.any() else result.real
