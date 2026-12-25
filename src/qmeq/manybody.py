"""
Module containing operators, which act on many-body (Fock) states.

A state is given by its Lin index, which is an integer with one bit for each single-particle state.
The single-particle state 0 is the highest bit.
"""

import numpy as np

# These are used instead of the row number for the states, which are not in the matrix
REMOVED_STATE = -1
OTHER_STATE = -2


def is_odd(bits):
    """Checks if the number of the bits, which are equal to one, is odd."""
    return bits.bit_count() % 2 == 1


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

    def __init__(self, removed, added, value, nsingle):
        self.nsingle = nsingle
        self.value = value
        # The bits of the states in removed and added, and the bits which determine the fermion sign
        self.removed, self.added, self.sign_bits = 0, 0, 0
        for i in removed:
            self.append_annihilation(self.get_bit(i))
        for i in added:
            self.append_creation(self.get_bit(i))

    def get_bit(self, i):
        """Gives the bit of the single-particle state i."""
        # Negative numbers count from the last state, as in a list
        position = i if i >= 0 else i + self.nsingle
        if not 0 <= position < self.nsingle:
            raise IndexError(f'The single-particle state {i} is out of range, because nsingle={self.nsingle}')
        return 1 << (self.nsingle - 1 - position)

    def append_annihilation(self, bit):
        """Removes an electron after the previous operators. It can't be removed twice."""
        self.append_sign(bit)
        if self.removed & bit:
            self.value = 0
        self.removed |= bit

    def append_creation(self, bit):
        """Adds an electron after the previous operators. It can't be added twice."""
        self.append_sign(bit)
        if self.added & bit:
            self.value = 0
        self.added |= bit

    def append_sign(self, bit):
        """Includes the fermion sign, which is minus for an odd number of electrons in the higher bits."""
        higher = -2 * bit
        # The electrons, which were there from the beginning, and the ones added by the previous operators
        self.sign_bits ^= higher & ~self.removed
        if is_odd(higher & self.added):
            self.value = -self.value

    def acts_on(self, state):
        """Checks if the electrons can be removed from the state and added to it."""
        return state & self.removed == self.removed and state & ~self.removed & self.added == 0

    def get_state(self, state):
        """Gives the state after the electrons are removed and added."""
        return state & ~self.removed | self.added

    def get_value(self, state):
        """Gives the matrix element between the state and get_state(state)."""
        return -self.value if is_odd(state & self.sign_bits) else self.value


def add_term(matrix, term, states, rows):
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
    for col in range(len(states)):
        state = states[col]
        if not term.acts_on(state):
            continue
        new_state = term.get_state(state)
        row = rows[new_state]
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
    rows = np.full(2**si.nsingle, OTHER_STATE)
    if si.removed_fock_states is not None:
        rows[si.removed_fock_states == 1] = REMOVED_STATE
    for row, ind in enumerate(row_states):
        rows[si.i[ind]] = row
    return rows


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
    states = [si.i[ind] for ind in col_states]
    rows = number_rows(row_states, si)
    for removed, added, value in terms:
        term = OperatorTerm(removed, added, value, si.nsingle)
        if term.value != 0:
            add_term(result, term, states, rows)
    if result is not matrix:
        # NumPy warns, if the imaginary part of a complex number is discarded
        matrix[...] = result if np.iscomplexobj(matrix) or result.imag.any() else result.real
