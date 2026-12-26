# cython: boundscheck=False
# cython: cdivision=True
# cython: initializedcheck=False
# cython: wraparound=False

"""
Module containing operators, which act on many-body (Fock) states.

A state is given by its Lin index, which is an integer with one bit for each single-particle state.
The single-particle state 0 is the highest bit.
"""

import cython
import numpy as np

from .helpers import is_real_type

from cython.cimports.qmeq.wrappers.c_mytypes import complex_t
from cython.cimports.qmeq.wrappers.c_mytypes import long_t

# These are used instead of the row number for the states, which are not in the matrix
REMOVED_STATE = -1
OTHER_STATE = -2


@cython.final
@cython.cclass
class OperatorTerm:
    """
    Product of annihilation and creation operators, which is multiplied by a number.

    The same object can be used for many terms: start() begins a new term, and then annihilate() and create()
    append the operators. The attributes are declared in operators.pxd.

    Parameters
    ----------
    nsingle : int
        Number of single-particle states.
    mtype : type
        Type of the matrices, for example, float or complex.
    """

    def __init__(self, nsingle, mtype=complex):
        self.nsingle = nsingle
        self.is_real = is_real_type(mtype)
        self.start(0.0)

    @staticmethod
    def is_odd(bits):
        """
        Checks if the number of the bits, which are equal to one, is odd.

        The bits are divided into two halves, and the upper half is combined with the lower half by ^ (XOR).
        If both halves have a one at the same place, these two ones disappear (1 ^ 1 = 0). All other ones stay.
        So the number of ones becomes smaller by an even number, and it is odd or even as before. After six steps
        only one of the 64 bits is left, which is 1 for an odd number.

        For example, 10110010 has four ones: 1011 ^ 0010 = 1001, then 10 ^ 01 = 11, and then 1 ^ 1 = 0 (even).
        """
        # The upper half is not set to zero after a step, because the next steps don't use it
        bits ^= bits >> 32
        bits ^= bits >> 16
        bits ^= bits >> 8
        bits ^= bits >> 4
        bits ^= bits >> 2
        bits ^= bits >> 1
        return bits & 1

    def start(self, value):
        """Starts a new term, which is only a number."""
        if self.is_real and value.imag != 0:
            # NumPy warns that the imaginary part is discarded
            value = np.array(value).astype(float)
        self.value = value
        # The bits of the removed and added electrons, and the bits which determine the fermion sign
        self.removed, self.added, self.sign_bits = 0, 0, 0
        return 0

    def get_bit(self, i):
        """Gives the bit of the single-particle state i."""
        # Negative numbers count from the last state, as in a list
        position: long_t = i if i >= 0 else i + self.nsingle
        if not 0 <= position < self.nsingle:
            raise IndexError(f'The single-particle state {i} is out of range, because nsingle={self.nsingle}')
        one: long_t = 1
        return one << (self.nsingle - 1 - position)

    def annihilate(self, i):
        """Removes an electron from the state i after the previous operators. It can't be removed twice."""
        bit: long_t = self.get_bit(i)
        self.append_sign(bit)
        if self.removed & bit:
            self.value = 0
        self.removed |= bit
        return 0

    def create(self, i):
        """Adds an electron to the state i after the previous operators. It can't be added twice."""
        bit: long_t = self.get_bit(i)
        self.append_sign(bit)
        if self.added & bit:
            self.value = 0
        self.added |= bit
        return 0

    def append_sign(self, bit):
        """Includes the fermion sign, which is minus for an odd number of electrons in the higher bits."""
        higher: long_t = -2 * bit
        # The electrons, which were there from the beginning, and the ones added by the previous operators
        self.sign_bits ^= higher & ~self.removed
        if OperatorTerm.is_odd(higher & self.added):
            self.value = -self.value

    def acts_on(self, state):
        """Checks if the electrons can be removed from the state and added to it."""
        return state & self.removed == self.removed and state & ~self.removed & self.added == 0

    def get_state(self, state):
        """Gives the state after the electrons are removed and added."""
        return state & ~self.removed | self.added

    def get_value(self, state):
        """Gives the matrix element between the state and get_state(state)."""
        return -self.value if OperatorTerm.is_odd(state & self.sign_bits) else self.value

    def add_to_rows(self, matrix, states, rows):
        """
        Adds the matrix elements to a matrix, which has only some of the many-body states as rows and columns.

        Parameters
        ----------
        matrix : ndarray
            (Modifies) Matrix of the operator.
        states : ndarray
            States for the columns of the matrix.
        rows : ndarray
            rows[state] is the row number of the state, REMOVED_STATE, or OTHER_STATE.
        """
        col: long_t
        row: long_t
        state: long_t
        new_state: long_t
        if self.value == 0:
            return 0
        for col in range(states.shape[0]):
            state = states[col]
            if not self.acts_on(state):
                continue
            new_state = self.get_state(state)
            row = rows[new_state]
            if row >= 0:
                # Not +=, because C on Windows has no operators for complex numbers
                matrix[row, col] = matrix[row, col] + self.get_value(state)
            elif row == OTHER_STATE:
                raise self.make_error(state)
        return 0

    def add_to_matrix(self, matrix, si):
        """
        Adds the matrix elements between all many-body states.

        Parameters
        ----------
        matrix : ndarray
            (Modifies) nmany by nmany array.
        si : StateIndexing
            StateIndexing object.
        """
        col: long_t
        row: long_t
        state: long_t
        new_state: long_t
        if self.value == 0:
            return 0
        if matrix.shape[0] < si.states.shape[0] or matrix.shape[1] < si.states.shape[0]:
            raise ValueError(f'The matrix is too small for {si.states.shape[0]} many-body states')
        for col in range(si.states.shape[0]):
            state = si.states[col]
            if self.acts_on(state):
                new_state = self.get_state(state)
                row = si.numbers[new_state]
                # The number is -1 for the removed states
                if row >= 0:
                    # Not +=, because C on Windows has no operators for complex numbers
                    matrix[row, col] = matrix[row, col] + self.get_value(state)
        return 0

    def add_to_blocks(self, blocks, offsets, is_used, si):
        """
        Adds the matrix elements to a matrix, which has only blocks on the diagonal.

        Parameters
        ----------
        blocks : ndarray
            (Modifies) The elements of all blocks one after another.
        offsets : ndarray
            offsets[block] is the position of the first element of the block.
        is_used : ndarray
            Shows, which blocks are used.
        si : StateIndexing
            StateIndexing object.
        """
        block: long_t
        size: long_t
        col: long_t
        ind: long_t
        place: long_t
        state: long_t
        new_state: long_t
        if self.value == 0:
            return 0
        if is_used.shape[0] != si.nblocks or blocks.shape[0] < offsets[si.nblocks]:
            raise ValueError(f'The matrix is not for {si.states.shape[0]} many-body states')
        for block in range(si.nblocks):
            if not is_used[block]:
                continue
            size = si.get_block_size(block)
            for col in range(size):
                state = si.states[si.block_states[si.block_start[block] + col]]
                if not self.acts_on(state):
                    continue
                new_state = self.get_state(state)
                ind = si.numbers[new_state]
                if ind < 0:
                    continue
                if si.block[ind] != block:
                    raise self.make_error(state)
                place = offsets[block] + si.position[ind] * size + col
                # Not +=, because C on Windows has no operators for complex numbers
                blocks[place] = blocks[place] + self.get_value(state)
        return 0

    def make_error(self, state):
        new_state: long_t = self.get_state(state)
        return ValueError(
            f'The state |{state:0{self.nsingle}b}> is coupled to |{new_state:0{self.nsingle}b}>, '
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
    rows: long_t[::1] = rows_np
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
        List of (removed, added, value). The electrons are removed from and then added to these single-particle states.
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
    result_view: complex_t[:, :] = result
    states: long_t[::1] = np.empty(len(col_states), dtype=np.int64)
    for col, ind in enumerate(col_states):
        states[col] = si.i[ind]
    rows: long_t[::1] = number_rows(row_states, si)
    term: OperatorTerm = OperatorTerm(si.nsingle)
    for removed, added, value in terms:
        term.start(value)
        for i in removed:
            term.annihilate(i)
        for i in added:
            term.create(i)
        term.add_to_rows(result_view, states, rows)
    if result is not matrix:
        # NumPy warns, if the imaginary part of a complex number is discarded
        matrix[...] = result if np.iscomplexobj(matrix) or result.imag.any() else result.real
