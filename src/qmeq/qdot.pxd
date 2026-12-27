from .indexing cimport StateIndexing
from .operators cimport OperatorTerm

from .wrappers.c_lapack cimport LapackSolverEVD
from .wrappers.c_mytypes cimport bool_t
from .wrappers.c_mytypes cimport long_t
from .wrappers.c_mytypes cimport double_t
from .wrappers.c_mytypes cimport complex_t


cdef class BlockList(list):

    # All parts one after another
    cdef complex_t [::1] values


cdef class QuantumDot:

    # Contains the attributes which are added by the user
    cdef dict __dict__
    cdef object __weakref__

    cdef public dict hsingle
    cdef public dict coulomb
    cdef public object mtype
    cdef public object Ea_ext
    cdef public bint herm_hs
    cdef public bint herm_c
    cdef public bint m_less_n
    cdef public bint ham_ssq_q
    cdef public bint reuse_eigenvectors_after_shift
    # The number of diagonalised matrices
    cdef public long_t ndiagonalised

    cdef StateIndexing indexing
    cdef OperatorTerm term
    cdef LapackSolverEVD solver

    cdef bint is_prepared
    cdef bint is_real
    cdef bint is_ssq
    cdef bool_t [::1] is_used
    cdef bool_t [::1] is_diagonalised

    # The blocks are stored one after another. The Hamiltonian has C order, and the eigenvectors Fortran order
    cdef complex_t [::1] ham
    cdef complex_t [::1] vecs
    cdef double_t [::1] vals
    # The last diagonalised Hamiltonian and its eigenstates
    cdef complex_t [::1] last_ham
    cdef complex_t [::1] last_vecs
    cdef double_t [::1] last_vals

    # The parts of the arrays for the user, or None if they are not made yet
    cdef BlockList ham_list
    cdef BlockList vals_list
    cdef BlockList vecs_list

    # The energies in the order of the states
    cdef object Ea_
    cdef double_t [::1] energies

    # The eigenstates of the total spin for 'ssq' indexing
    cdef complex_t [::1] basis
    cdef complex_t [::1] ssq_vecs
    cdef double_t [::1] ssq_vals

    cdef int prepare(self) except -1
    cdef int add_terms(self, dict hsingle, dict coulomb) except -1

    cdef bint is_lowest_spin(self, long_t block) noexcept nogil
    cdef bint has_eigenstates(self, long_t block, double_t *shift) noexcept nogil
    cdef int diagonalise_block(self, long_t block) except -1
    cdef int diagonalise_multiplets(self, long_t block) except -1
    cdef void set_multiplets(self, long_t charge, long_t ssq, int nstates) noexcept
    cdef int check_solution(self, long_t block) except -1
    cdef void copy_eigenstates(self, long_t block, double_t shift) noexcept
    cdef int set_Ea(self) except -1
