from .indexing cimport StateIndexing
from .operators cimport OperatorTerm
from .qdot cimport BlockList

from .wrappers.c_mytypes cimport long_t
from .wrappers.c_mytypes cimport complex_t


cdef class BlockRotation:

    # The number of calculated rotations
    cdef public long_t nrotations

    cdef StateIndexing si
    cdef bint is_tunneling
    cdef bint is_full

    # Matrix and two blocks for each product, and matrix and the ranges of states for each compared or copied part
    cdef long_t npairs
    cdef long_t [:, ::1] pairs
    cdef long_t [:, ::1] parts

    cdef complex_t [:, :, ::1] last_matrices
    cdef complex_t [:, :, ::1] last_result
    cdef complex_t [::1] last_vecs
    cdef complex_t [::1] full_vecs
    cdef complex_t [::1] conj_vecs
    cdef complex_t [::1] work

    cdef int find_parts(self, long_t nmatrices) except -1
    cdef int find_pairs(self, long_t nmatrices) except -1
    cdef long_t get_next_block(self, long_t lead, long_t block) noexcept

    cdef void rotate(
        self, complex_t [:, :, ::1] matrices, complex_t [::1] vecs, complex_t [:, :, ::1] result
    ) noexcept
    cdef bint is_changed(self, complex_t [:, :, ::1] matrices, complex_t [::1] vecs) noexcept nogil
    cdef void copy(self, complex_t [:, :, ::1] source, complex_t [:, :, ::1] target) noexcept nogil
    cdef void set_vectors(self, complex_t [::1] vecs) noexcept
    cdef void multiply(
        self, complex_t* matrix, complex_t* conj_vecs1, int n1, complex_t* vecs2, int n2, complex_t* result
    ) noexcept nogil


cdef class Coupling:

    # Contains the attributes which are added by the user
    cdef dict __dict__
    cdef object __weakref__

    cdef public object mtype

    cdef StateIndexing indexing
    cdef OperatorTerm term
    cdef BlockRotation rotation
    cdef bint is_tunneling

    # Many-body matrices in Fock basis and in the eigenbasis, or None if they are not made yet
    cdef object fock_
    cdef object eigen_
    cdef complex_t [:, :, ::1] fock
    cdef complex_t [:, :, ::1] eigen

    cdef Py_ssize_t get_nmatrices(self) noexcept
    cdef dict get_values(self)
    cdef int add_terms(self, dict values) except -1

    cdef int reset(self) except -1
    cdef int prepare(self) except -1
    cdef int prepare_eigen(self) except -1
    cdef object get_matrices(self, object matrices)
    cpdef set_fock(self, object value)
    cpdef set_eigen(self, object value)
    cdef int rotate_blocks(self, complex_t [::1] vecs) except -1
