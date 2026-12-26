from .indexing cimport StateIndexing

from .wrappers.c_mytypes cimport bool_t
from .wrappers.c_mytypes cimport long_t
from .wrappers.c_mytypes cimport complex_t


cdef dict update_values(dict values, dict new_values, bint updateq)
cdef int add_values(dict values, dict new_values) except -1
cdef Py_ssize_t get_index(Py_ssize_t i, Py_ssize_t size) except -1


cdef class OperatorTerm:

    cdef long_t nsingle
    cdef bint is_real
    cdef long_t removed
    cdef long_t added
    cdef long_t sign_bits
    cdef complex_t value

    cdef int start(self, complex_t value) except -1
    cdef Py_ssize_t get_bit(self, long_t i) except -1
    cdef int annihilate(self, long_t i) except -1
    cdef int create(self, long_t i) except -1
    cdef void append_sign(self, long_t bit) noexcept nogil

    cdef bint acts_on(self, long_t state) noexcept nogil
    cdef long_t get_state(self, long_t state) noexcept nogil
    cdef complex_t get_value(self, long_t state) noexcept nogil

    cdef int add_to_matrix(self, complex_t[:, ::1] matrix, StateIndexing si) except -1
    cdef int add_to_blocks(
        self, complex_t[::1] blocks, long_t[::1] offsets, bool_t[::1] is_used, StateIndexing si
    ) except -1
    cdef object make_error(self, long_t state)
