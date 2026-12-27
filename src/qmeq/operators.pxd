from .indexing cimport StateIndexing

from .wrappers.c_mytypes cimport bool_t
from .wrappers.c_mytypes cimport long_t
from .wrappers.c_mytypes cimport complex_t


cdef class OperatorTerm:

    cdef long_t nsingle
    cdef bint is_real
    cdef long_t removed
    cdef long_t added
    cdef long_t sign_bits
    cdef complex_t value

    @staticmethod
    cdef bint is_odd(long_t bits) noexcept nogil

    cdef int start(self, complex_t value) except -1
    cdef Py_ssize_t get_bit(self, long_t i) except -1
    cdef int annihilate(self, long_t i) except -1
    cdef int create(self, long_t i) except -1
    cdef void append_sign(self, long_t bit) noexcept nogil

    cdef bint acts_on(self, long_t state) noexcept nogil
    cdef long_t get_state(self, long_t state) noexcept nogil
    cdef complex_t get_value(self, long_t state) noexcept nogil

    cdef int add_to_rows(self, complex_t[:, :] matrix, long_t[::1] states, long_t[::1] rows) except -1
    cdef int add_to_matrix(self, complex_t[:, ::1] matrix, StateIndexing si) except -1
    cdef int add_to_blocks(
        self, complex_t[::1] blocks, long_t[::1] offsets, bool_t[::1] is_used, StateIndexing si
    ) except -1
    cdef object make_error(self, long_t state)
