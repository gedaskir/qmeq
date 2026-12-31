from ..wrappers.c_mytypes cimport long_t
from ..wrappers.c_mytypes cimport double_t


cdef class Sweep:

    cdef public object appr
    cdef public object points
    cdef public bint qdq
    cdef public bint rotateq
    cdef public dict options

    # The arrays of the leads during the sweep, and the values for all points
    cdef double_t [::1] mulst
    cdef double_t [::1] tlst
    cdef double_t [:, ::1] all_mulst
    cdef double_t [:, ::1] all_tlst

    cdef void set_leads(self, long_t point) noexcept
