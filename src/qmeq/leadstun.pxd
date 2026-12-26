from .rotation cimport Coupling

from .wrappers.c_mytypes cimport double_t


cdef class LeadsTunneling(Coupling):

    cdef public dict tleads
    cdef public object tleads_array
    cdef public object dlst

    # The arrays are changed in place, because the approaches use them
    cdef object mulst_
    cdef object tlst_
    cdef double_t [::1] mulst_view
    cdef double_t [::1] tlst_view
