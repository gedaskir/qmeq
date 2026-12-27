from .rotation cimport Coupling


cdef class PhononBaths(Coupling):

    cdef public dict velph
    cdef public object tlst_ph
    cdef public object dlst_ph
    cdef public object bath_func
