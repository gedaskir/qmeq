import numpy as np
cimport numpy as np

from ..wrappers.c_mytypes cimport bool_t
from ..wrappers.c_mytypes cimport int_t
from ..wrappers.c_mytypes cimport long_t
from ..wrappers.c_mytypes cimport double_t
from ..wrappers.c_mytypes cimport complex_t

cdef double_t pi
cdef double_t cabs(complex_t z) noexcept nogil
cdef double_t fermi_func(double_t) noexcept nogil

cdef int_t func_pauli(double_t, double_t, double_t, double_t, double_t, int_t, double_t [:]) noexcept

cdef int_t func_1vN(double_t, double_t, double_t, double_t, double_t, int_t, int_t, complex_t [:]) noexcept

cdef complex_t func_landauer_buttiker(complex_t, double_t, double_t) noexcept nogil

cdef complex_t digamma(complex_t) noexcept nogil
cdef complex_t polygamma(complex_t, long_t) noexcept nogil
cdef double_t diff_fermi(double_t, double_t sign=*) noexcept nogil
cdef double_t phi(double_t, double_t, double_t, double_t sign=*) noexcept nogil
cdef double_t bose(double_t, double_t sign=*) noexcept nogil
cdef double_t diff_phi(double_t, double_t sign=*) noexcept nogil
cdef double_t diff2_phi(double_t, double_t sign=*) noexcept nogil
cdef double_t delta_phi(double_t, double_t, double_t, double_t, double_t sign=*) noexcept nogil
cdef complex_t integralD(
    double_t p1,
    double_t eta1,
    double_t E1,
    double_t E2,
    double_t E3,
    double_t T1,
    double_t T2,
    double_t mu1,
    double_t mu2,
    double_t D,
    double_t[:, :] b_and_R,
    bint ImGamma,
) noexcept nogil
cdef complex_t integralX(
    double_t p1,
    double_t eta1,
    double_t E1,
    double_t E2,
    double_t E3,
    double_t T1,
    double_t T2,
    double_t mu1,
    double_t mu2,
    double_t D,
    double_t[:, :] b_and_R,
    bint ImGamma,
) noexcept nogil
cdef double_t[:, :] BW_Ozaki(double_t BW) noexcept
cdef void diag_matrix_multiply(double_t[:], double_t[:, :]) noexcept
