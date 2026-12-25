# cython: boundscheck=False
# cython: cdivision=True
# cython: infertypes=False
# cython: initializedcheck=False
# cython: nonecheck=False
# cython: profile=False
# cython: wraparound=False

"""Module containing cython functions, which generate first order Pauli kernel.
   For docstrings see documentation of module pauli."""

# Python imports

import numpy as np

from ...wrappers.mytypes import doublenp

# Cython imports

cimport numpy as np

from ...specfunc.c_specfunc cimport func_pauli
from ..c_aprclass cimport Approach
from ..c_kernel_handler cimport KernelHandler

# ---------------------------------------------------------------------------------------------------
# Pauli master equation
# ---------------------------------------------------------------------------------------------------
cdef class ApproachPauli(Approach):

    kerntype = 'Pauli'
    no_coherences = True

    def get_kern_size(self):
        return self.si.npauli

    cdef void prepare_arrays(self) noexcept:
        Approach.prepare_arrays(self)
        nleads, ndm1 = self.si.nleads, self.si.ndm1
        self.paulifct = np.zeros((nleads, ndm1, 2), dtype=doublenp)

        self._paulifct = self.paulifct
        self._rez_real = np.zeros(2, dtype=doublenp)

    cdef void clean_arrays(self) noexcept:
        Approach.clean_arrays(self)
        self._paulifct[:] = 0.0

    cpdef void generate_fct(self) noexcept:
        cdef KernelHandler kh = self._kernel_handler
        cdef long_t itype = self.funcp.itype

        cdef long_t i, l, c, b, cb
        cdef double_t Ecb, xcb

        for i in range(kh.ndm1):
            c = kh.all_ba[i, 0]
            b = kh.all_ba[i, 1]
            cb = kh.ind_ba[i, 2]
            Ecb = self._Ea[c] - self._Ea[b]
            for l in range(kh.nleads):
                xcb = (self._Tba[l, b, c] * self._Tba[l, c, b]).real
                # Without tunneling the factors stay zero
                if xcb == 0.0:
                    continue
                func_pauli(
                    Ecb, self._mulst[l], self._tlst[l], self._dlst[l, 0], self._dlst[l, 1], itype, self._rez_real
                )
                self._paulifct[l, cb, 0] = xcb * self._rez_real[0]
                self._paulifct[l, cb, 1] = xcb * self._rez_real[1]

    cpdef void generate_kern(self) noexcept:
        cdef KernelHandler kh = self._kernel_handler

        cdef long_t i, l, bb, cc, cb
        cdef double_t rate_bc, rate_cb

        for i in range(kh.ndm1):
            cc = kh.ind_ba[i, 0]
            bb = kh.ind_ba[i, 1]
            cb = kh.ind_ba[i, 2]
            # An electron tunnels into the state b, which gives the state c, and the other way round
            rate_bc, rate_cb = 0, 0
            for l in range(kh.nleads):
                rate_bc += self._paulifct[l, cb, 0]
                rate_cb += self._paulifct[l, cb, 1]
            if kh.unique_ba[i, 0]:
                kh.set_matrix_element_pauli(-rate_cb, rate_bc, cc, bb)
            if kh.unique_ba[i, 1]:
                kh.set_matrix_element_pauli(-rate_bc, rate_cb, bb, cc)

    cpdef void generate_current(self) noexcept:
        cdef KernelHandler kh = self._kernel_handler

        cdef long_t i, l, cb
        cdef double_t phi0_b, phi0_c, Ecb, fct

        for i in range(kh.ndm1):
            phi0_c = self._phi0[kh.ind_ba[i, 0]]
            phi0_b = self._phi0[kh.ind_ba[i, 1]]
            cb = kh.ind_ba[i, 2]
            Ecb = self._Ea[kh.all_ba[i, 0]] - self._Ea[kh.all_ba[i, 1]]
            for l in range(kh.nleads):
                fct = phi0_b * self._paulifct[l, cb, 0] - phi0_c * self._paulifct[l, cb, 1]
                self._current[l] += fct
                self._energy_current[l] += Ecb * fct

        for l in range(kh.nleads):
            self._heat_current[l] = self._energy_current[l] - self._current[l] * self._mulst[l]
# ---------------------------------------------------------------------------------------------------
