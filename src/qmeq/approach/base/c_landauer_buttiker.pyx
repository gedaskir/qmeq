# cython: boundscheck=False
# cython: cdivision=True
# cython: infertypes=False
# cython: initializedcheck=False
# cython: nonecheck=False
# cython: profile=False
# cython: wraparound=False

"""Module containing cython functions for exact transport calculations without interaction.
   For docstrings see documentation of module landauer_buttiker."""

# Python imports

import numpy as np

from ...leadstun import make_tleads_array
from ...qdot import make_hsingle_mtr
from ...wrappers.mytypes import complexnp
from ...wrappers.mytypes import doublenp

from .landauer_buttiker import ApproachLandauerButtiker as ApproachLandauerButtikerPy

# Cython imports

cimport numpy as np

from libc.math cimport M_PI
from libc.math cimport isfinite

from ...specfunc.c_specfunc cimport func_landauer_buttiker
from ...wrappers.c_mytypes cimport complex_t
from ...wrappers.c_mytypes cimport double_t
from ...wrappers.c_mytypes cimport long_t


cdef inline double_t abs2(complex_t z) noexcept nogil:
    return z.real * z.real + z.imag * z.imag


cdef bint is_equal(complex_t [:, ::1] a, complex_t [:, ::1] b) noexcept nogil:
    """Checks if two matrices are equal."""
    cdef long_t i, j
    if a.shape[0] != b.shape[0] or a.shape[1] != b.shape[1]:
        return False
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            if a[i, j] != b[i, j]:
                return False
    return True


cdef double_t get_norm2(complex_t [:, ::1] a) noexcept nogil:
    """Gives the sum of the squared absolute values."""
    cdef long_t i, j
    cdef double_t norm2 = 0.0
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            norm2 += abs2(a[i, j])
    return norm2


# ---------------------------------------------------------------------------------------------------
# Landauer-Buttiker approach
# ---------------------------------------------------------------------------------------------------
class ApproachLandauerButtiker(ApproachLandauerButtikerPy):
    """
    The Python class, where the loops over the levels and leads are compiled.
    """

    kerntype = 'LandauerButtiker'

    def generate_heff(self):
        self.check_parameters()
        qd, si = self.qd, self.si
        hsingle_np = make_hsingle_mtr(qd.hsingle, si.nsingle, complexnp, qd.herm_hs)
        tleads_np = make_tleads_array(self.leads.tleads, si)
        cdef complex_t [:, ::1] hsingle = hsingle_np
        cdef complex_t [:, ::1] tleads = tleads_np
        properties = self.funcp.landauer_buttiker
        is_same = self.heff is not None and is_equal(hsingle, self.hsingle_mtr) and is_equal(tleads, self.tleads_mtr)
        if is_same and properties.reuse_levels:
            return

        cdef long_t nleads = tleads.shape[0], nsingle = tleads.shape[1]
        cdef long_t i, j, l
        cdef double_t norm2 = get_norm2(hsingle), diff2 = 0.0, max_error = properties.max_hermitian_error
        cdef complex_t rez

        if not (isfinite(norm2) and isfinite(get_norm2(tleads))):
            raise ValueError('hsingle and tleads have to be finite')
        heff_np = np.empty((nsingle, nsingle), dtype=complexnp)
        cdef complex_t [:, ::1] heff = heff_np
        for i in range(nsingle):
            for j in range(nsingle):
                diff2 += abs2(hsingle[i, j] - hsingle[j, i].conjugate())
                rez = hsingle[j, i]
                for l in range(nleads):
                    rez -= 1j * M_PI * tleads[l, i] * tleads[l, j].conjugate()
                heff[i, j] = rez
        if diff2 > max_error * max_error * norm2:
            raise ValueError('hsingle has to be Hermitian')
        self.hsingle_mtr, self.tleads_mtr, self.heff = hsingle_np, tleads_np, heff_np
        self.has_levels, self.nenergies = False, 0

    def generate_amplitudes(self):
        properties = self.funcp.landauer_buttiker
        cdef complex_t [:, ::1] tleads = self.tleads_mtr
        cdef complex_t [:, :] vecs = self.vecs
        cdef complex_t [:, :] inv_vecs = self.inv_vecs
        cdef complex_t [:] vals = self.vals
        cdef long_t nleads = tleads.shape[0], nsingle = tleads.shape[1]
        cdef long_t ndecoupled = 0
        cdef long_t i, k, l
        cdef double_t cond2, width, total_width = 2 * M_PI * get_norm2(tleads)
        cdef double_t max_cond2 = properties.max_condition_number**2, min_width = properties.min_relative_width
        cdef complex_t rez_in, rez_out

        self.is_exceptional = False
        self.amp_in = np.empty((nsingle, nleads), dtype=complexnp)
        self.amp_out = np.empty((nleads, nsingle), dtype=complexnp)
        cdef complex_t [:, ::1] amp_in = self.amp_in
        cdef complex_t [:, ::1] amp_out = self.amp_out

        for k in range(nsingle):
            cond2, width = 0.0, 0.0
            for i in range(nsingle):
                cond2 += abs2(inv_vecs[k, i])
            # This is also true if cond2 is not finite
            if not cond2 < max_cond2:
                self.is_exceptional = True
                return
            for l in range(nleads):
                rez_in, rez_out = 0.0, 0.0
                for i in range(nsingle):
                    rez_in += inv_vecs[k, i] * tleads[l, i]
                    rez_out += tleads[l, i].conjugate() * vecs[i, k]
                amp_in[k, l] = rez_in
                amp_out[l, k] = rez_out
                width += 2 * M_PI * abs2(rez_in) / cond2
            if width <= min_width * total_width:
                amp_in[k, :] = 0.0
                width = 1.0
                ndecoupled += 1
            vals[k] = vals[k].real - 0.5j * width
        self.ndecoupled = ndecoupled

    def generate_currentfct(self):
        cdef complex_t [:] vals = self.vals
        cdef complex_t [:, ::1] amp_in = self.amp_in
        cdef complex_t [:, ::1] amp_out = self.amp_out
        cdef long_t nleads = amp_out.shape[0], nsingle = amp_out.shape[1]
        cdef long_t k, kp, l
        cdef complex_t rez

        self.inv_differences = np.empty((nsingle, nsingle), dtype=complexnp)
        self.currentfct = np.zeros((nleads, nsingle), dtype=complexnp)
        cdef complex_t [:, ::1] inv_differences = self.inv_differences
        cdef complex_t [:, ::1] currentfct = self.currentfct

        for k in range(nsingle):
            for kp in range(nsingle):
                inv_differences[k, kp] = 1 / (vals[k] - vals[kp].conjugate())
                rez = 0.0
                for l in range(nleads):
                    rez = rez + amp_in[k, l] * amp_in[kp, l].conjugate()
                rez = rez * inv_differences[k, kp]
                for l in range(nleads):
                    currentfct[l, k] = currentfct[l, k] + rez * amp_out[l, kp].conjugate()

    def make_leadfct(self, mulst, tlst):
        leadfct = np.empty(mulst.shape + self.vals.shape, dtype=complexnp)
        cdef complex_t [:] vals = self.vals
        cdef double_t [:] mu = mulst.ravel()
        cdef double_t [:] temp = tlst.ravel()
        cdef complex_t [:, ::1] rez = leadfct.reshape(-1, vals.shape[0])
        cdef long_t i, k

        for i in range(rez.shape[0]):
            for k in range(rez.shape[1]):
                rez[i, k] = func_landauer_buttiker(vals[k], mu[i], temp[i])
        return leadfct

    def solve_kern(self):
        cdef complex_t [:, ::1] amp_in = self.amp_in
        cdef complex_t [:, ::1] leadfct = self.leadfct
        cdef complex_t [:, ::1] inv_differences = self.inv_differences
        cdef long_t nleads = leadfct.shape[0], nsingle = leadfct.shape[1]
        cdef long_t k, kp, l
        cdef complex_t rez

        dm_levels_np = np.empty((nsingle, nsingle), dtype=complexnp)
        cdef complex_t [:, ::1] dm_levels = dm_levels_np
        for k in range(nsingle):
            for kp in range(k + 1):
                rez = 0.0
                for l in range(nleads):
                    rez += (leadfct[l, k] - leadfct[l, kp].conjugate()) * amp_in[k, l] * amp_in[kp, l].conjugate()
                rez = rez * inv_differences[k, kp]
                dm_levels[k, kp] = rez
                dm_levels[kp, k] = rez.conjugate()

        self.dm_single[:] = self.vecs @ dm_levels_np @ self.vecs.conj().T
        self.success = True

    def make_currents(self, leadfct_np):
        cdef complex_t [:, :, ::1] leadfct = leadfct_np
        cdef complex_t [:, ::1] amp_in = self.amp_in
        cdef complex_t [:, ::1] amp_out = self.amp_out
        cdef complex_t [:, ::1] currentfct = self.currentfct
        cdef complex_t [:, ::1] inv_differences = self.inv_differences
        cdef complex_t [:] vals = self.vals
        cdef long_t nleads = leadfct.shape[0], npoints = leadfct.shape[1], nsingle = leadfct.shape[2]
        cdef long_t i, k, kp, l
        cdef complex_t average, rez

        current_np = np.zeros((nleads, npoints), dtype=doublenp)
        energy_current_np = np.zeros((nleads, npoints), dtype=doublenp)
        cdef double_t [:, ::1] current = current_np
        cdef double_t [:, ::1] energy_current = energy_current_np
        # The function without the average, the amplitudes multiplied by it, and the outflow for one level
        cdef complex_t [:, ::1] arrays = np.empty((3, nleads), dtype=complexnp)
        cdef complex_t [::1] fct = arrays[0]
        cdef complex_t [::1] amp_fct = arrays[1]
        cdef complex_t [::1] outflow = arrays[2]

        for i in range(npoints):
            for k in range(nsingle):
                average = 0.0
                for l in range(nleads):
                    average = average + leadfct[l, i, k]
                average = average / nleads
                for l in range(nleads):
                    fct[l] = leadfct[l, i, k] - average
                    amp_fct[l] = amp_in[k, l] * fct[l]
                    outflow[l] = 0.0
                for kp in range(nsingle):
                    rez = 0.0
                    for l in range(nleads):
                        rez = rez + amp_fct[l] * amp_in[kp, l].conjugate()
                    rez = rez * inv_differences[k, kp]
                    for l in range(nleads):
                        outflow[l] = outflow[l] + rez * amp_out[l, kp].conjugate()
                for l in range(nleads):
                    rez = 4 * M_PI * amp_out[l, k] * (currentfct[l, k] * fct[l] - outflow[l])
                    current[l, i] += rez.real
                    energy_current[l, i] += (rez * vals[k]).real
        return current_np, energy_current_np
