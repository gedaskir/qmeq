import numpy as np
cimport numpy as np


cdef class LapackSolver:

    cdef int info
    cdef bint make_copy

    cdef double* a_double_pointer
    cdef double* b_double_pointer

    cdef double [:, :] a_double
    cdef double [:, :] a_double_copy

    cdef void solve(self) noexcept

    cdef void determine_pointer_a(self, a, make_copy) noexcept
    cdef void determine_pointer_b(self, b) noexcept
    cdef void make_copy_of_a_double(self) noexcept


cdef class LapackSolverXGESV(LapackSolver):

    cdef int n
    # a
    cdef int nrhs
    cdef int lda
    cdef int* ipiv
    # b
    cdef int ldb
    # info


cdef class LapackSolverDGESV(LapackSolverXGESV):
    pass


cdef class SmallSolverDGESV(LapackSolverDGESV):
    pass


cdef class LapackSolverXGELSD(LapackSolver):

    cdef int m
    cdef int n
    cdef int nrhs
    # a
    cdef int lda
    # b
    cdef int ldb
    cdef double* s
    cdef double rcond
    cdef int rank
    cdef double* work
    cdef int lwork
    cdef int* iwork
    # info

    cdef int liwork

    cdef void determine_work_size(self) noexcept


cdef class LapackSolverDGELSD(LapackSolverXGELSD):
    pass


cdef class LapackSolverEVD:

    cdef int info
    cdef int lwork
    cdef int lrwork
    cdef int liwork

    cdef double complex [::1] work
    cdef double complex [::1] matrix
    cdef double complex [::1] product
    cdef double [::1] matrix_real
    cdef double [::1] rwork
    cdef int [::1] iwork

    cdef void solve(self, const double complex* ham, int n, double* vals, double complex* vecs) noexcept nogil
    cdef void solve_in_basis(
        self, const double complex* ham, int n, double complex* basis, int m, double* vals, double complex* vecs
    ) noexcept nogil
    cdef void solve_real(self, int n, double* vals, double complex* vecs) noexcept nogil
    cdef void solve_complex(self, int n, double* vals, double complex* vecs) noexcept nogil
