# cython: boundscheck=False
# cython: cdivision=True
# cython: infertypes=False
# cython: initializedcheck=False
# cython: nonecheck=False
# cython: profile=False
# cython: wraparound=False

# Python imports

import numpy as np

# Cython imports

cimport numpy as np

from libc.math cimport fabs
from libc.stdlib cimport malloc, free

cimport scipy.linalg.cython_blas
cimport scipy.linalg.cython_lapack


cdef class LapackSolver:

    cdef void solve(self) noexcept:
        pass

    cdef void determine_pointer_a(self, a, make_copy) noexcept:
        self.make_copy = make_copy
        cdef double [:, :] a_matrix

        if make_copy:
            self.a_double = a
            self.a_double_copy = np.array(a)
            a_matrix = self.a_double_copy
        else:
            a_matrix = a

        self.a_double_pointer = &a_matrix[0, 0]

    cdef void determine_pointer_b(self, b) noexcept:
        cdef double [:] b_vector
        cdef double [:, :] b_matrix

        if len(b.shape) == 1:
            b_vector = b
            self.b_double_pointer = &b_vector[0]
        else:
            b_matrix = b
            self.b_double_pointer = &b_matrix[0, 0]

    cdef void make_copy_of_a_double(self) noexcept:
        if self.make_copy:
            self.a_double_copy[:] = self.a_double


# ------------------------------------------
# XGESV
# ------------------------------------------
cdef class LapackSolverXGESV(LapackSolver):

    def __init__(self, a, b):
        self.n = a.shape[0]
        self.nrhs = 1 if len(b.shape) == 1 else b.shape[1]
        self.lda = self.n
        self.ldb = max(self.n, self.nrhs)

        self.ipiv = <int*> malloc(self.n * sizeof(int))
        if not self.ipiv:
            raise MemoryError()

    def __dealloc__(self):
        free(self.ipiv)


cdef class LapackSolverDGESV(LapackSolverXGESV):

    def __init__(self, a, b, make_copy=False):
        LapackSolverXGESV.__init__(self, a, b)
        self.determine_pointer_a(a, make_copy)
        self.determine_pointer_b(b)

    cdef void solve(self) noexcept:
        self.make_copy_of_a_double()
        scipy.linalg.cython_lapack.dgesv(
            & self.n,
            & self.nrhs,
            self.a_double_pointer,
            & self.lda,
            self.ipiv,
            self.b_double_pointer,
            & self.ldb,
            & self.info)


cdef class SmallSolverDGESV(LapackSolverDGESV):
    """
    The same as LapackSolverDGESV with one right hand side, but without LAPACK.

    For small matrices LAPACK needs more time for the checks and the choice of the method than for the solution.
    """

    cdef void solve(self) noexcept:
        self.make_copy_of_a_double()
        self.info = solve_small(self.n, self.a_double_pointer, self.b_double_pointer)


cdef int solve_small(int n, double *a, double *b) noexcept nogil:
    """
    Solves a.x=b by Gaussian elimination with row pivoting.

    The matrix a is in Fortran order, and x is stored in b.
    """
    cdef int i, j, k, pivot
    cdef double fct
    cdef double *a_k
    cdef double *a_j

    for k in range(n):
        a_k = a + k * n
        pivot = k
        for i in range(k + 1, n):
            if fabs(a_k[i]) > fabs(a_k[pivot]):
                pivot = i
        if a_k[pivot] == 0.0:
            return k + 1
        if pivot != k:
            for j in range(k, n):
                a_j = a + j * n
                a_j[k], a_j[pivot] = a_j[pivot], a_j[k]
            b[k], b[pivot] = b[pivot], b[k]
        # Eliminate the unknown k from the equations below
        for i in range(k + 1, n):
            a_k[i] /= a_k[k]
            b[i] -= a_k[i] * b[k]
        for j in range(k + 1, n):
            a_j = a + j * n
            fct = a_j[k]
            for i in range(k + 1, n):
                a_j[i] -= a_k[i] * fct

    for k in range(n - 1, -1, -1):
        a_k = a + k * n
        b[k] /= a_k[k]
        for i in range(k):
            b[i] -= a_k[i] * b[k]
    return 0


# ------------------------------------------
# XGELSD
# ------------------------------------------
cdef class LapackSolverXGELSD(LapackSolver):

    def __init__(self, a, b):
        self.m = a.shape[0]
        self.n = a.shape[1]
        self.nrhs = 1 if len(b.shape) == 1 else b.shape[1]
        self.lda = self.m
        self.ldb = max(self.m, self.n)
        self.rcond = -1

        self.s = <double*> malloc(min(self.m, self.n) * sizeof(double))
        if not self.s:
            raise MemoryError()

        self.determine_work_size()

        self.iwork = <int*> malloc(self.liwork * sizeof(int))
        if not self.iwork:
            raise MemoryError()

    cdef void determine_work_size(self) noexcept:
        pass

    def __dealloc__(self):
        free(self.s)
        free(self.iwork)


cdef class LapackSolverDGELSD(LapackSolverXGELSD):

    def __init__(self, a, b, make_copy=False):
        LapackSolverXGELSD.__init__(self, a, b)
        self.determine_pointer_a(a, make_copy)
        self.determine_pointer_b(b)

        self.work = <double*> malloc(self.lwork * sizeof(double))
        if not self.work:
            raise MemoryError()

    def __dealloc__(self):
        free(self.work)

    cdef void determine_work_size(self) noexcept:
        self.lwork = -1
        cdef double lwork

        scipy.linalg.cython_lapack.dgelsd(
            & self.m,
            & self.n,
            & self.nrhs,
            self.a_double_pointer,
            & self.lda,
            self.b_double_pointer,
            & self.ldb,
            self.s,
            & self.rcond,
            & self.rank,
            & lwork,
            & self.lwork,
            & self.liwork,
            & self.info)

        self.lwork = int(lwork)

    cdef void solve(self) noexcept:
        self.make_copy_of_a_double()
        scipy.linalg.cython_lapack.dgelsd(
            & self.m,
            & self.n,
            & self.nrhs,
            self.a_double_pointer,
            & self.lda,
            self.b_double_pointer,
            & self.ldb,
            self.s,
            & self.rcond,
            & self.rank,
            self.work,
            & self.lwork,
            self.iwork,
            & self.info)


# ------------------------------------------
# DSYEVD and ZHEEVD
# ------------------------------------------
cdef bint is_real(const double complex* matrix, int size) noexcept nogil:
    cdef int i
    for i in range(size):
        if matrix[i].imag != 0:
            return False
    return True


cdef class LapackSolverEVD:
    """
    Finds the eigenstates of hermitian matrices with up to nmax rows. The work arrays are made only once.

    The matrices are in C order, as in NumPy. The eigenvectors are the columns of a matrix in Fortran order.
    """

    def __init__(self, nmax):
        cdef int n = max(nmax, 1)
        cdef double complex lwork
        cdef double rwork
        cdef int iwork

        # Smaller matrices need smaller work arrays
        self.lwork, self.lrwork, self.liwork = -1, -1, -1
        self.matrix = np.zeros(n * n, dtype=np.complex128)
        scipy.linalg.cython_lapack.zheevd(
            'V', 'L', & n, & self.matrix[0], & n, & rwork, & lwork, & self.lwork, & rwork, & self.lrwork,
            & iwork, & self.liwork, & self.info)

        self.lwork = max(int(lwork.real), 2 * n + n * n)
        # The larger one of 1 + 5 * n + 2 * n**2 (ZHEEVD), and 1 + 6 * n + 2 * n**2 (DSYEVD)
        self.lrwork = 1 + 6 * n + 2 * n * n
        self.liwork = 3 + 5 * n
        self.product = np.zeros(n * n, dtype=np.complex128)
        self.work = np.zeros(self.lwork, dtype=np.complex128)
        self.matrix_real = np.zeros(n * n, dtype=np.float64)
        self.rwork = np.zeros(self.lrwork, dtype=np.float64)
        self.iwork = np.zeros(self.liwork, dtype=np.intc)

    cdef void solve(self, const double complex* ham, int n, double* vals, double complex* vecs) noexcept nogil:
        cdef int i, j
        # LAPACK needs Fortran order
        for i in range(n):
            for j in range(n):
                vecs[i + j * n] = ham[i * n + j]
        # It is faster for large matrices without an imaginary part
        if n > 10 and is_real(ham, n * n):
            self.solve_real(n, vals, vecs)
        else:
            self.solve_complex(n, vals, vecs)

    cdef void solve_in_basis(
        self, const double complex* ham, int n, double complex* basis, int m, double* vals, double complex* vecs
    ) noexcept nogil:
        """Finds only the eigenstates made from the m columns of the real matrix basis, and expresses them in it."""
        cdef double complex one = 1.0, zero = 0.0
        cdef int i, j
        for i in range(n):
            for j in range(n):
                self.matrix[i + j * n] = ham[i * n + j]
        scipy.linalg.cython_blas.zgemm(
            'N', 'N', & n, & m, & n, & one, & self.matrix[0], & n, basis, & n, & zero, & self.product[0], & n)
        scipy.linalg.cython_blas.zgemm(
            'T', 'N', & m, & m, & n, & one, basis, & n, & self.product[0], & n, & zero, vecs, & m)
        if n > 10 and is_real(ham, n * n):
            self.solve_real(m, vals, vecs)
        else:
            self.solve_complex(m, vals, vecs)

    cdef void solve_real(self, int n, double* vals, double complex* vecs) noexcept nogil:
        cdef int i
        for i in range(n * n):
            self.matrix_real[i] = vecs[i].real
        scipy.linalg.cython_lapack.dsyevd(
            'V', 'L', & n, & self.matrix_real[0], & n, vals, & self.rwork[0], & self.lrwork,
            & self.iwork[0], & self.liwork, & self.info)
        for i in range(n * n):
            vecs[i] = self.matrix_real[i]

    cdef void solve_complex(self, int n, double* vals, double complex* vecs) noexcept nogil:
        scipy.linalg.cython_lapack.zheevd(
            'V', 'L', & n, vecs, & n, vals, & self.work[0], & self.lwork, & self.rwork[0], & self.lrwork,
            & self.iwork[0], & self.liwork, & self.info)
