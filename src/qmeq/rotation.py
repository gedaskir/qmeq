# cython: boundscheck=False
# cython: cdivision=True
# cython: initializedcheck=False
# cython: wraparound=False

"""Module for expressing many-body matrices in the eigenbasis of the quantum dot."""

import copyreg

import cython
import numpy as np

from .operators import is_c_array
from .operators import is_real_type
from .wrappers.mytypes import complexnp
from .wrappers.mytypes import longnp

from cython.cimports.libc.string import memcmp
from cython.cimports.libc.string import memcpy
from cython.cimports.scipy.linalg.cython_blas import zgemm

from cython.cimports.qmeq.indexing import StateIndexing
from cython.cimports.qmeq.operators import OperatorTerm
from cython.cimports.qmeq.qdot import BlockList
from cython.cimports.qmeq.wrappers.c_mytypes import complex_t
from cython.cimports.qmeq.wrappers.c_mytypes import long_t


@cython.cclass
class BlockRotation:
    """
    Calculates V^(-1).M.V for many-body matrices M, where V are the eigenvectors of the quantum dot.

    The last result is used if the matrices and the eigenvectors are not changed. All arrays are made only once.
    The attributes are declared in rotation.pxd.

    Parameters
    ----------
    si : StateIndexing
        StateIndexing object.
    nmatrices : int
        Number of matrices, which is the number of leads or baths.
    is_tunneling : bool
        The matrices connect the states with one electron more or less, or the states with the same charge.
    """

    def __init__(self, si: StateIndexing, nmatrices, is_tunneling):
        si.use_states()
        self.si, self.is_tunneling, self.is_full = si, is_tunneling, si.indexing == 'Lin'
        self.nrotations = 0
        nmany: long_t = si.states.shape[0]
        largest: long_t = nmany if self.is_full else 0
        size: long_t = si.block_offset[si.nblocks]
        block: long_t
        for block in range(si.nblocks):
            largest = max(largest, si.get_block_size(block))
        self.find_parts(nmatrices)
        self.find_pairs(0 if self.is_full else nmatrices)
        self.last_matrices, self.last_result = np.zeros((2, nmatrices, nmany, nmany), dtype=complexnp)
        self.last_vecs = np.zeros(size, dtype=complexnp)
        self.full_vecs = np.zeros(nmany**2 if self.is_full else 0, dtype=complexnp)
        self.conj_vecs = np.zeros(nmany**2 if self.is_full else size, dtype=complexnp)
        self.work = np.zeros(largest**2, dtype=complexnp)

    def find_parts(self, nmatrices):
        """Finds the parts of the matrices, which can be different from zero."""
        si: StateIndexing = self.si
        nmany: long_t = si.states.shape[0]
        ncharge: long_t = 1 if self.is_full else si.ncharge - 1 if self.is_tunneling else si.ncharge
        charge: long_t
        next_charge: long_t
        i: long_t
        k: long_t = 0
        self.parts = np.zeros((ncharge * nmatrices, 5), dtype=longnp)
        for charge in range(ncharge):
            next_charge = charge + 1 if self.is_tunneling else charge
            for i in range(nmatrices):
                self.parts[k, 0] = i
                if self.is_full:
                    # The full matrices are multiplied, also between the states with different charge
                    self.parts[k, 2], self.parts[k, 4] = nmany, nmany
                else:
                    # The approaches use all matrix elements between the neighbouring charges, or for the same charge
                    self.parts[k, 1] = si.block_start[si.charge_blocks[charge]]
                    self.parts[k, 2] = si.block_start[si.charge_blocks[charge + 1]]
                    self.parts[k, 3] = si.block_start[si.charge_blocks[next_charge]]
                    self.parts[k, 4] = si.block_start[si.charge_blocks[next_charge + 1]]
                k += 1
        return 0

    def find_pairs(self, nmatrices):
        """Finds the blocks of the Hamiltonian, which are coupled by each matrix."""
        si: StateIndexing = self.si
        i: long_t
        block: long_t
        next_block: long_t
        self.npairs = 0
        self.pairs = np.zeros((nmatrices * si.nblocks, 3), dtype=longnp)
        for i in range(nmatrices):
            for block in range(si.nblocks):
                next_block = self.get_next_block(i, block) if self.is_tunneling else block
                if next_block >= 0 and si.get_block_size(block) > 0 and si.get_block_size(next_block) > 0:
                    self.pairs[self.npairs, 0] = i
                    self.pairs[self.npairs, 1] = block
                    self.pairs[self.npairs, 2] = next_block
                    self.npairs += 1
        return 0

    def get_next_block(self, lead, block):
        """Gives the block with one electron more, which comes from the lead. It is -1 if there is none."""
        si: StateIndexing = self.si
        charge: long_t = si.block_charge[block]
        next_block: long_t
        sz: long_t
        if charge + 1 >= si.ncharge:
            return -1
        if not si.has_spin:
            return si.charge_blocks[charge + 1]
        # Leads in the first half have spin up, so they change sz by +1, and the others by -1
        sz = si.block_sz[block] + (1 if lead < si.nleads // 2 else -1)
        for next_block in range(si.charge_blocks[charge + 1], si.charge_blocks[charge + 2]):
            if si.block_sz[next_block] == sz:
                return next_block
        return -1

    def rotate(self, matrices, vecs, result):
        """
        Rotates the matrices.

        Parameters
        ----------
        matrices : ndarray
            nmatrices by nmany by nmany array with the matrices in Fock basis.
        vecs : ndarray
            Eigenvectors of all blocks one after another. Each block has Fortran order.
        result : ndarray
            (Modifies) nmatrices by nmany by nmany array.
        """
        si: StateIndexing = self.si
        nmany: cython.int = matrices.shape[1]
        k: long_t
        l: long_t
        start1: long_t
        start2: long_t
        block1: long_t
        block2: long_t
        n1: cython.int
        n2: cython.int
        if self.nrotations == 0 or self.is_changed(matrices, vecs):
            self.nrotations += 1
            memcpy(cython.address(self.last_vecs[0]), cython.address(vecs[0]), vecs.shape[0] * cython.sizeof(complex_t))
            self.copy(matrices, self.last_matrices)
            self.set_vectors(vecs)
            if self.is_full:
                for l in range(matrices.shape[0]):
                    self.multiply(
                        cython.address(matrices[l, 0, 0]),
                        cython.address(self.conj_vecs[0]), nmany,
                        cython.address(self.full_vecs[0]), nmany,
                        cython.address(self.last_result[l, 0, 0]),
                    )  # fmt: skip
            for k in range(self.npairs):
                l, block1, block2 = self.pairs[k, 0], self.pairs[k, 1], self.pairs[k, 2]
                start1, start2 = si.block_start[block1], si.block_start[block2]
                n1, n2 = si.get_block_size(block1), si.get_block_size(block2)
                self.multiply(
                    cython.address(matrices[l, start1, start2]),
                    cython.address(self.conj_vecs[si.block_offset[block1]]), n1,
                    cython.address(vecs[si.block_offset[block2]]), n2,
                    cython.address(self.last_result[l, start1, start2]),
                )  # fmt: skip
        self.copy(self.last_result, result)

    def is_changed(self, matrices, vecs):
        """Compares the matrices and the eigenvectors with the last ones."""
        l: long_t
        k: long_t
        row: long_t
        first: long_t
        size: cython.size_t = vecs.shape[0] * cython.sizeof(complex_t)
        if memcmp(cython.address(vecs[0]), cython.address(self.last_vecs[0]), size) != 0:
            return True
        for k in range(self.parts.shape[0]):
            l, first = self.parts[k, 0], self.parts[k, 3]
            size = (self.parts[k, 4] - first) * cython.sizeof(complex_t)
            if size == 0:
                continue
            for row in range(self.parts[k, 1], self.parts[k, 2]):
                if memcmp(
                    cython.address(matrices[l, row, first]), cython.address(self.last_matrices[l, row, first]), size
                ) != 0:  # fmt: skip
                    return True
        return False

    def copy(self, source, target):
        """Copies the matrix elements, which can be different from zero, and their hermitian conjugates."""
        l: long_t
        k: long_t
        row: long_t
        col: long_t
        for k in range(self.parts.shape[0]):
            l = self.parts[k, 0]
            for row in range(self.parts[k, 1], self.parts[k, 2]):
                for col in range(self.parts[k, 3], self.parts[k, 4]):
                    target[l, row, col] = source[l, row, col]
                    if self.is_tunneling and not self.is_full:
                        target[l, col, row] = source[l, row, col].conjugate()

    def set_vectors(self, vecs):
        """Makes the arrays of the eigenvectors, which are needed for the products."""
        si: StateIndexing = self.si
        nmany: long_t = si.states.shape[0]
        i: long_t
        row: long_t
        col: long_t
        block: long_t
        size: long_t
        place: long_t
        if not self.is_full:
            for i in range(vecs.shape[0]):
                self.conj_vecs[i] = vecs[i].conjugate()
            return
        for block in range(si.nblocks):
            size = si.get_block_size(block)
            for col in range(size):
                for row in range(size):
                    # Both arrays have Fortran order
                    place = si.block_states[si.block_start[block] + row]
                    place += nmany * si.block_states[si.block_start[block] + col]
                    self.full_vecs[place] = vecs[si.block_offset[block] + row + size * col]
                    self.conj_vecs[place] = self.full_vecs[place].conjugate()

    def multiply(self, matrix, conj_vecs1, n1, vecs2, n2, result):
        """Calculates V1^(-1).M.V2 for a part of a many-body matrix with n1 rows and n2 columns."""
        nmany: cython.int = self.last_result.shape[1]
        one: complex_t = 1.0
        zero: complex_t = 0.0
        work: cython.pointer(complex_t) = cython.address(self.work[0])
        # BLAS uses Fortran order, so these are the products of the transposed matrices
        zgemm(
            b'T', b'N', cython.address(n2), cython.address(n1), cython.address(n2), cython.address(one),
            vecs2, cython.address(n2), matrix, cython.address(nmany), cython.address(zero), work, cython.address(n2),
        )  # fmt: skip
        zgemm(
            b'N', b'N', cython.address(n2), cython.address(n1), cython.address(n1), cython.address(one),
            work, cython.address(n2), conj_vecs1, cython.address(n1), cython.address(zero),
            result, cython.address(nmany),
        )  # fmt: skip


def flatten_arrays(lst):
    """Gives a list of all arrays in nested lists or tuples."""
    if isinstance(lst, (list, tuple)):
        return [array for item in lst for array in flatten_arrays(item)]
    return [lst]


@cython.cclass
class Coupling:
    """
    Many-body matrices of the coupling between the quantum dot and the leads or baths.

    This is the base class of LeadsTunneling and PhononBaths. The matrices in Fock basis are made when they are used
    for the first time. The attributes are declared in rotation.pxd.

    Parameters
    ----------
    si : StateIndexing
        StateIndexing object.
    mtype : type
        Type of the matrices, for example, float or complex.
    is_tunneling : bool
        The matrices connect the states with one electron more or less, or the states with the same charge.
    """

    def __init__(self, si, mtype, is_tunneling):
        self.indexing, self.mtype, self.is_tunneling = si, mtype, is_tunneling
        self.reset()

    @property
    def si(self):
        return self.indexing

    @si.setter
    def si(self, value):
        is_same: cython.bint = value.nmany == self.indexing.nmany and value.indexing == self.indexing.indexing
        self.indexing, self.rotation = value, None
        if not is_same:
            self.reset()

    @property
    def nrotations(self):
        """Number of the calculated rotations. The last result is used if nothing is changed."""
        return 0 if self.rotation is None else self.rotation.nrotations

    def __reduce__(self):
        return copyreg.__newobj__, (type(self),), self.__getstate__()

    def __getstate__(self):
        return self.indexing, self.mtype, self.is_tunneling, self.fock_, self.eigen_, vars(self)

    def __setstate__(self, state):
        self.indexing, self.mtype, self.is_tunneling, fock, eigen, attributes = state
        self.reset()
        # The indexing can be a copy which is not complete yet, so the shape can't be checked
        self.fock_, self.fock = fock, fock
        self.set_eigen(eigen)
        vars(self).update(attributes)

    def _init_coupling(self):
        # The many-body matrices are made again when they are used
        self.reset()

    # region Methods of the derived classes

    def get_nmatrices(self):
        """Gives the number of the leads or baths."""
        return 0

    def get_values(self):
        """Gives the dictionary with the single-particle amplitudes."""
        return {}

    def add_terms(self, values):
        """Adds the single-particle amplitudes to the many-body matrices in Fock basis."""
        return 0

    # endregion

    def reset(self):
        """Removes the many-body matrices. They are made again when they are used."""
        self.term = OperatorTerm(self.indexing.nsingle, self.mtype)
        self.rotation = None
        self.fock_, self.fock = None, None
        self.eigen_, self.eigen = None, None
        return 0

    def prepare(self):
        """Makes the many-body matrices in Fock basis, if it is not done yet."""
        if self.fock_ is None:
            self.indexing.use_states()
            nmany = self.indexing.nmany
            self.set_fock(np.zeros((self.get_nmatrices(), nmany, nmany), dtype=complexnp))
            self.add_terms(self.get_values())
        return 0

    def prepare_eigen(self):
        """Makes the many-body matrices, which are used in calculations, if it is not done yet."""
        if self.eigen_ is None:
            self.prepare()
            self.set_eigen(np.array(self.fock_))
        return 0

    def get_matrices(self, matrices):
        """Gives the array for the user, which is real if mtype is real."""
        return matrices.real if matrices is not None and is_real_type(self.mtype) else matrices

    def set_fock(self, value):
        """Sets the many-body matrices in Fock basis."""
        if value is None:
            self.fock_, self.fock = None, None
            return
        shape = self.get_nmatrices(), self.indexing.nmany, self.indexing.nmany
        if np.shape(value) != shape:
            raise ValueError(f'The shape of the many-body matrices has to be {shape}')
        # The array of the user is used if it is possible
        self.fock_ = np.require(value, dtype=complexnp, requirements=['C', 'W'])
        self.fock = self.fock_

    def set_eigen(self, value):
        """Sets the many-body matrices, which are used in calculations."""
        # The user can give any array for the many-body states, and then the rotation needs its own array
        self.eigen_, self.eigen = value, value if is_c_array(value, complexnp, 3) else None

    def rotate_blocks(self, vecs):
        """Expresses the many-body matrices in the basis of the eigenvectors, which are given in one array."""
        n: cython.Py_ssize_t = self.get_nmatrices()
        nmany: cython.Py_ssize_t
        self.prepare()
        self.prepare_eigen()
        if self.rotation is None or self.rotation.last_matrices.shape[0] != n:
            self.rotation = BlockRotation(self.indexing, n, self.is_tunneling)
        nmany = self.indexing.states.shape[0]
        if self.fock.shape[0] != n or self.fock.shape[1] != nmany or self.fock.shape[2] != nmany:
            raise ValueError(f'The matrices {self.fock_.shape} are not for {n} leads or baths and {nmany} states')
        if self.rotation.last_matrices.shape[1] != nmany or vecs.shape[0] != self.rotation.last_vecs.shape[0]:
            raise ValueError('The eigenvectors are not for the used many-body states')
        if self.eigen is None:
            result = np.zeros((n, nmany, nmany), dtype=complexnp)
            self.rotation.rotate(self.fock, vecs, result)
            self.eigen_[:] = self.get_matrices(result)
        elif self.eigen.shape[0] != n or self.eigen.shape[1] != nmany or self.eigen.shape[2] != nmany:
            raise ValueError(f'The matrices {self.eigen_.shape} are not for {n} leads or baths and {nmany} states')
        else:
            self.rotation.rotate(self.fock, vecs, self.eigen)
        return 0

    def rotate_lists(self, vecslst, indexing, function):
        """
        Expresses the many-body matrices in the basis given by the user.

        Parameters
        ----------
        vecslst : list of ndarrays
            List of size ncharge containing arrays defining eigenvector matrices for given charge.
        indexing : None or string
            Specifies what kind of rotation procedure to use. Default is si.indexing.
        function : function
            rotate_Tba or elph_rotate_Vbbp, which are used for the other rotation procedures.
        """
        self.prepare_eigen()
        is_same: cython.bint = indexing is None or indexing == self.indexing.indexing
        if is_same and isinstance(vecslst, BlockList):
            blocks_list: BlockList = vecslst
            self.rotate_blocks(blocks_list.values)
        elif is_same:
            blocks = [np.asarray(vecs).ravel(order='F') for vecs in flatten_arrays(vecslst)]
            self.rotate_blocks(np.concatenate(blocks).astype(complexnp))
        else:
            self.prepare()
            result = function(self.fock_, vecslst, self.indexing, indexing, self.mtype)
            self.get_matrices(self.eigen_)[:] = result
