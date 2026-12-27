# cython: boundscheck=False
# cython: cdivision=True
# cython: initializedcheck=False
# cython: wraparound=False

"""
Module for defining electron-phonon coupling.

PhononBaths is a Cython class, and its attributes are declared in baths.pxd.
"""

import itertools

import cython
import numpy as np

from .indexing import szrange
from .indexing import sz_to_ind
from .leadstun import construct_full_pmtr
from .leadstun import make_array
from .leadstun import make_array_dlst
from .operators import add_operator

from cython.cimports.qmeq.helpers import add_values
from cython.cimports.qmeq.helpers import get_index
from cython.cimports.qmeq.helpers import update_values
from cython.cimports.qmeq.operators import OperatorTerm
from cython.cimports.qmeq.rotation import Coupling
from cython.cimports.qmeq.wrappers.c_mytypes import complex_t


def elph_construct_Vbbp(baths, velph, Vbbp_=None):
    """
    Constructs many-body electron-phonon coupling matrix Vbbp
    from single particle electron-phonon matrix elements Vij.

    Parameters
    ----------
    baths : PhononBaths
        PhononBaths object.
    velph : dict
        Dictionary containing electron-phonon coupling written in single particle basis.
        velph[(bath, i, j)] = Vij, where i, j are the state labels.
    Vbbp_ : None or ndarray
        nbaths by nmany by nmany numpy array containing old values of Vbbp.
        The values in velph are added to Vbbp_.

    Returns
    -------
    Vbbp : ndarray
        nbaths by nmany by nmany numpy array containing many-body electron-phonon coupling matrix.
        The returned Vbbp corresponds to Fock basis.
    """
    si, mtype = baths.si, baths.mtype
    if Vbbp_ is None:
        Vbbp = np.zeros((si.nbaths, si.nmany, si.nmany), dtype=mtype)
    else:
        Vbbp = Vbbp_
    terms = {}
    # Iterate over baths and pairs of single particle states
    for (j4, j3, j2), vamp in velph.items():
        # Remove particle from j2 single particle state, add particle in j3 single particle state
        bath_terms = terms.setdefault(j4, [])
        bath_terms.append(((j2,), (j3,), vamp))
    states = range(si.nmany)
    for bath, bath_terms in terms.items():
        add_operator(Vbbp[bath], bath_terms, states, states, si)
    return Vbbp


@cython.wraparound(True)
def elph_rotate_Vbbp(Vbbp0, vecslst, si, indexing=None, mtype=complex):
    """
    Rotates electron-phonon coupling matrix Vbbp0 in Fock basis to Vbbp,
    which is in eigenstate basis of the quantum dot.

    Parameters
    ----------
    Vbbp0 : ndarray
        nbaths by nmany by nmany numpy array, giving tunneling amplitudes in Fock basis.
    vecslst : list of arrays
        List containing ncharge entries, where vecslst[charge] is an array corresponding to
        Hamiltonian eigenvectors for definite charge.
    si : StateIndexing
        StateIndexing or StateIndexingDM object.
    indexing : string
        Specifies what kind of rotation procedure to use. Default is si.indexing.
    mtype : type
        Defines type of Vbbp matrix. For example, float, complex, etc.

    Returns
    -------
    Vbbp : ndarray
        nbaths by nmany by nmany numpy array containing many-body electron-phonon coupling matrix.
        The returned Vbbp corresponds to the quantum dot eigenbasis.
    """
    if indexing is None:
        indexingp = si.indexing
    else:
        indexingp = indexing
    Vbbp = np.zeros((si.nbaths, si.nmany, si.nmany), dtype=mtype)
    if indexingp == 'Lin':
        pmtr = construct_full_pmtr(vecslst, si, mtype)
        for l in range(si.nbaths):
            # Calculate many-body tunneling matrix Vbbp=P^(-1).Vbbp0.P
            # in eigenbasis of Hamiltonian from tunneling matrix Vbbp0 in Fock basis.
            # pmtr.conj().T denotes the conjugate transpose of pmtr.
            Vbbp[l] = np.dot(pmtr.conj().T, np.dot(Vbbp0[l], pmtr))
    elif indexingp == 'sz':
        for l, charge in itertools.product(range(si.nbaths), range(si.ncharge)):
            szrng = szrange(charge, si.nsingle)
            for sz in szrng:
                szind = sz_to_ind(sz, charge, si.nsingle)
                if not si.szlst[charge][szind]:
                    continue
                i1 = si.szlst[charge][szind][0]
                i2 = si.szlst[charge][szind][-1] + 1
                vecslst1 = vecslst[charge][szind]
                Vbbp[l, i1:i2][:, i1:i2] = np.dot(vecslst1.conj().T, np.dot(Vbbp0[l, i1:i2][:, i1:i2], vecslst1))
    elif indexingp == 'ssq':
        for l, charge in itertools.product(range(si.nbaths), range(si.ncharge)):
            szrng = szrange(charge, si.nsingle)
            for sz in szrng:
                szind = sz_to_ind(sz, charge, si.nsingle)
                i1 = si.szlst[charge][szind][0]
                i2 = si.szlst[charge][szind][-1] + 1
                vecslst1 = np.concatenate(vecslst[charge][szind], axis=1)
                Vbbp[l, i1:i2][:, i1:i2] = np.dot(vecslst1.conj().T, np.dot(Vbbp0[l, i1:i2][:, i1:i2], vecslst1))
    elif indexingp == 'charge':
        for l, charge in itertools.product(range(si.nbaths), range(si.ncharge)):
            if not si.chargelst[charge]:
                continue
            i1 = si.chargelst[charge][0]
            i2 = si.chargelst[charge][-1] + 1
            vecslst1 = vecslst[charge]
            Vbbp[l, i1:i2][:, i1:i2] = np.dot(vecslst1.conj().T, np.dot(Vbbp0[l, i1:i2][:, i1:i2], vecslst1))
    return Vbbp


def make_velph_dict(velph, si, add_zeros=False):
    """
    Makes single-particle electron-phonon coupling dictionary.

    Parameters
    ----------
    velph : list, dict, or ndarray
        Contains single-particle electron-phonon couplings.
    si : StateIndexing
        StateIndexing or StateIndexingDM object.
    add_zeros : bool
        Flag indicating whether to add zeros to dictionary.

    Returns
    -------
    velph_dict : dictionary
        Dictionary containing electron-phonon couplings.
        velph[(bath, state1, state2)] gives the coupling.
    """
    if isinstance(velph, dict):
        velph_dict = velph
    elif isinstance(velph, list):
        velph_dict = {}
        for j0 in velph:
            j1, j2, j3, vamp = j0
            velph_dict.update({(j1, j2, j3): vamp})
    elif isinstance(velph, np.ndarray):
        nbaths, nsingle1, nsingle2 = velph.shape
        velph_dict = {}
        for j1, j2, j3 in itertools.product(range(nbaths), range(nsingle1), range(nsingle2)):
            if velph[j1, j2, j3] != 0 or add_zeros:
                velph_dict.update({(j1, j2, j3): velph[j1, j2, j3]})
    else:
        velph_dict = {}
    #
    if si.symmetry == 'spin':
        velph_dict_spin = dict(velph_dict)
        for j0 in velph_dict:
            j1, j2, j3 = j0
            vamp = velph_dict[j0]
            velph_dict_spin.update({(j1, j2 + si.nsingle_sym, j3 + si.nsingle_sym): vamp})
        return velph_dict_spin
    else:
        return velph_dict


@cython.cclass
class PhononBaths(Coupling):
    """
    Class for defining electron-phonon couplings from baths to the quantum dot.

    Attributes
    ----------
    nbaths : int
        Number of the phonon baths.
    velph : list, dict, or ndarray
        Dictionary, list or numpy array defining single-particle electron-phonon couplings.
        numpy array has to be nbaths by nsingle by nsingle.
    si : StateIndexing
        StateIndexing or StateIndexingDM object.
    tlst_ph : dict, list or ndarray
        Dictionary, list or numpy array containing temperatures of the phonon baths.
    dlst_ph : dict, list or ndarray
        Dictionary, list or numpy array containing bandwidths of the phonon baths.
    bath_func : list
        List of length nbaths containing density of states functions for the phonon baths.
    mtype : type
        Defines type of Vbbp0 and Vbbp matrices. For example, float, complex, etc.
    Vbbp0 : ndarray
        nmany by nmany array, which contains many-body electron-phonon coupling matrix in Fock basis.
    Vbbp : list
        nmany by nmany array, which contains many-body electron-phonon coupling matrix,
        which is used in calculations.
    nrotations : int
        Number of the calculated rotations of Vbbp0. The last Vbbp is used if Vbbp0 and the eigenvectors
        are not changed.
    """

    def __init__(self, nbaths, velph, si, tlst_ph, dlst_ph, bath_func=None, mtype=complex):
        """Initialization of the PhononBaths class."""
        si.nbaths = nbaths
        #
        Coupling.__init__(self, si, mtype, False)
        self.velph = make_velph_dict(velph, si)
        self.tlst_ph = make_array(None, tlst_ph, si, nbaths, False)
        self.dlst_ph = make_array_dlst(None, dlst_ph, si, nbaths, False)
        self.bath_func = bath_func

    def __getstate__(self):
        return self.velph, self.tlst_ph, self.dlst_ph, self.bath_func, Coupling.__getstate__(self)

    def __setstate__(self, state):
        self.velph, self.tlst_ph, self.dlst_ph, self.bath_func, coupling = state
        Coupling.__setstate__(self, coupling)

    @property
    def Vbbp0(self):
        self.prepare()
        return self.get_matrices(self.fock_)

    @Vbbp0.setter
    def Vbbp0(self, value):
        self.set_fock(value)

    @property
    def Vbbp(self):
        self.prepare_eigen()
        return self.get_matrices(self.eigen_)

    @Vbbp.setter
    def Vbbp(self, value):
        self.set_eigen(value)

    def get_nmatrices(self):
        return self.indexing.nbaths

    def get_values(self):
        return self.velph

    def add_terms(self, values):
        """Adds the single-particle couplings to the many-body matrices in Fock basis."""
        term: OperatorTerm = self.term
        bath: cython.Py_ssize_t
        i: cython.Py_ssize_t
        j: cython.Py_ssize_t
        value: complex_t
        for (bath, i, j), value in values.items():
            bath = get_index(bath, self.fock.shape[0])
            # Remove particle from j single particle state, add particle in i single particle state
            term.start(value)
            term.annihilate(j)
            term.create(i)
            term.add_to_matrix(self.fock[bath], self.indexing)
        return 0

    def add(self, velph=None, tlst_ph=None, dlst_ph=None, updateq=True, lstq=True):
        """
        Adds a value to single particle electron-phonon couplings
        and correspondingly redefines many-body matrix Vbbp.

        Parameters
        ----------
        velph : dict
            Dictionary describing what values to add.
            For example, velph[(bath, state1, state2)] = value to add.
        tlst_ph : dict, list or ndarray
            Dictionary, list or numpy array containing temperatures of the phonon baths.
        dlst_ph : dict, list or ndarray
            Dictionary, list or numpy array containing bandwidths of the phonon baths.
        updateq : bool
            Specifies if the values of the single particle couplings will be updated.
            The many-body couplings Vbbp will be updates in either case.
        lstq : bool
            Determines if the values will be added to tlst_ph, dlst_ph.
        """
        nbaths = self.indexing.nbaths
        if lstq:
            if tlst_ph is not None:
                self.tlst_ph += make_array(None, tlst_ph, self.indexing, nbaths, False)
            if dlst_ph is not None:
                self.dlst_ph += make_array_dlst(None, dlst_ph, self.indexing, nbaths, False)
        if velph is not None:
            if updateq:
                velph = make_velph_dict(velph, self.indexing)
                add_values(self.velph, velph)
            # Without the many-body matrix the new values are included when it is made
            if not updateq or self.fock_ is not None:
                self.prepare()
                self.add_terms(velph)

    def change(self, velph=None, tlst_ph=None, dlst_ph=None):
        """
        Changes the values of the single particle electron-phonon couplings
        and correspondingly redefines many-body coupling matrix Vbbp.

        Parameters
        ----------
        velph : dict
            Dictionary describing which electron-phonon couplings to change.
            For example, velph[(bath, state1, state2)] = the new value.
        tlst_ph : dict, list or ndarray
            Dictionary, list or numpy array containing temperatures of the phonon baths.
        dlst_ph : dict, list or ndarray
            Dictionary, list or numpy array containing bandwidths of the phonon baths.
        """
        nbaths = self.indexing.nbaths
        if tlst_ph is not None:
            self.tlst_ph[:] = make_array(self.tlst_ph, tlst_ph, self.indexing, nbaths, False)
        if dlst_ph is not None:
            self.dlst_ph[:] = make_array_dlst(self.dlst_ph, dlst_ph, self.indexing, nbaths, False)
        #
        if velph is not None:
            # Find the differences from the previous electron-phonon coupling, and add them
            changes = update_values(self.velph, make_velph_dict(velph, self.indexing, True), True)
            if self.fock_ is not None:
                self.add_terms(changes)

    def rotate(self, vecslst, indexing=None):
        """
        Rotates electron-phonon coupling matrix Vbbp0 in Fock basis to Vbbp,
        which is in eigenstate basis of the quantum dot.

        Parameters
        ----------
        vecslst : list of ndarrays
            List of size ncharge containing arrays defining eigenvector matrices for given charge.
        indexing : string
            Specifies what kind of rotation procedure to use. Default is si.indexing.
        """
        self.rotate_lists(vecslst, indexing, elph_rotate_Vbbp)

    def use_Vbbp0(self):
        """
        Sets the Vbbp matrix for calculation to Vbbp0 in the Fock basis.
        """
        self.Vbbp[:] = self.Vbbp0

    def update_Vbbp0(self, nbaths, velph, mtype=complex):
        """
        Updates the Vbbp0 in the Fock basis using new single-particle coupling amplitudes.

        Parameters
        ----------
        nbaths : int
            Number of the phonon baths.
        velph : dict
            The new single-particle electron-phonon couplings. See attribute velph.
        mtype : type
            Defines type of Vbbp0 and Vbbp matrices. For example, float, complex, etc.
        """
        is_same_size = nbaths == self.indexing.nbaths
        self.indexing.nbaths = nbaths
        self.velph = make_velph_dict(velph, self.indexing)
        self.mtype = mtype
        # The matrix Vbbp is used by the approaches, so it is kept if it is possible
        eigen = self.eigen_ if is_same_size else None
        self.reset()
        self.set_eigen(eigen)
