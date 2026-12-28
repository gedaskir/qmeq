# cython: boundscheck=False
# cython: cdivision=True
# cython: initializedcheck=False
# cython: wraparound=False

"""
Module for constructing many-body quantum dot Hamiltonian and diagonalising it.

QuantumDot is a Cython class, and its attributes are declared in qdot.pxd.
"""

import cython
import numpy as np

from .indexing import szrange
from .indexing import ssqrange
from .indexing import sz_to_ind
from .indexing import ssq_to_ind

from .helpers import is_c_array
from .helpers import is_real_type
from .operators import add_operator
from .wrappers.mytypes import boolnp
from .wrappers.mytypes import complexnp
from .wrappers.mytypes import doublenp

from cython.cimports.libc.float import DBL_EPSILON
from cython.cimports.libc.math import fabs
from cython.cimports.libc.string import memcmp
from cython.cimports.libc.string import memcpy
from cython.cimports.scipy.linalg.cython_blas import zgemm

from cython.cimports.qmeq.helpers import add_values
from cython.cimports.qmeq.helpers import get_index
from cython.cimports.qmeq.helpers import update_values
from cython.cimports.qmeq.indexing import StateIndexing
from cython.cimports.qmeq.operators import OperatorTerm
from cython.cimports.qmeq.wrappers.c_lapack import LapackSolverEVD
from cython.cimports.qmeq.wrappers.c_mytypes import complex_t
from cython.cimports.qmeq.wrappers.c_mytypes import double_t
from cython.cimports.qmeq.wrappers.c_mytypes import long_t


def construct_ham_coulomb(qd, coulomb, statelst, ham_=None):
    """
    Constructs many-body Hamiltonian for given Coulomb matrix elements.

    Parameters
    ----------
    qd : QuantumDot
        QuantumDot object.
    coulomb : dict
        Dictionary containing coulomb matrix elements. The dictionary is of the format
        coulomb[(m, n, k, l)] = U, where m, n, k, l are the state labels
        and U is the strength of the coulomb interaction between these states.
        Note that only the matrix elements k>l, n>m have to be specified.
    statelst : list
        List of indices of states under consideration.
    ham_ : None or ndarray
        nmany by nmany numpy array containing old values of the many-body Hamiltonian.
        The values in coulomb are added to ham_coulomb.

    Returns
    -------
    ham_coulomb : ndarray
        Matrix representation of many-body Coulomb Hamiltonian in Fock basis for states statelst.
    """
    si, mtype = qd.si, qd.mtype
    herm_c, m_less_n = qd.herm_c, qd.m_less_n
    nstates = len(statelst)
    if ham_ is not None:
        ham_coulomb = ham_
    else:
        ham_coulomb = np.zeros((nstates, nstates), dtype=mtype)
    terms = []
    # Iterate over Coulomb matrix elements
    for (m, n, k, l), U in coulomb.items():
        # The suggested convention is: k>l, n>m
        terms.append(((l, k), (n, m), U))
        if herm_c and (m != l or n != k) and not (m_less_n and l > k):
            terms.append(((m, n), (k, l), U.conjugate()))
    add_operator(ham_coulomb, terms, statelst, statelst, si)
    return ham_coulomb


def construct_ham_hopping(qd, hsingle, statelst, ham_=None):
    """
    Constructs many-body Hamiltonian for given single-particle hamiltonian.

    Parameters
    ----------
    qd : QuantumDot
        QuantumDot object.
    hsingle : dict
        Dictionary corresponding to single-particle hopping (tunneling) Hamiltonian.
        The dictionary is of the format hsingle[(i, j)] = hij, where i, j are the state labels
        and hij is the matrix element of the single particle Hamiltonian.
    statelst : list
        List of indices of states under consideration.
    ham_ : None or ndarray
        nmany by nmany numpy array containing old values of the many-body Hamiltonian.
        The values in hsingle are added to ham.

    Returns
    -------
    ham_coulomb : ndarray
        Matrix representation of many-body Hamiltonian in Fock basis for states statelst.
    """
    si, mtype, herm_hs = qd.si, qd.mtype, qd.herm_hs
    nstates = len(statelst)
    if ham_ is not None:
        ham_hopping = ham_
    else:
        ham_hopping = np.zeros((nstates, nstates), dtype=mtype)
    terms = []
    # Iterate over single particle Hamiltonian
    for (j2, j3), hop in hsingle.items():
        # Remove particle from j2 single particle state, add particle in j3 single particle state
        terms.append(((j2,), (j3,), hop))
        if herm_hs and j2 != j3:
            terms.append(((j3,), (j2,), hop.conjugate()))
    add_operator(ham_hopping, terms, statelst, statelst, si)
    return ham_hopping


def construct_manybody_eigenstates(qd, hsingle, coulomb, statelst, ham_=None):
    """
    Calculates eigenstates of many-body Hamiltonian (described by hsingle and coulomb).

    Parameters
    ----------
    qd : QuantumDot
        QuantumDot object.
    hsingle : dict
        Dictionary corresponding to single-particle hopping (tunneling) Hamiltonian.
    coulomb : dict
        Dictionary containing coulomb matrix elements.
    statelst : list
        List of indices of states under consideration.
    ham_ : None or ndarray
        nmany by nmany numpy array containing old values of the many-body Hamiltonian.

    Returns
    -------
    ham_vals : ndarray
        len(statelst) by 1 array containing eigenvalues of Hamiltonian.
    ham_vecs : ndarray
        len(statelst) by len(statelst) array containing eigenvector matrix of Hamiltonian.
        Columns of ham_vecs correspond to particular eigenvectors.
    """
    if ham_ is not None:
        ham = ham_
    else:
        ham_coulomb = construct_ham_coulomb(qd, coulomb, statelst)
        ham_hopping = construct_ham_hopping(qd, hsingle, statelst)
        ham = ham_coulomb + ham_hopping
    return np.linalg.eigh(ham)


def construct_Ea_manybody(valslst, si):
    """
    Makes a single array corresponding to a given indexing and containing eigenvalues
    of Hamiltonian.

    Parameters
    ----------
    valslst : list of ndarrays
        List containing eigenvalues. List entry valslst[charge] is an array of definite charge
        eigenvalues.
    si : StateIndexing
        StateIndexing or StateIndexingDM object.

    Returns
    -------
    Ea : ndarray
        nmany by 1 array containing eigenvalues of the Hamiltonian.
    """
    Ea = np.zeros(si.nmany, dtype=float)
    if si.indexing == 'sz':
        # Iterate over charges
        for charge in range(si.ncharge):
            # Iterate over spin projection sz
            for sz in szrange(charge, si.nsingle):
                # Iterate over many-body states for given charge and sz
                szind = sz_to_ind(sz, charge, si.nsingle)
                for ind in range(len(si.szlst[charge][szind])):
                    # The mapping of many-body states is according to szlst
                    Ea[si.szlst[charge][szind][ind]] = valslst[charge][szind][ind]
    elif si.indexing == 'ssq':
        # Iterate over charges
        for charge in range(si.ncharge):
            # Iterate over spin projection sz
            for sz in szrange(charge, si.nsingle):
                szind = sz_to_ind(sz, charge, si.nsingle)
                # Iterate over total spin ssq
                for ssq in ssqrange(charge, sz, si.nsingle):
                    ssqind = ssq_to_ind(ssq, sz)
                    # Iterate over many-body states for given charge, sz, and ssq
                    for ind in range(len(si.ssqlst[charge][szind][ssqind])):
                        # The mapping of many-body states is according to ssqlst
                        Ea[si.ssqlst[charge][szind][ssqind][ind]] = valslst[charge][szind][ssqind][ind]
    else:
        # Iterate over charges
        for charge in range(si.ncharge):
            # Iterate over many-body states for given charge
            for ind in range(len(si.chargelst[charge])):
                # The mapping of many-body states is according to chargelst
                Ea[si.chargelst[charge][ind]] = valslst[charge][ind]
    return Ea


# ---------------------------------------------------------------------------------------------------
# manyhamssq.py
def operator_sm(charge, sz, si):
    """
    Construct the operator :math:`S^{-}`, which acts on the states with given :math:`S^{z}`.

    Parameters
    ----------
    charge : int
        States with given charge (number of electrons) are considered.
    sz : int
        Spin projection.
    si : StateIndexing
        StateIndexing or StateIndexingDM object.

    Returns
    -------
    sm : ndarray
        Matrix (numpy array) describing the specific :math:`S^{-}` operator.
        The operator is expressed in the Fock basis.
    """
    # The minimum possible value of sz for given number of
    # single particle states nsingle and number of particle charge
    szmin = -min(charge, si.nsingle - charge)
    # Acting with S^{-} on the states with smallest possible sz gives 0
    if sz - 2 < szmin:
        return 0
    states = si.get_lst(charge, sz)
    statesm = si.get_lst(charge, sz - 2)
    sm = np.zeros((len(statesm), len(states)), dtype=int)
    # States up to index dind have spin up
    # and the states from dind to nsingle have spin down
    dind = int(si.nsingle / 2)
    # Flip the spin in single particle state from up to down
    terms = [((j2,), (dind + j2,), 2) for j2 in range(dind)]
    add_operator(sm, terms, statesm, states, si)
    return sm


def operator_sp(charge, sz, si):
    """
    Construct the operator :math:`S^{+}`, which acts on the states with given sz.

    Parameters
    ----------
    charge : int
        States with given charge (number of electrons) are considered.
    sz : int
        Spin projection.
    si : StateIndexing
        StateIndexing or StateIndexingDM object.

    Returns
    -------
    sp : ndarray
        Matrix (numpy array) describing the specific :math:`S^{+}` operator.
        The operator is expressed in the Fock basis.
    """
    # The maximum possible value of sz for given number of
    # single particle states nsingle and number of particle charge
    szmax = min(charge, si.nsingle - charge)
    # Acting with S^{+} on the states with largest possible sz gives 0
    if sz + 2 > szmax:
        return 0
    states = si.get_lst(charge, sz)
    statesp = si.get_lst(charge, sz + 2)
    sp = np.zeros((len(statesp), len(states)), dtype=int)
    # States up to index dind have spin up
    # and the states from dind to nsingle have spin down
    dind = int(si.nsingle / 2)
    # Flip the spin in single particle state from down to up
    terms = [((dind + j2,), (j2,), 2) for j2 in range(dind)]
    add_operator(sp, terms, statesp, states, si)
    return sp


def operator_ssquare(charge, sz, si):
    """
    Construct the operator :math:`S^{2}`, which acts on the states with given sz.
    :math:`S^{2} = (S^{+}S^{-}+S^{-}S^{+})/2+S^{z}S^{z}`

    Parameters
    ----------
    charge : int
        States with given charge (number of electrons) are considered.
    sz : int
        Spin projection.
    si : StateIndexing
        StateIndexing or StateIndexingDM object.

    Returns
    -------
    ssquare : ndarray
        Matrix (numpy array) describing the specific :math:`S^{+}` operator.
        The operator is expressed in the Fock basis.
    """
    szmin = -min(charge, si.nsingle - charge)
    szmax = min(charge, si.nsingle - charge)
    sp_sm = np.dot(operator_sp(charge, sz - 2, si), operator_sm(charge, sz, si)) if sz - 2 >= szmin else 0
    sm_sp = np.dot(operator_sm(charge, sz + 2, si), operator_sp(charge, sz, si)) if sz + 2 <= szmax else 0
    sz_square = np.eye(len(si.get_lst(charge, sz)), dtype=int) * sz**2
    ssquare = (sp_sm + sm_sp) // 2 + sz_square
    return ssquare


def ssquare_eigenstates(charge, sz, si, prnt=False):
    """
    Find the eigenstates of the operator :math:`S^{2}` for given sz.

    Parameters
    ----------
    charge : int
        States with given charge (number of electrons) are considered.
    sz : int
        Value of sz.
        sz odd corresponds to fractional spin. For example, 1->1/2, 3->3/2, etc.
        sz even corresponds to integer spin. For example, 0->0, 2->1, etc.
    si : StateIndexing
        StateIndexing or StateIndexingDM object.
    prnt : bool
        If true, then print the eigenstates.

    Returns
    -------
    ssq_eigvec : list of ndarrays
        List of numpy arrays containing the eigenstates of :math:`S^{2}`.
        ssq_eigvec[ssqind] gives the eigenstate matrix for :math:`S^{2}` =ssq.
    """
    if charge % 2 != sz % 2:
        print('WARNING: charge and sz need to have the same parity. Return 0.')
        return 0
    ssq_eigvec = [0 for _ in ssqrange(charge, sz, si.nsingle)]
    ssquare = operator_ssquare(charge, sz, si)
    eigval, eigvec = np.linalg.eigh(ssquare)
    eigval = np.rint(-1 + np.sqrt(1 + eigval))
    for ssq in ssqrange(charge, sz, si.nsingle):
        ssqind = ssq_to_ind(ssq, sz)
        ssq_eigvec[ssqind] = eigvec[:, eigval == ssq]
        if prnt:
            print('-' * 30)
            print('charge =', charge, ', sz =', sz, ', ssq =', ssq)
            print(ssq_eigvec[ssqind])
    return ssq_eigvec


def ssquare_all_szlow(si, prnt=False):
    """
    Find the eigenstates of the operator :math:`S^{2}` for sz=0 or 1.

    Parameters
    ----------
    si : StateIndexing
        StateIndexing or StateIndexingDM object.
    prnt : bool
        If true, then print the eigenstates.

    Returns
    -------
    ssq_eigvec : list of ndarrays
        List of numpy arrays containing the eigenstates of :math:`S^{2}` for lowest abs(sz) value
        possible.
        ssq_eigvec[charge][ssq] gives the eigenstate matrix for given charge and :math:`S^{2}` =ssq.
    """
    ssq_eigvec_all_szlow = [[] for _ in range(si.ncharge)]
    for charge in range(si.ncharge):
        ssq_eigvec_all_szlow[charge] = ssquare_eigenstates(charge, -(charge % 2), si)
    if prnt:
        for charge in range(si.ncharge):
            for ssq in ssqrange(charge, -(charge % 2), si.nsingle):
                print('-' * 30)
                print('charge =', charge, ', sz =', -(charge % 2), ', ssq =', ssq)
                print(ssq_eigvec_all_szlow[charge][ssq // 2])
    return ssq_eigvec_all_szlow


def construct_manybody_eigenstates_ssq(qd, charge, sz, ssq, hsingle, coulomb, ham_=None):
    """
    Find the many-body eigenstates of the Hamiltonian, which are also the eigenstates of sz
    and :math:`S^{2}` for given charge, sz and :math:`S^{2}`.

    Parameters
    ----------
    qd : QuantumDot
        QuantumDot object.
    charge : int
        Charge (number of particles) of the states to consider.
    sz : int
        sz value of the states to consider.
    ssq : int
        :math:`S^{2}` value of the states to consider.
    hsingle : dict
        Dictionary corresponding to single-particle hopping (tunneling) Hamiltonian.
        The dictionary is of the format hsingle[(i, j)] = hij, where i, j are the state labels
        and hij is the matrix element of the single particle Hamiltonian.
    coulomb : dict
        Dictionary containing coulomb matrix elements. The dictionary is of the format
        coulomb[(m, n, k, l)] = U, where m, n, k, l are the state labels
        and U is the strength of the coulomb interaction between these states.
        Note that only the matrix elements k>l, n>m have to be specified.
    ham_ : None or ndarray
        nmany by nmany numpy array containing old values of the many-body Hamiltonian.
        The values in hsingle and coulomb are added to ham.

    Returns
    -------
    eigvalp : ndarray
        Eigenvalues of the Hamiltonian for given charge, sz, :math:`S^{2}`.
    eigvecssq : ndarray
        Corresponding eigenvectors of the Hamiltonian.
    """
    si = qd.si
    statelst = si.get_lst(charge=charge, sz=sz)
    if ham_ is not None:
        ham = ham_
    else:
        ham_coulomb = construct_ham_coulomb(qd, coulomb, statelst)
        ham_hopping = construct_ham_hopping(qd, hsingle, statelst)
        ham = ham_coulomb + ham_hopping
    ssq_eigvec = ssquare_eigenstates(charge, sz, si)
    ssqind = ssq_to_ind(ssq, sz)
    # Write the Hamiltonian in the S^{2} basis for given value of S^{2}=ssq
    hamp = np.dot(ssq_eigvec[ssqind].T, np.dot(ham, ssq_eigvec[ssqind]))
    eigvalp, eigvecp = np.linalg.eigh(hamp)
    eigvecssq = np.dot(ssq_eigvec[ssqind], eigvecp)
    return eigvalp, eigvecssq


def construct_manybody_eigenstates_ssq_all(qd, charge, hsingle, coulomb, ham_=None):
    """
    Find the many-body eigenstates of the Hamiltonian for given charge.
    The eigenstates are also the eigenstates of sz and :math:`S^{2}`.

    Parameters
    ----------
    qd : QuantumDot
        QuantumDot object.
    charge : int
        Charge (number of particles) of the states to consider.
    hsingle : dict
        Dictionary corresponding to single-particle hopping (tunneling) Hamiltonian.
        The dictionary is of the format hsingle[(i, j)] = hij, where i, j are the state labels
        and hij is the matrix element of the single particle Hamiltonian.
    coulomb : dict
        Dictionary containing coulomb matrix elements. The dictionary is of the format
        coulomb[(m, n, k, l)] = U, where m, n, k, l are the state labels
        and U is the strength of the coulomb interaction between these states.
        Note that only the matrix elements k>l, n>m have to be specified.
    ham_ : None or ndarray
        nmany by nmany numpy array containing old values of the many-body Hamiltonian.
        The values in hsingle and coulomb are added to ham.

    Returns
    -------
    valslst : list of ndarrays
        Eigenvalues of the Hamiltonian for given charge.
        valslst[szind][ssqind] are the eigenvalues for given sz and :math:`S^{2}`.
    vecslst : list of ndarrays
        Eigenvectors corresponding to valslst.
    """
    si = qd.si
    szlow = -(charge % 2)
    nsingle = si.nsingle
    # valslst = [[None] for k in ssqrange(charge, szlow, nsingle)]
    valslst = [[[None] for _ in ssqrange(charge, j, nsingle)] for j in szrange(charge, nsingle)]
    vecslst = [[[None] for _ in ssqrange(charge, j, nsingle)] for j in szrange(charge, nsingle)]
    #
    statelst = si.get_lst(charge=charge, sz=szlow)
    if ham_ is not None:
        ham = ham_
    else:
        ham_coulomb = construct_ham_coulomb(qd, coulomb, statelst)
        ham_hopping = construct_ham_hopping(qd, hsingle, statelst)
        ham = ham_coulomb + ham_hopping
    ssq_eigvec = ssquare_eigenstates(charge, szlow, si)
    #
    # Find eigenstates corresponding to sz=1 or 0
    szind = sz_to_ind(szlow, charge, nsingle)
    for ssq in ssqrange(charge, szlow, nsingle):
        ssqind = ssq_to_ind(ssq, szlow)
        # Write the Hamiltonian in the S^{2} basis for given value of S^{2}=ssq
        eigvalp, eigvecp = np.linalg.eigh(np.dot(ssq_eigvec[ssqind].T, np.dot(ham, ssq_eigvec[ssqind])))
        eigvecssq = np.dot(ssq_eigvec[ssqind], eigvecp)
        valslst[szind][ssqind] = eigvalp
        vecslst[szind][ssqind] = eigvecssq
    # Construct the eigenstates with larger (positive) sz by acting with S^{+}
    szmax = min(charge, si.nsingle - charge)
    for sz in range(szlow, szmax - 1, 2):
        szind = sz_to_ind(sz, charge, nsingle)
        szind2 = sz_to_ind(sz + 2, charge, nsingle)
        sp = operator_sp(charge, sz, si)
        for ssq in ssqrange(charge, sz + 2, nsingle):
            ssqind = ssq_to_ind(ssq, sz)
            ssqind2 = ssq_to_ind(ssq, sz + 2)
            fct = np.sqrt(ssq * (ssq + 2) - sz * (sz + 2))
            vecslst[szind2][ssqind2] = np.dot(sp, vecslst[szind][ssqind]) / fct
            valslst[szind2][ssqind2] = valslst[szind][ssqind]
    # Construct the eigenstates with smaller (negative) sz by acting with S^{-}
    for sz in range(szlow, -szmax + 1, -2):
        szind = sz_to_ind(sz, charge, nsingle)
        szind2 = sz_to_ind(sz - 2, charge, nsingle)
        sm = operator_sm(charge, sz, si)
        for ssq in ssqrange(charge, sz - 2, nsingle):
            ssqind = ssq_to_ind(ssq, sz)
            ssqind2 = ssq_to_ind(ssq, sz - 2)
            fct = np.sqrt(ssq * (ssq + 2) - sz * (sz - 2))
            vecslst[szind2][ssqind2] = np.dot(sm, vecslst[szind][ssqind]) / fct
            valslst[szind2][ssqind2] = valslst[szind][ssqind]
    return valslst, vecslst


# ---------------------------------------------------------------------------------------------------


def make_hsingle_mtr(hsingle, nsingle, mtype=float, herm_hs=True):
    """
    Makes single particle Hamiltonian matrix from a list or a dictionary.

    Parameters
    ----------
    hsingle : list or dictionary
        Contains single particle tunneling amplitudes
    nsingle : int
        Number of single particle states.
    mtype : type
        Defines type of hsingle_mtr matrix. For example, float, complex, etc.
    herm_hs : bool
        If True, the conjugated elements are added automatically, as in QuantumDot.

    Returns
    -------
    hsingle_mtr : ndarray
        nsingle by nsingle numpy array containing single particle Hamiltonian.
        The element [i, j] is hsingle[(i, j)].
    """
    hsingle_mtr = np.zeros((nsingle, nsingle), dtype=complexnp)
    elements: complex_t[:, ::1] = hsingle_mtr
    value: complex_t
    i: cython.Py_ssize_t
    j: cython.Py_ssize_t
    for j0 in hsingle:
        if isinstance(hsingle, list):
            j1, j2, hop = j0
        elif isinstance(hsingle, dict):
            (j1, j2), hop = j0, hsingle[j0]
        else:
            continue
        i, j, value = get_index(j1, nsingle), get_index(j2, nsingle), hop
        elements[i, j] = elements[i, j] + value
        if herm_hs and i != j:
            elements[j, i] = elements[j, i] + value.conjugate()
    if is_real_type(mtype):
        hsingle_mtr = hsingle_mtr.real
    return hsingle_mtr.astype(mtype, copy=False)


def make_hsingle_dict(qd, hsingle, add_zeros=False):
    """
    Makes single particle Hamiltonian dictionary.

    Parameters
    ----------
    hsingle : list, dict, or ndarray
        Contains single particle Hamiltonian.
    qd : QuantumDot
        QuantumDot object.
    add_zeros : bool
        Flag indicating whether to add zeros to dictionary.

    Returns
    -------
    hsingle_dict : dictionary
        Dictionary containing single particle Hamiltonian.
        hsingle[(state1, state2)] gives the matrix element.
    """
    si = qd.si
    #
    if isinstance(hsingle, dict):
        hsingle_dict = hsingle
    elif isinstance(hsingle, list):
        hsingle_dict = {}
        for j0 in hsingle:
            j1, j2, hop = j0
            hsingle_dict.update({(j1, j2): hop})
    elif isinstance(hsingle, np.ndarray):
        nsingle = hsingle.shape[0]
        hsingle_dict = {}
        herm_hs = qd.herm_hs
        for j1 in range(nsingle):
            for j2 in range(j1 if herm_hs else 0, nsingle):
                if hsingle[j1, j2] != 0 or add_zeros:
                    hsingle_dict.update({(j1, j2): hsingle[j1, j2]})
    else:
        return {}
    #
    if si.symmetry == 'spin':
        hsingle_dict_spin = dict(hsingle_dict)
        for j0 in hsingle_dict:
            j1, j2 = j0
            hop = hsingle_dict[j0]
            hsingle_dict_spin.update({(j1 + si.nsingle_sym, j2 + si.nsingle_sym): hop})
        return hsingle_dict_spin
    else:
        return hsingle_dict


def make_coulomb_dict(qd, coulomb):
    """
    Makes Coulomb matrix element dictionary.

    Parameters
    ----------
    coulomb : list, dict, or ndarray
        Contains coulomb matrix elements.
    qd : QuantumDot
        QuantumDot object.

    Returns
    -------
    coulomb_dict : dictionary
        Dictionary containing coulomb matrix element.
        coulomb[(state1, state2, state3, state4)] gives the coulomb matrix element U.
    """
    si = qd.si
    #
    if isinstance(coulomb, dict):
        coulomb_dict = coulomb
    elif isinstance(coulomb, (list, np.ndarray)):
        coulomb_dict = {}
        for j0 in coulomb:
            m, n, k, l, U = j0
            if U != 0:
                coulomb_dict.update({(m, n, k, l): U})
    else:
        return {}
    #
    if si.symmetry == 'spin':
        coulomb_dict_spin = dict(coulomb_dict)
        nss = si.nsingle_sym
        herm_c, m_less_n = qd.herm_c, qd.m_less_n
        for j0 in coulomb_dict:
            m, n, k, l = j0
            U = coulomb_dict[j0]
            # up, down, down, up
            if not herm_c or (l, k + nss, n + nss, m) not in coulomb_dict_spin:
                coulomb_dict_spin.update({(m, n + nss, k + nss, l): U})
            # down, up, up, down
            if m_less_n:
                if not herm_c or (k, l + nss, m + nss, n) not in coulomb_dict_spin:
                    coulomb_dict_spin.update({(n, m + nss, l + nss, k): U})
            else:
                coulomb_dict_spin.update({(m + nss, n, k, l + nss): U})
            # down, down, down, down
            coulomb_dict_spin.update({(m + nss, n + nss, k + nss, l + nss): U})
        return coulomb_dict_spin
    else:
        return coulomb_dict


# ---------------------------------------------------------------------------------------------------


@cython.cfunc
@cython.nogil
@cython.exceptval(check=False)
def is_shifted(
    ham: cython.pointer(complex_t),
    last: cython.pointer(complex_t),
    size: long_t,
    shift: cython.pointer(double_t),
) -> cython.bint:
    """
    Checks if ham=last+shift*np.eye(size) for any number shift, up to rounding errors of the diagonal elements.
    The number is only written to the pointer shift if the result is True.
    """
    i: long_t
    j: long_t
    difference: double_t = ham[0].real - last[0].real
    largest: double_t = 0.0
    for i in range(size):
        largest = max(largest, fabs(ham[i * size + i].real))
        for j in range(size):
            if i != j and ham[i * size + j] != last[i * size + j]:
                return False
    largest += fabs(difference)
    for i in range(size):
        # This is also False for nan
        if not fabs(ham[i * size + i].real - last[i * size + i].real - difference) <= 16 * DBL_EPSILON * largest:
            return False
    shift[0] = difference
    return True


def set_parts(parts, values):
    """Copies the values to the parts of an array, which can be in nested lists."""
    if isinstance(parts, list):
        if len(parts) != len(values):
            raise ValueError(f'{len(parts)} matrices or arrays are needed, and not {len(values)}')
        for part, value in zip(parts, values):
            set_parts(part, value)
    elif np.shape(parts) != np.shape(values):
        raise ValueError(f'The shape has to be {np.shape(parts)}, and not {np.shape(values)}')
    elif parts is not None:
        parts[...] = values


@cython.cclass
class BlockList(list):
    """
    List of the matrices or energies for each charge, sz, and ssq.

    They are parts of one array, which is used by the compiled code. So a new matrix is copied to this array.
    """

    def __setitem__(self, index, value):
        set_parts(self[index], value)

    def __reduce__(self):
        return list, (list(self),)


@cython.cclass
class QuantumDot:
    """
    Class for constructing and diagonalising many-body Hamiltonian describing
    the quantum dot.

    Attributes
    ----------
    hsingle : dict, list, or ndarray
        Dictionary, list, or array corresponding to single-particle hopping (tunneling) Hamiltonian.
        On input list or array gets converted to dictionary.
    coulomb : dict, list, or ndarray
        Dictionary, list, or array or containing coulomb matrix elements.
        For dictionary:    coulomb[(m, n, k, l)] = U, where m, n, k, l are the state labels.
        For list or array: coulomb[i] is list of the format [m, n, k, l, U].
        U is the strength of the coulomb interaction between the states (m, n, k, l).
        Note that only the matrix elements k>l, n>m have to be specified.
        On input list or array gets converted to dictionary.
    si : StateIndexing
        StateIndexing or StateIndexingDM object.
    herm_hs : bool
        When herm_hs=True the conjugated elements are added automatically to many-body Hamiltonian
        from hsingle. For example, when hsingle={(0,1): val} the element {(1,0): val.conjugate()}
        will also be added.
    herm_c : bool
        When herm_c=True the conjugated elements are added automatically to many-body Hamiltonian
        from coulomb. For example, when coulomb={(0,2,3,1): val} the element
        {(1,3,2,0): val.conjugate()} will also be added. However, we note that for m_less_n=True
        if coulomb={(0,2,1,3): val} the element (3,1,2,0) will not be included.
    m_less_n : bool
        When m_less_n=True the coulomb matrix element (m, n, k, l) has to have m<n.
    mtype : type
        Defines the type of the Hamiltonian matrices. For example, float, complex, etc.
    ham_ssq_q : bool
        If ham_ssq_q is False then for 'ssq' indexing only Hamiltonian with lowest abs(sz) value
        is stored.
    reuse_eigenvectors_after_shift : bool
        If True, the last eigenvectors are used again when all levels are shifted by the same energy,
        for example by a gate voltage. If False, the shifted Hamiltonian is diagonalised again.
        This takes longer, but the eigenvectors can get other signs, or are another choice for degenerate states.
        The currents have to stay the same, so this can show mistakes in an approach.
    valslst : list of ndarrays
        List containing ncharge entries, where valslst[charge] is an array having Hamiltonian
        eigenvalues for definite charge.
    vecslst : list of ndarrays
        List containing ncharge entries, where vecslst[charge] is an array corresponding to
        Hamiltonian eigenvectors for definite charge.
    hamlst : list of ndarrays
        List containing ncharge entries, where hamlst[charge] is an array corresponding to many-body
        Hamiltonian for definite charge.
    Ea : ndarray
        nmany by 1 array containing many-body Hamiltonian eigenvalues.
    ndiagonalised : int
        Number of the diagonalised blocks of the Hamiltonian. A block, which is not changed, is not diagonalised again.
        For reuse_eigenvectors_after_shift=True this is also the case for a shifted block.
    """

    def __init__(
        self,
        hsingle,
        coulomb,
        si,
        herm_hs=True,
        herm_c=False,
        m_less_n=True,
        mtype=float,
        ham_ssq_q=False,
        reuse_eigenvectors_after_shift=True,
    ):
        """Initialization of the QuantumDot class."""
        self.indexing = si
        self.mtype = mtype
        self.is_real = is_real_type(mtype)
        self.ham_ssq_q = ham_ssq_q
        self.reuse_eigenvectors_after_shift = reuse_eigenvectors_after_shift
        self.herm_hs = herm_hs
        self.herm_c = herm_c
        self.m_less_n = m_less_n
        self.hsingle = make_hsingle_dict(self, hsingle)
        self.coulomb = make_coulomb_dict(self, coulomb)
        self.ndiagonalised = 0
        self.basis = None
        self._init_hamiltonian()

    def _init_hamiltonian(self):
        # The many-body Hamiltonian and its energies are made again when they are used
        self.is_prepared = False
        self.energies, self.Ea_ = None, None
        self.term = OperatorTerm(self.indexing.nsingle, self.mtype)
        self.ham_list, self.vals_list, self.vecs_list = None, None, None
        self.Ea_ext = None

    # region Attributes for the user

    @property
    def si(self):
        return self.indexing

    @si.setter
    def si(self, value):
        is_same: cython.bint = value.nmany == self.indexing.nmany and value.indexing == self.indexing.indexing
        self.indexing = value
        if not is_same:
            self.basis = None
            self._init_hamiltonian()

    @property
    def Ea(self):
        if self.Ea_ is None:
            self.Ea = np.zeros(self.indexing.nmany, dtype=doublenp)
        return self.Ea_

    @Ea.setter
    def Ea(self, value):
        self.Ea_, self.energies = value, value if is_c_array(value, doublenp, 1) else None

    @property
    def hamlst(self):
        if self.ham_list is None:
            self.prepare()
            self.ham_list = self.make_list(np.asarray(self.ham), 'C')
        return self.ham_list

    @hamlst.setter
    def hamlst(self, value):
        set_parts(self.hamlst, value)

    @property
    def valslst(self):
        if self.vals_list is None:
            self.prepare()
            self.vals_list = self.make_list(np.asarray(self.vals), None)
        return self.vals_list

    @valslst.setter
    def valslst(self, value):
        set_parts(self.valslst, value)

    @property
    def vecslst(self):
        if self.vecs_list is None:
            self.prepare()
            self.vecs_list = self.make_list(np.asarray(self.vecs), 'F')
            self.vecs_list.values = self.vecs
        return self.vecs_list

    @vecslst.setter
    def vecslst(self, value):
        set_parts(self.vecslst, value)

    def make_list(self, values, order):
        """
        Divides an array into parts for each charge, sz, and ssq.

        The parts can be changed in place. A new part is copied to the array.

        Parameters
        ----------
        values : ndarray
            Energies or matrices.
        order : None or str
            None for energies, 'C' for the Hamiltonian, and 'F' for the eigenvectors.
        """
        si: StateIndexing = self.indexing
        block: long_t
        charge: long_t
        result = []
        values = values.real if self.is_real else values
        for charge in range(si.ncharge):
            parts = []
            for block in range(si.charge_blocks[charge], si.charge_blocks[charge + 1]):
                size = si.get_block_size(block)
                if order is None:
                    part = values[si.block_start[block] : si.block_start[block + 1]]
                else:
                    part = values[si.block_offset[block] : si.block_offset[block + 1]].reshape(size, size, order=order)
                if order == 'C' and not self.is_used[block]:
                    part = None
                elif order != 'C' and si.indexing == 'ssq':
                    numbers = [
                        si.get_nmultiplets(charge, ssq) for ssq in ssqrange(charge, si.block_sz[block], si.nsingle)
                    ]
                    start = [sum(numbers[:k]) for k in range(len(numbers))]
                    part = BlockList([part[..., i : i + number] for i, number in zip(start, numbers)])
                parts.append(part)
            result.append(BlockList(parts) if si.has_spin else parts[0])
        return BlockList(result)

    def __reduce__(self):
        args = (
            self.hsingle, self.coulomb, self.indexing,
            self.herm_hs, self.herm_c, self.m_less_n, self.mtype, self.ham_ssq_q,
            self.reuse_eigenvectors_after_shift,
        )  # fmt: skip
        return type(self), args, (np.array(self.ham) if self.is_prepared else None, self.Ea_, self.Ea_ext, vars(self))

    def __setstate__(self, state):
        ham, Ea, self.Ea_ext, attributes = state
        vars(self).update(attributes)
        if ham is not None:
            self.prepare()
            values: complex_t[::1] = ham
            self.ham[:] = values
        if Ea is not None:
            self.Ea = Ea

    # endregion

    # region Many-body Hamiltonian

    def prepare(self):
        """Makes the many-body Hamiltonian and all arrays, if it is not done yet."""
        block: long_t
        size: long_t
        largest: long_t = 0
        si: StateIndexing = self.indexing
        if self.is_prepared:
            if self.vals.shape[0] != si.states.shape[0]:
                raise ValueError('The many-body states are changed. Use the method remove_fock_states() of the system')
            return 0
        si.use_states()
        if si.states.shape[0] != si.nmany:
            raise IndexError('There is no Hamiltonian for the given many-body states. Use solve(qdq=False)')
        self.is_used = np.ones(si.nblocks, dtype=boolnp)
        self.is_diagonalised = np.zeros(si.nblocks, dtype=boolnp)
        for block in range(si.nblocks):
            largest = max(largest, si.get_block_size(block))
            if si.indexing == 'ssq' and not self.ham_ssq_q:
                self.is_used[block] = self.is_lowest_spin(block)
        self.vals, self.last_vals = np.zeros((2, si.nmany), dtype=doublenp)
        size = si.block_offset[si.nblocks]
        self.ham, self.last_ham, self.vecs, self.last_vecs = np.zeros((4, size), dtype=complexnp)
        self.solver = LapackSolverEVD(largest)
        self.is_ssq = si.indexing == 'ssq'
        if self.is_ssq:
            self.ssq_vecs = np.zeros(largest**2, dtype=complexnp)
            self.ssq_vals = np.zeros(largest, dtype=doublenp)
            if self.basis is None:
                self.basis = self.make_spin_basis()
        self.is_prepared = True
        self.add_terms(self.hsingle, self.coulomb)
        return 0

    def add_terms(self, hsingle, coulomb):
        """Adds the values in hsingle and coulomb to the many-body Hamiltonian."""
        term: OperatorTerm = self.term
        value: complex_t
        m: long_t
        n: long_t
        k: long_t
        l: long_t
        for (m, n, k, l), value in coulomb.items():
            # The suggested convention is: k>l, n>m
            term.start(value)
            term.annihilate(l)
            term.annihilate(k)
            term.create(n)
            term.create(m)
            term.add_to_blocks(self.ham, self.indexing.block_offset, self.is_used, self.indexing)
            if self.herm_c and (m != l or n != k) and not (self.m_less_n and l > k):
                term.start(value.conjugate())
                term.annihilate(m)
                term.annihilate(n)
                term.create(k)
                term.create(l)
                term.add_to_blocks(self.ham, self.indexing.block_offset, self.is_used, self.indexing)
        for (m, n), value in hsingle.items():
            # Remove particle from m single particle state, add particle in n single particle state
            term.start(value)
            term.annihilate(m)
            term.create(n)
            term.add_to_blocks(self.ham, self.indexing.block_offset, self.is_used, self.indexing)
            if self.herm_hs and m != n:
                term.start(value.conjugate())
                term.annihilate(n)
                term.create(m)
                term.add_to_blocks(self.ham, self.indexing.block_offset, self.is_used, self.indexing)
        return 0

    def add(self, hsingle=None, coulomb=None, updateq=True):
        """
        Adds a value to single particle Hamiltonian and Coulomb matrix elements
        and correspondingly redefines many-body Hamiltonian.

        Parameters
        ----------
        hsingle : dict
            Dictionary describing what single-particle Hamiltonian values to add.
            For example, hsingle[(state1, state2)] = value to add.
        coulomb : dict
            Dictionary describing what Coulomb matrix element values to add.
            For example, coulomb[(state1, state2, state3, state4)] = value to add.
        updateq : bool
            Specifies if the values of the single particle Hamiltonian
            and the Coulomb matrix elements will be updated.
            The many-body Hamiltonian will be updates in either case.
        """
        hsingle = {} if hsingle is None else hsingle
        coulomb = {} if coulomb is None else coulomb
        if updateq:
            hsingle, coulomb = make_hsingle_dict(self, hsingle), make_coulomb_dict(self, coulomb)
            add_values(self.hsingle, hsingle)
            add_values(self.coulomb, coulomb)
        # Without the many-body Hamiltonian the new values are included when it is made
        if self.is_prepared or not updateq:
            self.prepare()
            self.add_terms(hsingle, coulomb)

    def change(self, hsingle=None, coulomb=None, updateq=True):
        """
        Changes the values of the single particle Hamiltonian and Coulomb matrix elements
        and correspondingly redefines many-body Hamiltonian.

        Parameters
        ----------
        hsingle : dict
            Dictionary describing what single-particle Hamiltonian values to add.
            For example, hsingle[(state1, state2)] = value to add.
        coulomb : dict
            Dictionary describing what Coulomb matrix element values to add.
            For example, coulomb[(state1, state2, state3, state4)] = value to add.
        updateq : bool
            Specifies if the values of the single particle Hamiltonian
            and the Coulomb matrix elements will be updated.
            The many-body Hamiltonian will be updates in either case.
        """
        hsingle = {} if hsingle is None else make_hsingle_dict(self, hsingle, True)
        coulomb = {} if coulomb is None else make_coulomb_dict(self, coulomb)
        # Without the many-body Hamiltonian the new values are included when it is made
        if not updateq:
            self.prepare()
        # Find the differences from the previous values, and then add them
        hsingle = update_values(self.hsingle, hsingle, updateq)
        coulomb = update_values(self.coulomb, coulomb, updateq)
        if self.is_prepared:
            self.add_terms(hsingle, coulomb)

    # endregion

    # region Eigenstates

    def is_lowest_spin(self, block):
        """Checks if the states of the block have sz=0 or -1."""
        return self.indexing.block_sz[block] == -(self.indexing.block_charge[block] % 2)

    def make_spin_basis(self):
        """
        Makes the eigenstates of :math:`S^{2}` for 'ssq' indexing.

        Returns
        -------
        basis : ndarray
            For each block a matrix in Fortran order with the eigenstates as columns, which are ordered by ssq.
            The states of a multiplet are connected by :math:`S^{+}` and :math:`S^{-}`.
        """
        si: StateIndexing = self.indexing
        nsingle = si.nsingle
        basis = np.zeros(si.block_offset[si.nblocks], dtype=complexnp)
        for charge in range(si.ncharge):
            szlow, szmax = -(charge % 2), min(charge, nsingle - charge)
            vecs = {szlow: ssquare_eigenstates(charge, szlow, si)}
            for step, operator in ((+2, operator_sp), (-2, operator_sm)):
                for sz in range(szlow, step // 2 * (szmax - 1), step):
                    matrix = operator(charge, sz, si)
                    new_sz = sz + step
                    vecs[new_sz] = []
                    for ssq in ssqrange(charge, new_sz, nsingle):
                        ssqind = ssq_to_ind(ssq, sz)
                        factor = np.sqrt(ssq * (ssq + 2) - sz * new_sz)
                        new_vecs = np.dot(matrix, vecs[sz][ssqind]) / factor
                        vecs[new_sz].append(new_vecs)
            for sz, parts in vecs.items():
                block = si.charge_blocks[charge] + sz_to_ind(sz, charge, nsingle)
                start, end = si.block_offset[block], si.block_offset[block + 1]
                basis[start:end] = np.concatenate(parts, axis=1).ravel(order='F')
        return basis

    def diagonalise(self):
        """Diagonalises Hamiltonians for all charge states."""
        block: long_t
        self.prepare()
        for block in range(self.indexing.nblocks):
            if not self.is_ssq:
                self.diagonalise_block(block)
            elif self.is_lowest_spin(block):
                self.diagonalise_multiplets(block)
        self.set_Ea()

    def has_eigenstates(self, block, shift):
        """
        Checks if the last eigenstates can be used, because the block of the Hamiltonian is not changed or only shifted.

        The pointer shift gets the energy, which has to be added to the last eigenvalues.
        """
        size: long_t = self.indexing.get_block_size(block)
        offset: long_t = self.indexing.block_offset[block]
        ham: cython.pointer(complex_t) = cython.address(self.ham[offset])
        last: cython.pointer(complex_t) = cython.address(self.last_ham[offset])
        shift[0] = 0.0
        if not self.is_diagonalised[block]:
            return False
        if memcmp(ham, last, size * size * cython.sizeof(complex_t)) == 0:
            return True
        return self.reuse_eigenvectors_after_shift and is_shifted(ham, last, size, shift)

    def diagonalise_block(self, block):
        """Finds the eigenstates of one block, or uses the last ones if the block is not changed or only shifted."""
        si: StateIndexing = self.indexing
        size: long_t = si.get_block_size(block)
        offset: long_t = si.block_offset[block]
        start: long_t = si.block_start[block]
        shift: double_t = 0.0
        if size == 0:
            return 0
        ham: cython.pointer(complex_t) = cython.address(self.ham[offset])
        last: cython.pointer(complex_t) = cython.address(self.last_ham[offset])
        if not self.has_eigenstates(block, cython.address(shift)):
            memcpy(last, ham, size * size * cython.sizeof(complex_t))
            self.solver.solve(ham, size, cython.address(self.last_vals[start]), cython.address(self.last_vecs[offset]))
            self.check_solution(block)
        self.copy_eigenstates(block, shift)
        return 0

    def diagonalise_multiplets(self, block):
        """The same as diagonalise_block() for 'ssq' indexing. The block has the lowest sz, and gives the others."""
        si: StateIndexing = self.indexing
        size: cython.int = si.get_block_size(block)
        offset: long_t = si.block_offset[block]
        charge: long_t = si.block_charge[block]
        first: long_t = si.charge_blocks[charge]
        last_block: long_t = si.charge_blocks[charge + 1]
        szmax: long_t = -si.block_sz[first]
        other_block: long_t
        shift: double_t = 0.0
        column: long_t = 0
        nstates: cython.int
        ssq: long_t
        ham: cython.pointer(complex_t) = cython.address(self.ham[offset])
        last: cython.pointer(complex_t) = cython.address(self.last_ham[offset])
        if not self.has_eigenstates(block, cython.address(shift)):
            memcpy(last, ham, size * size * cython.sizeof(complex_t))
            for ssq in range(charge % 2, szmax + 1, 2):
                nstates = si.get_nmultiplets(charge, ssq)
                self.solver.solve_in_basis(
                    ham, size, cython.address(self.basis[offset + column * size]), nstates,
                    cython.address(self.ssq_vals[0]), cython.address(self.ssq_vecs[0]),
                )  # fmt: skip
                self.check_solution(block)
                self.set_multiplets(charge, ssq, nstates)
                column += nstates
        for other_block in range(first, last_block):
            self.copy_eigenstates(other_block, shift)
        return 0

    def set_multiplets(self, charge, ssq, nstates):
        """Gives the eigenstates with the same ssq to all blocks of the charge."""
        si: StateIndexing = self.indexing
        block: long_t
        smaller: long_t
        i: long_t
        column: long_t
        place: long_t
        size: cython.int
        one: complex_t = 1.0
        zero: complex_t = 0.0
        for block in range(si.charge_blocks[charge], si.charge_blocks[charge + 1]):
            sz: long_t = si.block_sz[block]
            sz = sz if sz >= 0 else -sz
            if sz > ssq:
                continue
            # The states with smaller ssq are first
            column = 0
            for smaller in range(sz, ssq, 2):
                column += si.get_nmultiplets(charge, smaller)
            size = si.get_block_size(block)
            place = si.block_offset[block] + column * size
            zgemm(
                b'N', b'N', cython.address(size), cython.address(nstates), cython.address(nstates),
                cython.address(one), cython.address(self.basis[place]), cython.address(size),
                cython.address(self.ssq_vecs[0]), cython.address(nstates),
                cython.address(zero), cython.address(self.last_vecs[place]), cython.address(size),
            )  # fmt: skip
            for i in range(nstates):
                self.last_vals[si.block_start[block] + column + i] = self.ssq_vals[i]

    def check_solution(self, block):
        """Checks the result of LAPACK."""
        self.is_diagonalised[block] = self.solver.info == 0
        self.ndiagonalised += 1
        if self.solver.info != 0:
            raise np.linalg.LinAlgError('Eigenvalues did not converge')
        return 0

    def copy_eigenstates(self, block, shift):
        """Copies the last eigenstates to the arrays, which can be changed by the user, and shifts the energies."""
        si: StateIndexing = self.indexing
        i: long_t
        for i in range(si.block_start[block], si.block_start[block + 1]):
            self.vals[i] = self.last_vals[i] + shift
        for i in range(si.block_offset[block], si.block_offset[block + 1]):
            self.vecs[i] = self.last_vecs[i]

    def set_Ea(self):
        """Sets the many-body energies, which have the order of the states."""
        i: long_t
        nmany: long_t = self.vals.shape[0]
        if self.Ea_ is None:
            self.Ea = np.zeros(nmany, dtype=doublenp)
        if self.energies is None:
            if len(self.Ea_) != nmany:
                raise ValueError(f'The array Ea is not for {nmany} many-body states')
            for i in range(nmany):
                self.Ea_[self.indexing.block_states[i]] = self.vals[i]
            return 0
        if self.energies.shape[0] != nmany:
            raise ValueError(f'The array Ea is not for {nmany} many-body states')
        for i in range(nmany):
            self.energies[self.indexing.block_states[i]] = self.vals[i]
        return 0

    def diagonalise_charge(self, charge=None, sz=None, ssq=None):
        """Diagonalises Hamiltonian for given charge.
           Additionally, spin projection 'sz' and total spin 'ssq' can be specified
           if those symmetries exist for considered model.

        Parameters
        ----------
        charge : int
            Charge under consideration.
        sz : int
            Spin projection.
        ssq : int
            Total spin.
        """
        if charge is None:
            return None
        self.prepare()
        indexing = self.indexing.indexing
        if sz is not None and indexing not in {'sz', 'ssq'} or ssq is not None and indexing != 'ssq':
            print("WARNING: No indexing by 'sz' or 'ssq'. Return None.")
            return None
        charge = get_index(charge, self.indexing.ncharge)
        block = self.indexing.charge_blocks[charge]
        nblocks = self.indexing.charge_blocks[charge + 1] - block
        if indexing == 'ssq':
            szind = sz_to_ind(-(charge % 2), charge, self.indexing.nsingle)
            self.diagonalise_multiplets(block + szind)
        elif indexing == 'sz':
            szind = sz_to_ind(sz, charge, self.indexing.nsingle)
            position = get_index(szind, nblocks)
            self.diagonalise_block(block + position)
        else:
            self.diagonalise_block(block)
        vals, vecs = self.valslst[charge], self.vecslst[charge]
        if sz is not None:
            szind = sz_to_ind(sz, charge, self.indexing.nsingle)
            vals, vecs = vals[szind], vecs[szind]
        if ssq is not None:
            ssqind = ssq_to_ind(ssq, sz)
            vals, vecs = vals[ssqind], vecs[ssqind]
        return vals, vecs

    # endregion
