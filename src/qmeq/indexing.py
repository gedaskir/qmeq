# cython: boundscheck=False
# cython: cdivision=True
# cython: initializedcheck=False
# cython: wraparound=False

"""
Module for indexing many-body states using Lin tables.

The classes are Cython classes, and their attributes are declared in indexing.pxd.
"""

import itertools
from math import comb

import cython
import numpy as np

from .wrappers.mytypes import boolnp
from .wrappers.mytypes import longnp

from cython.cimports.qmeq.wrappers.c_mytypes import bool_t
from cython.cimports.qmeq.wrappers.c_mytypes import long_t


def binarylist_to_integer(lst):
    """
    Convert a binary number in a form of a list to an integer.

    Parameters
    ----------
    lst : list
        List containing digits of a binary number.

    Returns
    -------
    int
        A decimal integer.
    """
    return int(''.join(map(str, lst)), 2)


def integer_to_binarylist(num, binlen=0, strq=False):
    """
    Convert an integer number to a binary number in a form of a list.

    Parameters
    ----------
    num : int
        Integer number.
    binlen : int
        Length of a list containing digits of a binary number.
    strq : bool
        If true then returns a string instead of a list.

    Returns
    -------
    list
        A list containing digits of a binary number.
    """
    value = format(num, '0' + str(binlen) + 'b')
    rez = value if strq else list(map(int, str(value)))
    return rez


def construct_chargelst(nsingle):
    """
    Makes list of lists containing Lin indices of the states for given charge.

    Parameters
    ----------
    nsingle : int
        Number of single particle states.

    Returns
    -------
    chargelst : list of lists
        chargelst[charge] gives a list of state indices for given charge,
        chargelst[charge][ind] gives state index.
    """
    nmany = np.power(2, nsingle)
    chargelst = [[] for _ in range(nsingle + 1)]
    # Iterate over many-body states
    for j1 in range(nmany):
        # The charge is the number of bits equal to one
        charge = j1.bit_count()
        chargelst[charge].append(j1)
    return chargelst


def sz_to_ind(sz, charge, nsingle):
    """
    Converts :math:`S_{z}` to a list index.

    Parameters
    ----------
    sz : int
        Value :math:`S_{z}` of a spin projection in the z direction.
    charge : int
        Value of the charge.
    nsingle : int
        Number of single particle states.

    Returns
    -------
    int
        Value of the list index corresponding to sz.
    """
    szmax = min(charge, nsingle - charge)
    return int((szmax + sz) / 2)


def szrange(charge, nsingle):
    """
    Make a list giving :math:`S_{z}` values for given charge.

    Parameters
    ----------
    charge : int
        Value of the charge.
    nsingle : int
        Number of single particle states.

    Returns
    -------
    list
        List containing :math:`S_{z}` values for given charge.
    """
    szmax = min(charge, nsingle - charge)
    return list(range(-szmax, szmax + 1, +2))
    # return range(szmax, -szmax-1, -2)


def empty_szlst(nsingle, noneq=False):
    """
    Make an empty list of lists corresponding to different charges and :math:`S_{z}` values.

    Parameters
    ----------
    nsingle : int
        Number of single particle states.
    noneq : bool
        If True the list contains None objects.
        If False the list contains empty lists [].

    Returns
    -------
    list of lists
        Contains None objects or [].
    """
    ncharge = nsingle + 1
    if noneq:
        return [[None for _ in szrange(i, nsingle)] for i in range(ncharge)]
    else:
        return [[[] for _ in szrange(i, nsingle)] for i in range(ncharge)]


def construct_szlst(nsingle):
    """
    Makes list of lists of lists containing Lin indices of the states for given charge
    and spin :math:`S_{z}`.

    Parameters
    ----------
    nsingle : int
        Number of single particle states.

    Returns
    -------
    szlst : list of lists of lists
        szlst[charge] gives a list of lists of state indices for given charge,
        szlst[charge][sz] gives a list corresponding to charge and sz,
        szlst[charge][sz][ind] gives state index.
    """
    nmany = np.power(2, nsingle)
    szlst = empty_szlst(nsingle)
    # Iterate over many-body states
    for j1 in range(nmany):
        # The first half of the single-particle states has spin up. They are the higher bits
        up_bits = j1 >> (nsingle - nsingle // 2)
        up = up_bits.bit_count()
        charge = j1.bit_count()
        sz = up - (charge - up)
        szind = sz_to_ind(sz, charge, nsingle)
        szlst[charge][szind].append(j1)
    return szlst


def ssq_to_ind(ssq, sz):
    """
    Convert the value of :math:`S^{2}` for a given :math:`S_{z}` to an index.

    Parameters
    ----------
    ssq : int
        Value of :math:`S^{2}`.
    sz : int
        Value of :math:`S_{z}`.

    Returns
    -------
    int
        An index corresponding to given :math:`S^{2}` and :math:`S_{z}`.
    """
    return int((ssq - abs(sz)) / 2)


def ssqrange(charge, sz, nsingle):
    """
    Make a list giving all possible :math:`S^{2}` values for given charge and :math:`S_{z}`.

    Parameters
    ----------
    charge : int
        Value of the charge.
    sz : int
        Value of sz.
    nsingle : int
        Number of single particle states.

    Returns
    -------
    list
        List of all possible :math:`S^{2}` values for given charge and :math:`S_{z}`.
    """
    szmax = min(charge, nsingle - charge)
    return list(range(abs(sz), szmax + 1, +2))


def empty_ssqlst(nsingle, noneq=False):
    """
    Make an empty list of lists of lists corresponding to
    different charge, :math:`S_{z}`, :math:`S^{2}` values.

    Parameters
    ----------
    nsingle : int
        Number of single particle states.
    noneq : bool
        If True the list contains None objects.
        If False the list contains empty lists [].

    Returns
    -------
    list of lists of lists
        Contains None objects or [].
    """
    ncharge = nsingle + 1
    if noneq:
        return [[[None for _ in ssqrange(i, j, nsingle)] for j in szrange(i, nsingle)] for i in range(ncharge)]
    else:
        return [[[[] for _ in ssqrange(i, j, nsingle)] for j in szrange(i, nsingle)] for i in range(ncharge)]


def construct_ssqlst(szlst, nsingle):
    """
    Makes list of lists of lists of lists containing Lin indices of the states
    for given charge, spin projection :math:`S_{z}`, and :math:`S^{2}` value.

    Parameters
    ----------
    szlst : list of lists
        List containing the possible values of :math:`S_{z}` for given charge.
        szlst[charge][szind] is an integer corresponding to :math:`S_{z}`.
    nsingle : int
        Number of single particle states.

    Returns
    -------
    sqqlst : list of lists of lists of lists
        ssqlst[charge] gives a list of lists of lists of state indices for given charge,
        ssqlst[charge][sz] gives a list of lists corresponding to charge and :math:`S_{z}`,
        ssqlst[charge][sz][ssq] gives a list corresponding to charge, :math:`S_{z}`, and :math:`S^{2}`.
        ssqlst[charge][sz][ssq][ind] gives a state index.
    """
    ncharge = nsingle + 1
    ssqlst = empty_ssqlst(nsingle)
    ssqcount = [[0 for _ in ssqrange(i, i % 2, nsingle)] for i in range(ncharge)]
    # Find the number of multiplets for given charge
    for j1 in range(ncharge):
        ssqr = ssqrange(j1, j1 % 2, nsingle)
        lssqr = len(ssqr)
        for j2 in range(lssqr):
            ssqind = ssq_to_ind(ssqr[lssqr - j2 - 1], 0)
            ssqcount[j1][ssqind] = len(szlst[j1][j2]) - (len(szlst[j1][j2 - 1]) if j2 > 0 else 0)
    # For Lin index charge, sz, and ssq are assigned
    ind = 0
    for charge in range(ncharge):
        for sz in szrange(charge, nsingle):
            szind = sz_to_ind(sz, charge, nsingle)
            for ssq in ssqrange(charge, sz, nsingle):
                ssqind = ssq_to_ind(ssq, sz)
                ssqind2 = ssq_to_ind(ssq, 0)
                for j1 in range(ssqcount[charge][ssqind2]):
                    ssqlst[charge][szind][ssqind].append(ind)
                    ind += 1
    return ssqlst


def flatten(lst):
    """
    Flattens one level of a list.

    Parameters
    ----------
    lst : list

    Returns
    -------
    list
        List flattened by one level.
    """
    return list(itertools.chain.from_iterable(lst))


def enum_chargelst(chargelst_lin):
    """
    Make a list of integers from 0 to 2^nsingle having nesting of chargelst_lin.

    Parameters
    ----------
    chargelst_lin : list of lists
        Constructed by construct_chargelst(nsingle).

    Returns
    -------
    chargelst : list of lists
    """
    ncharge = len(chargelst_lin)
    chargelst = [[] for _ in range(ncharge)]
    counter1 = 0
    for j1 in range(ncharge):
        counter2 = counter1 + len(chargelst_lin[j1])
        chargelst[j1] = list(range(counter1, counter2))
        counter1 = counter2
    return chargelst


def enum_szlst(szlst_lin):
    """
    Make a list of integers from 0 to 2^nsingle having nesting of szlst_lin.

    Parameters
    ----------
    szlst_lin : list of lists of lists
        Constructed by construct_szlst(nsingle).

    Returns
    -------
    szlst : list of lists of lists
    """
    ncharge = len(szlst_lin)
    nsingle = ncharge - 1
    szlst = empty_szlst(nsingle)
    # [[[] for j in szrange(i, nsingle)] for i in range(ncharge)]
    counter1 = 0
    for j1 in range(ncharge):
        for j2 in range(len(szlst_lin[j1])):
            counter2 = counter1 + len(szlst_lin[j1][j2])
            szlst[j1][j2] = list(range(counter1, counter2))
            counter1 = counter2
    return szlst


def make_inverse_map(lst):
    """
    Make a map from Lin index to a state index.

    Parameters
    ----------
    lst : list
        List containing Lin indices.

    Returns
    -------
    rez : list
        List containing a map from Lin index to a state index.
    """
    rez = [0] * len(lst)
    for j1 in range(len(lst)):
        rez[lst[j1]] = j1
    return rez


def make_quantum_numbers(si):
    """
    Make dictionaries between the state indices and
    quantum numbers corresponding to the states.

    Parameters
    ----------
    si : StateIndexing
        StateIndexing or StateIndexingDM object.

    Returns
    -------
    qn_ind : dict
        Dictionary from quantum number to a state.
    ind_qn : dict
        Dictionary from state index to quantum numbers of the state.
    """
    ncharge = si.ncharge
    nsingle = si.nsingle
    qn_ind = {}
    ind_qn = {}
    if si.indexing == 'ssq':
        for charge in range(ncharge):
            for sz in szrange(charge, nsingle):
                szind = sz_to_ind(sz, charge, nsingle)
                for ssq in ssqrange(charge, sz, nsingle):
                    ssqind = ssq_to_ind(ssq, sz)
                    for alpha in range(len(si.ssqlst[charge][szind][ssqind])):
                        ind = si.ssqlst[charge][szind][ssqind][alpha]
                        qn_ind.update({(charge, sz, ssq, alpha): ind})
                        ind_qn.update({ind: (charge, sz, ssq, alpha)})
    elif si.indexing == 'sz':
        for charge in range(ncharge):
            for sz in szrange(charge, nsingle):
                szind = sz_to_ind(sz, charge, nsingle)
                for alpha in range(len(si.szlst[charge][szind])):
                    ind = si.szlst[charge][szind][alpha]
                    qn_ind.update({(charge, sz, alpha): ind})
                    ind_qn.update({ind: (charge, sz, alpha)})
    else:
        for charge in range(ncharge):
            for alpha in range(len(si.chargelst[charge])):
                ind = si.chargelst[charge][alpha]
                qn_ind.update({(charge, alpha): ind})
                ind_qn.update({ind: (charge, alpha)})
    return qn_ind, ind_qn


# ---------------------------------------------------------------------------------------------------
# Lists for the user, which are made from the C arrays when they are used for the first time


def make_nested_list(si, values):
    """Divides the values of the states, which are ordered by the blocks, into lists for each charge and sz."""
    start, blocks = np.asarray(si.get_block_start()).tolist(), si.get_charge_blocks()
    return [[values[start[block] : start[block + 1]] for block in blocks[charge]] for charge in range(si.ncharge)]


def make_szlst_lin(si):
    return make_nested_list(si, [si.i[ind] for ind in si.get_block_states()]) if si.is_spin_used() else None


def make_szlst(si):
    return make_nested_list(si, si.get_block_states()) if si.is_spin_used() else None


def make_chargelst_lin(si):
    if si.is_spin_used():
        return [sorted(flatten(lst)) for lst in si.szlst_lin]
    return [flatten(lst) for lst in make_nested_list(si, [si.i[ind] for ind in si.get_block_states()])]


def make_chargelst(si):
    return [flatten(lst) for lst in make_nested_list(si, si.get_block_states())]


def make_ssqlst(si):
    return construct_ssqlst(si.szlst, si.nsingle) if si.indexing == 'ssq' else None


LISTS = {
    'i': lambda si: si.get_states(),
    'j': lambda si: [ind if ind >= 0 else None for ind in si.get_numbers()],
    'chargelst_lin': make_chargelst_lin,
    'chargelst': make_chargelst,
    'szlst_lin': make_szlst_lin,
    'szlst': make_szlst,
    'ssqlst': make_ssqlst,
    'qn_ind': lambda si: make_quantum_numbers(si)[0],
    'ind_qn': lambda si: make_quantum_numbers(si)[1],
    'states_order': lambda si: list(range(si.nmany_)),
    'statesdm': lambda si: si.get_statesdm(),
    'inddm0': lambda si: si.get_inddm0(),
}

# ---------------------------------------------------------------------------------------------------


@cython.cfunc
@cython.inline
@cython.nogil
@cython.exceptval(check=False)
def count_bits(bits: long_t) -> long_t:
    """Counts the bits, which are equal to one."""
    number: long_t = 0
    while bits:
        bits &= bits - 1
        number += 1
    return number


@cython.cfunc
@cython.inline
@cython.nogil
@cython.exceptval(check=False)
def get_absolute(number: long_t) -> long_t:
    return number if number >= 0 else -number


@cython.cfunc
@cython.inline
@cython.nogil
@cython.exceptval(check=False)
def get_szmax(charge: long_t, nsingle: long_t) -> long_t:
    """Gives the largest sz for the charge."""
    return min(nsingle - charge, charge)


@cython.cclass
class StateIndexing:
    """
    Class for indexing many-body states.

    Attributes
    ----------
    i, j : list
        List of integers containing indexing.
    indexing : str
        String determining type of the indexing. Possible values are 'Lin', 'charge', 'sz', 'ssq'.
        Note that 'sz' indexing for Fock states is used for 'ssq' indexing, with
        additional specification of eigenstates in Fock basis.
    symmetry : str
            String determining if the states will be augmented by a symmetry.
            Possible value is 'spin'.
    ncharge : int
        Number of charge states.
    nmany : int
        Number of many-body states.
    nsingle : int
        Number of single-particle states.
    nleads : int
        Number of leads. Set to zero by default.
    chargelst_lin : list of lists
        chargelst_lin[charge] gives a list of state Lin indices for given charge,
        chargelst_lin[charge][ind] gives state Lin index
    szlst_lin : list of lists
        szlst_lin[charge] gives a list of lists of state indices for given charge,
        szlst_lin[charge][sz] gives a list corresponding to charge and sz,
        szlst_lin[charge][sz][ind] gives state Lin index
    chargelst : list of lists
        Indices of states for different charges for chosen indexing.
    szlst : list of lists
        Indices of states for different :math:`S_{z}` values for chosen indexing.
    ssqlst : list of lists of lists
        Indices of states for different :math:`S_{z}` and :math:`S^{2}` values.
    qn_ind : dictionary
        Maps quantum number to state index
    ind_qn : dictionary
        Maps state index to quantum numbers
    states_order : list
        Order of states used by many-body state printing functions in qmeq.various
        print_state() and print_all_states()
    """

    def __init__(self, nsingle, indexing='Lin', symmetry=None, nleads=0, nbaths=0):
        """
        Initialization of the StateIndexing class

        Parameters
        ----------
        nsingle : int
            Number of single-particle states.
        indexing : str
            String determining type of the indexing. Possible values are 'Lin', 'charge', 'sz', 'ssq'.
        symmetry : str
            String determining that the states will be augmented by the symmetry.
            Possible value is 'spin'.
        """
        #
        self.nsingle_sym = nsingle // 2 if symmetry == 'spin' else nsingle
        self.nsingle = nsingle
        self.indexing = indexing
        self.symmetry = symmetry
        self.ncharge = nsingle + 1
        self.nmany = 2**nsingle
        self.nleads = nleads
        self.nleads_sym = nleads // 2 if symmetry == 'spin' else nleads
        self.nbaths = nbaths
        #
        if indexing in {'sz', 'ssq'} and nsingle % 2 != 0:
            print("WARNING: For 'sz' or 'ssq' indexing, nsingle has to be even. Using 'Lin' indexing.")
            self.indexing = 'Lin'
        elif indexing not in {'Lin', 'charge', 'sz', 'ssq'}:
            print("WARNING: The indexing has to be 'Lin', 'charge', 'sz', or 'ssq'. Using 'Lin' indexing.")
            self.indexing = 'Lin'
        self.has_spin = self.indexing in {'sz', 'ssq'}
        self.removed_fock_states = None
        # The number of states before some of them are removed
        self.nmany_ = self.nmany

        self.states_changed = True
        # The C arrays are made when they are needed
        self.states, self.dm_start, self.dm_states, self.dictdm_ = None, None, None, None

    def __getattr__(self, name):
        """Makes the lists for the user. It is called only if there is no attribute with this name."""
        if name not in LISTS:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        value = LISTS[name](self)
        setattr(self, name, value)
        return value

    def remove_lists(self, names):
        """Removes lists for the user, so they are made again when they are used."""
        for name in names:
            if name in vars(self):
                delattr(self, name)

    def __reduce__(self):
        return type(self), (self.nsingle, self.indexing, self.symmetry, self.nleads), self.__getstate__()

    def __getstate__(self):
        names = ('nbaths', 'nmany', 'ncharge', 'nleads_sym', 'npauli', 'ndm0', 'ndm0r', 'ndm1', 'states_changed')
        statesdm = self.statesdm if self.dm_start is not None else None
        return {name: getattr(self, name) for name in names} | vars(self), self.removed_fock_states, statesdm

    def __setstate__(self, state):
        values, self.removed_fock_states, statesdm = state
        if self.removed_fock_states is None and values['nmany'] != self.nmany:
            self.set_manybody_states(values['nmany'], values['ncharge'])
        elif self.states is not None:
            self.nmany = values['nmany']
            self.make_states()
        if statesdm is not None:
            self.set_statesdm(statesdm[: len(statesdm) - 1])
        for name, value in values.items():
            setattr(self, name, value)

    # region Numbers of the states

    def make_states(self):
        """Numbers the many-body states, and divides them into the blocks of the Hamiltonian."""
        nall: long_t = self.nmany_
        nmany: long_t = self.nmany
        nblocks: long_t = 0
        charge: long_t
        i: long_t
        state: long_t
        block: long_t
        place: long_t
        ind: long_t
        removed: bool_t[::1] = self.removed_fock_states
        is_lin: cython.bint = self.indexing == 'Lin' and removed is None

        self.charge_blocks = np.zeros(self.ncharge + 1, dtype=longnp)
        for charge in range(self.ncharge):
            nblocks += self.get_nblocks(charge)
            self.charge_blocks[charge + 1] = nblocks
        self.nblocks = nblocks
        self.block_charge, self.block_sz = np.zeros((2, nblocks), dtype=longnp)
        for charge in range(self.ncharge):
            for i in range(self.get_nblocks(charge)):
                block = self.charge_blocks[charge] + i
                self.block_charge[block] = charge
                self.block_sz[block] = 2 * i - get_szmax(charge, self.nsingle)

        self.states, self.block, self.position, self.block_states = np.zeros((4, nmany), dtype=longnp)
        self.numbers = np.zeros(nall, dtype=longnp)
        self.block_start = np.zeros(nblocks + 1, dtype=longnp)
        filled: long_t[::1] = np.zeros(nblocks, dtype=longnp)
        for state in range(nall):
            if removed is None or not removed[state]:
                block = self.get_block(state)
                self.block_start[block + 1] += 1
        self.block_offset = np.zeros(nblocks + 1, dtype=longnp)
        for block in range(nblocks):
            self.block_offset[block + 1] = self.block_offset[block] + self.block_start[block + 1] ** 2
            self.block_start[block + 1] += self.block_start[block]
        for state in range(nall):
            if removed is not None and removed[state]:
                self.numbers[state] = -1
                continue
            block = self.get_block(state)
            place = self.block_start[block] + filled[block]
            ind = state if is_lin else place
            self.states[ind] = state
            self.numbers[state] = ind
            self.block[ind] = block
            self.position[ind] = filled[block]
            self.block_states[place] = ind
            filled[block] += 1

        self.partner, self.label = np.zeros((2, nmany), dtype=longnp)
        self.is_lowest = np.ones(nmany, dtype=boolnp)
        if self.indexing == 'ssq':
            self.find_partners()
        else:
            for ind in range(nmany):
                self.partner[ind] = -1
                self.label[ind] = self.block[ind]
        return 0

    def set_manybody_states(self, nmany, ncharge):
        """Uses many-body states with unknown Fock states, for BuilderManyBody."""
        self.nmany, self.ncharge = nmany, ncharge
        self.partner = np.full(nmany, -1, dtype=longnp)
        self.label = np.zeros(nmany, dtype=longnp)
        self.is_lowest = np.ones(nmany, dtype=boolnp)
        self.dictdm_ = None

    def get_nblocks(self, charge):
        """Gives the number of blocks of the Hamiltonian for the charge."""
        return get_szmax(charge, self.nsingle) + 1 if self.has_spin else 1

    def get_block(self, state):
        """Gives the block of a Fock state (Lin index)."""
        charge: long_t = count_bits(state)
        if not self.has_spin:
            return charge
        # The first half of the single-particle states has spin up. They are the higher bits
        up: long_t = count_bits(state >> (self.nsingle - self.nsingle // 2))
        sz: long_t = 2 * up - charge
        return self.charge_blocks[charge] + (get_szmax(charge, self.nsingle) + sz) // 2

    def get_block_size(self, block):
        """Gives the number of states in a block."""
        return self.block_start[block + 1] - self.block_start[block]

    def get_nmultiplets(self, charge, ssq):
        """Gives the number of multiplets with the total spin ssq, which is the same for all their sz."""
        szmax: long_t = get_szmax(charge, self.nsingle)
        block: long_t = self.charge_blocks[charge] + (szmax + ssq) // 2
        # The states with larger ssq are also in the block with sz=ssq+2
        larger: long_t = self.get_block_size(block + 1) if ssq < szmax else 0
        return self.get_block_size(block) - larger

    def find_partners(self):
        """For 'ssq' indexing finds the states, which differ only by sz."""
        block: long_t
        charge: long_t
        sz: long_t
        ssq: long_t
        smaller: long_t
        nmultiplets: long_t
        ind: long_t
        k: long_t
        next_ind: long_t
        for block in range(self.nblocks):
            charge, sz = self.block_charge[block], self.block_sz[block]
            ind = self.block_start[block]
            for ssq in range(get_absolute(sz), get_szmax(charge, self.nsingle) + 1, 2):
                nmultiplets = self.get_nmultiplets(charge, ssq)
                next_ind = -1
                if sz < ssq:
                    # In the next block the states with smaller ssq are first
                    next_ind = self.block_start[block + 1]
                    for smaller in range(get_absolute(sz + 2), ssq, 2):
                        next_ind += self.get_nmultiplets(charge, smaller)
                for k in range(nmultiplets):
                    self.partner[ind] = next_ind + k if next_ind >= 0 else -1
                    self.label[ind] = ssq
                    self.is_lowest[ind] = sz == -ssq
                    ind += 1

    # endregion

    # region Arrays for the user

    def is_spin_used(self):
        return self.has_spin

    def get_states(self):
        self.use_states()
        return np.asarray(self.states).tolist()

    def get_numbers(self):
        self.use_states()
        return np.asarray(self.numbers).tolist()

    def get_block_states(self):
        self.use_states()
        return np.asarray(self.block_states).tolist()

    def get_block_start(self):
        self.use_states()
        return np.asarray(self.block_start)

    def get_charge_blocks(self):
        self.use_states()
        return [range(self.charge_blocks[i], self.charge_blocks[i + 1]) for i in range(self.ncharge)]

    def use_states(self):
        """Numbers the states, if it is not done yet."""
        if self.states is None:
            self.make_states()

    # endregion

    def get_state(self, ind, linq=False, strq=False):
        """
        Returns a list containing digits of a binary number corresponding to a state index.

        Parameters
        ----------
        ind : int
            Index of the state.
        linq : bool
            For linq=True uses Lin indexing, for linq=False uses specified indexing.
        strq : bool
            If true then returns a string instead of a list.

        Returns
        -------
        list
            List containing digits of a binary number corresponding to a state index.
        """
        if linq:
            return integer_to_binarylist(ind, self.nsingle, strq)
        else:
            return integer_to_binarylist(self.i[ind], self.nsingle, strq)

    def get_ind(self, state, linq=False):
        """
        Returns an index for given state

        Parameters
        ----------
        state : list
           List containing digits of a binary number.
        linq : bool
            For linq=True uses Lin indexing, for linq=False uses specified indexing

        Returns
        -------
        int
            Index of the state.
        """
        if linq:
            return binarylist_to_integer(state)
        else:
            return self.j[binarylist_to_integer(state)]

    def get_lst(self, charge=None, sz=None, ssq=None):
        """
        Gives a list of state Lin indices corresponding to charge or charge and sz.

        Parameters
        ----------
        charge : int
            Value of charge
        sz : int
            Value of sz
        ssq : int
            Value of total angular momentum ssq

        Returns
        -------
        list
            List of indices corresponding to given charge, chargelst[charge],
            or given charge and sz, szlst[charge][szind],
            or given charge, sz, and, ssq, szlst[charge][szind][ssqind].
        """
        if charge is None and sz is None:
            return None
        elif sz is None:
            return self.chargelst[charge]
        elif self.szlst is not None and ssq is None:
            szind = sz_to_ind(sz, charge, self.nsingle)
            return self.szlst[charge][szind]
        elif self.szlst is not None and self.ssqlst is not None:
            szind = sz_to_ind(sz, charge, self.nsingle)
            ssqind = ssq_to_ind(ssq, sz)
            return self.ssqlst[charge][szind][ssqind]
        else:
            print("WARNING: No indexing by 'sz' or 'ssq'. Returning charge list.")
            return self.chargelst[charge]

    # region Numbers of the density matrix elements

    def get_statesdm(self):
        states, start = np.asarray(self.dm_states).tolist(), np.asarray(self.dm_start).tolist()
        return [states[start[charge] : start[charge + 1]] for charge in range(len(start) - 1)] + [[]]

    def get_inddm0(self):
        """Dictionary between index of density matrix element and pair of many-body states."""
        return {num: (b, bp) for num, (b, bp) in enumerate(np.asarray(self.pairs[: self.ndm0]).tolist())}

    def has_all_states(self):
        """
        Checks if all many-body states are considered for density matrix calculations.

        This does not make any lists of the states, so it works also for many single-particle states.
        """
        if self.removed_fock_states is not None and self.nmany != self.nmany_:
            return False
        return self.dm_states is None or self.dm_states.shape[0] == self.nmany

    def set_statesdm(self, statesdm):
        """
        Sets the considered many-body states for density matrix calculations.

        Parameters
        ----------
        statesdm: list
            List containing indices of many-body state under consideration.
        """
        self.dm_start = np.cumsum([0] + [len(states) for states in statesdm], dtype=longnp)
        self.dm_states = np.array(flatten(statesdm), dtype=longnp)
        if self.states is None and self.nmany == self.nmany_:
            self.make_states()
        self.number_states()

    def set_all_states(self):
        """Uses all many-body states for the density matrix calculations."""
        charge: long_t
        self.make_states()
        self.dm_states = self.block_states
        self.dm_start = np.zeros(self.ncharge + 1, dtype=longnp)
        for charge in range(self.ncharge):
            self.dm_start[charge + 1] = self.block_start[self.charge_blocks[charge + 1]]
        self.number_states()
        return 0

    def number_states(self):
        """
        Makes dictdm, lenlst, shiftlst0, and shiftlst1, which are needed for the numbers of the density matrix elements.
        """
        charge: long_t
        i: long_t
        b: long_t
        size: long_t
        nmany: long_t = self.nmany
        if self.dictdm_ is None or self.dictdm_.shape[0] < nmany or self.lenlst_.shape[0] != self.ncharge:
            self.dictdm = np.zeros(nmany, dtype=longnp)
            self.lenlst = np.zeros(self.ncharge, dtype=longnp)
            self.shiftlst0 = np.zeros(self.ncharge + 1, dtype=longnp)
            self.shiftlst1 = np.zeros(self.ncharge, dtype=longnp)
            self.dictdm_, self.lenlst_ = self.dictdm, self.lenlst
            self.shiftlst0_, self.shiftlst1_ = self.shiftlst0, self.shiftlst1
        if self.dm_start.shape[0] <= self.ncharge:
            raise IndexError(f'The states of {self.ncharge} charges are needed')
        self.npauli_, self.ndm0_, self.ndm1_ = 0, 0, 0
        for charge in range(self.ncharge):
            size = self.dm_start[charge + 1] - self.dm_start[charge]
            self.lenlst_[charge] = size
            for i in range(size):
                b = self.dm_states[self.dm_start[charge] + i]
                if not 0 <= b < nmany:
                    raise IndexError(f'There is no many-body state {b}')
                self.dictdm_[b] = i
            self.npauli_ += size
            self.ndm0_ += size * size
        for charge in range(self.ncharge - 1):
            self.shiftlst1_[charge + 1] = self.shiftlst1_[charge] + self.lenlst_[charge] * self.lenlst_[charge + 1]
        self.ndm1_ = self.shiftlst1_[self.ncharge - 1]
        self.set_mapdm()
        self.remove_lists(('statesdm', 'inddm0'))
        self.states_changed = True
        return 0

    def set_mapdm(self):
        """Reduces the number of the density matrix elements by using symmetries."""

    def number_elements(self, size, coherences, conjugates):
        """
        Numbers the zeroth order density matrix elements, which are different from each other.
        Makes mapdm0, booldm0, conjdm0, ndm0, and npauli.

        Parameters
        ----------
        size : int
            Number of all matrix elements.
        coherences : bool
            If the off-diagonal elements are included.
        conjugates : bool
            If the elements (b, bp) and (bp, b) have the same number.
        """
        num: long_t = 0
        charge: long_t
        i: long_t
        j: long_t
        b: long_t
        bp: long_t
        self.mapdm0 = np.full(size, -1, dtype=longnp)
        self.booldm0 = np.zeros(size, dtype=boolnp)
        self.conjdm0 = np.zeros(size, dtype=boolnp)
        self.mapdm0_, self.booldm0_, self.conjdm0_ = self.mapdm0, self.booldm0, self.conjdm0
        self.pairs = np.zeros((size, 2), dtype=longnp)
        for charge in range(self.ncharge):
            for i in range(self.dm_start[charge], self.dm_start[charge + 1]):
                b = self.dm_states[i]
                # The other states of a multiplet have the same matrix elements as the state with the smallest sz
                if self.is_lowest[b]:
                    self.set_element(num, b, b, charge, size, conjugates)
                    num += 1
        self.npauli = num
        if coherences:
            for charge in range(self.ncharge):
                for i in range(self.dm_start[charge], self.dm_start[charge + 1]):
                    b = self.dm_states[i]
                    if not self.is_lowest[b]:
                        continue
                    for j in range(i + 1 if conjugates else self.dm_start[charge], self.dm_start[charge + 1]):
                        bp = self.dm_states[j]
                        if i != j and self.is_lowest[bp] and self.label[b] == self.label[bp]:
                            self.set_element(num, b, bp, charge, size, conjugates)
                            num += 1
        self.ndm0 = num
        return 0

    def set_element(self, num, b, bp, charge, size, conjugates):
        """Gives the number to the element (b, bp), and to the same elements of the other states of the multiplets."""
        is_first: cython.bint = True
        ind: long_t
        self.pairs[num, 0], self.pairs[num, 1] = b, bp
        while b >= 0 and bp >= 0:
            if conjugates:
                ind = self.get_element(bp, b, charge)
                if not 0 <= ind < size:
                    raise IndexError('The states of a multiplet are not included')
                self.mapdm0_[ind] = num
            ind = self.get_element(b, bp, charge)
            if not 0 <= ind < size:
                raise IndexError('The states of a multiplet are not included')
            self.mapdm0_[ind], self.booldm0_[ind], self.conjdm0_[ind] = num, is_first, True
            b, bp = self.partner[b], self.partner[bp]
            is_first = False
        return 0

    def get_element(self, b, bp, charge):
        """Gives the position of the zeroth order density matrix element in mapdm0."""
        return self.lenlst_[charge] * self.dictdm_[b] + self.dictdm_[bp] + self.shiftlst0_[charge]

    # endregion

    def remove_fock_states(self, lin_state_indices):
        """
        Remove Fock states.

        lin_state_indices : list
            Lin state indices of Fock states to remove.
        """
        if self.indexing == 'ssq':
            print("WARNING: For 'ssq' indexing removal of Fock states is not supported.")
            return

        if self.removed_fock_states is None:
            self.removed_fock_states = np.zeros(self.nmany, dtype=boolnp)

        for ind in lin_state_indices:
            self.removed_fock_states[ind] = True
        self.nmany = self.nmany_ - int(np.sum(self.removed_fock_states))

        # The lists are made again when they are used
        self.remove_lists(name for name in LISTS if name != 'states_order')
        self.make_states()
        self.states_changed = True


@cython.cclass
class StateIndexingPauli(StateIndexing):
    """
    Class for indexing diagonal density matrix elements (Pauli master equation).
    Derived from StateIndexing.

    Attributes
    ----------
    statesdm : list
        List of states considered in calculations involving density matrix.
    shiftlst0 : numpy array
        Array necessary for labeling states for Pauli master equation. See method get_ind_dm0().
    dictdm : numpy array
        Array giving enumeration of considered many-body states in statesdm.
    mapdm0 : list
        List showing which states are mapped to each other due to symmetries.
        For example mapdm0[1]=1, mapdm0[2]=1, shows that 1 and 2 are equivalent.
        Also mapdm0[ind]=-1 shows that the state is excluded.
    booldm0 : list
        List giving states which will be used. Other states will be mapped to states,
        which have booldm0[ind]=True.
        From example for mapdm0 we have booldm0[1]=True, booldm0[2]=False.
    """

    def __init__(self, nsingle, indexing='Lin', symmetry=None, nleads=0):
        """
        Initialization of the StateIndexingDM class

        Parameters
        ----------
        nsingle : int
            Number of single-particle states.
        indexing : str
            String determining type of the indexing. Possible values are 'Lin', 'charge', 'sz', 'ssq'.
        symmetry : str
            String determining that the states will be augmented by the symmetry.
        """
        StateIndexing.__init__(self, nsingle, indexing, symmetry, nleads)
        self.set_all_states()

    def set_mapdm(self):
        """
        Reduce the number of diagonal matrix elements by using symmetries.
        """
        charge: long_t
        for charge in range(self.ncharge):
            self.shiftlst0_[charge + 1] = self.shiftlst0_[charge] + self.lenlst_[charge]
        self.number_elements(self.npauli_, False, False)

    def get_element(self, b, bp, charge):
        """Gives the position of the diagonal density matrix element in mapdm0."""
        return self.dictdm_[b] + self.shiftlst0_[charge]

    def get_ind_dm0(self, b, bp, charge, maptype=1):
        """
        Get the state index for Pauli master equation.

        Parameters
        ----------
        b,bp : int
            Indices of many-body states within the same charge state.
            Note that bp is just a dummy variable for Pauli master equation.
        charge : int
            Charge of b and bp.
        maptype : int
            Determines what kind of mapping to use when returning the index.

        Returns
        -------
        int
            Index of the zeroth order density matrix element.
        """
        ind = self.get_element(b, bp, charge)
        if maptype == 0:
            return ind
        elif maptype == 1:
            return self.mapdm0[ind]
        elif maptype == 2:
            return self.booldm0[ind]

    def remove_fock_states(self, lin_state_indices):
        StateIndexing.remove_fock_states(self, lin_state_indices)
        self.set_all_states()


@cython.cclass
class StateIndexingMatrix(StateIndexing):
    """
    Base class for StateIndexingDM and StateIndexingDMc.
    """

    def __init__(self, nsingle, indexing='Lin', symmetry=None, nleads=0):
        """
        Initialization of the StateIndexingDM and StateIndexingDMc classes

        Parameters
        ----------
        nsingle : int
            Number of single-particle states.
        indexing : str
            String determining type of the indexing. Possible values are 'Lin', 'charge', 'sz', 'ssq'.
        symmetry : str
            String determining that the states will be augmented by the symmetry.
        """
        StateIndexing.__init__(self, nsingle, indexing, symmetry, nleads)
        self.ndm0_tot = comb(2 * nsingle, nsingle)
        self.ndm1_tot = self.ndm0_tot * nsingle // (nsingle + 1)
        self.mapdm1 = None
        self.set_all_states()

    def set_shifts(self):
        """Makes shiftlst0, which gives the first matrix element of each charge."""
        charge: long_t
        for charge in range(self.ncharge):
            self.shiftlst0_[charge + 1] = self.shiftlst0_[charge] + self.lenlst_[charge] * self.lenlst_[charge]

    def get_ind_dm0(self, b, bp, charge, maptype=1):
        """
        Get the index of zeroth order density matrix element.

        Parameters
        ----------
        b,bp : int
            Indices of many-body states within the same charge state.
        charge : int
            Charge of b and bp.
        maptype : int
            Determines what kind of mapping to use when returning the index.

        Returns
        -------
        int
            Index of the zeroth order density matrix element.
        """
        ind = self.get_element(b, bp, charge)
        if maptype == 0:
            return ind
        elif maptype == 1:
            return self.mapdm0[ind]
        elif maptype == 2:
            return self.booldm0[ind]
        elif maptype == 3 and self.conjdm0 is not None:
            return self.conjdm0[ind]

    def get_ind_dm1(self, c, b, bcharge):
        """
        Get the index of first order density matrix element.

        Parameters
        ----------
        c,b : int
            Indices of many-body states differing by single charge, charge(c)>charge(b).
        bcharge : int
            Charge of many-body state b.

        Returns
        -------
        int
            Index of the first order density matrix element.
        """
        # l = len(self.statesdm[charge])
        # i = self.dictdm[c]
        # j = self.dictdm[b]
        # shiftas = self.shiftlst1[charge]
        # print('index is', l*i + j + shiftas)
        #       b
        #     -----
        #   c |   |
        #     -----
        return self.lenlst[bcharge] * self.dictdm[c] + self.dictdm[b] + self.shiftlst1[bcharge]

    def remove_fock_states(self, lin_state_indices):
        StateIndexing.remove_fock_states(self, lin_state_indices)
        self.set_all_states()


@cython.cclass
class StateIndexingDM(StateIndexingMatrix):
    """
    Class for indexing density matrix elements.
    Separates the off-diagonal density matrix elements into real and imaginary parts.
    Derived from StateIndexing.

    Attributes
    ----------
    ndm0 : int
        Number of density matrix elements to zeroth order corresponding to statesdm,
        when symmetries are used.
    ndm0r : int
        Number of unique density matrix elements to zeroth order corresponding to statesdm,
        when symmetries are used.
        The real and imaginary parts of the off-diagonal matrix element are considered
        as separate entities.
    ndm0_ : int
        Number of density matrix elements to zeroth order corresponding to statesdm,
        when no symmetries are used.
    ndm0_tot : int
        Total number of density matrix elements to zeroth order for given nsingle,
        when no symmetries are used.
    ndm1, ndm1_ : int, int
        Number of density matrix elements to first order corresponding to statesdm,
        when no symmetries are used.
    ndm1_tot : int
        Total number of density matrix elements to first order for given nsingle,
        when no symmetries are used.
    npauli_ : int
        Number of diagonal density matrix elements to zeroth order corresponding to statesdm,
        when no symmetries are used.
    npauli : int
        Number of diagonal density matrix elements to zeroth order corresponding to statesdm,
        when symmetries are used.
    statesdm : list
        List of states considered in calculations involving density matrix.
    shiftlst0 : numpy array
        Array necessary for labeling zeroth order density matrix elements. See method get_ind_dm0().
    shiftlst1 : numpy array
        Array necessary for labeling first order density matrix elements. See method get_ind_dm1().
    lenlst : numpy array
        Array containing number of many-body states for each charge. lenlst[charge]=number of states.
    dictdm : numpy array
        Array giving enumeration of considered many-body states in statesdm.
    inddm0 : dict
        Dictionary between index of density matrix element and pair of many-body states (a,b).
    mapdm0 : list
        List showing which density matrix elements are mapped to each other due to symmetries.
        For example mapdm0[1]=1, mapdm0[2]=1, shows that 1 and 2 are equivalent.
        Also mapdm0[ind]=-1 shows that the state is excluded.
    booldm0 : list
        List giving density matrix elements which will be used.
        Other elements will be mapped to elements, which have booldm0[ind]=True.
        From example for mapdm0 we have booldm0[1]=True, booldm0[2]=False.
    conjdm0 : list
        List showing, which density matrix elements are complex conjugate and are not unique.
    """

    def set_mapdm(self):
        """
        Reduce the number of diagonal matrix elements by using symmetries.
        """
        self.set_shifts()
        self.number_elements(self.ndm0_, True, True)
        self.ndm0r = self.npauli + 2 * (self.ndm0 - self.npauli)
        self.ndm1 = self.ndm1_


@cython.cclass
class StateIndexingDMc(StateIndexingMatrix):
    """
    Class for indexing density matrix elements.
    Does not separates the off-diagonal density matrix elements into real and imaginary parts,
    and treats Phi[0]_{b,bp} and Phi[0]_{bp,b} as separate entities.
    Derived from StateIndexing.

    Attributes
    ----------
    Same as in StateIndexingDM.
    """

    def set_mapdm(self):
        """
        Reduce the number of diagonal matrix elements by using symmetries.
        """
        self.set_shifts()
        self.number_elements(self.ndm0_, True, False)
        self.conjdm0 = None
        self.ndm0r = self.npauli + 2 * (self.ndm0 - self.npauli)
        self.ndm1 = self.ndm1_
