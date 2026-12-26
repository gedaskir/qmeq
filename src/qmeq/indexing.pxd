from .wrappers.c_mytypes cimport bool_t
from .wrappers.c_mytypes cimport long_t


cdef class StateIndexing:

    # The lists for the user are made when they are used, and stored here
    cdef dict __dict__

    cdef public object indexing
    cdef public object symmetry
    cdef public object removed_fock_states
    # The number of the states can be larger than any C integer, if they are not used
    cdef public object nmany
    cdef public object nmany_

    cdef public long_t nsingle
    cdef public long_t nsingle_sym
    cdef public long_t ncharge
    cdef public long_t nleads
    cdef public long_t nleads_sym
    cdef public long_t nbaths
    cdef public bint states_changed

    cdef public long_t npauli
    cdef public long_t npauli_
    cdef public long_t ndm0
    cdef public long_t ndm0_
    cdef public long_t ndm0r
    cdef public long_t ndm1
    cdef public long_t ndm1_

    # Fock state (Lin index) of each number, and the number of each Fock state, which is -1 for removed states
    cdef long_t [::1] states
    cdef long_t [::1] numbers

    # The Hamiltonian has a block for each charge, or for each charge and sz
    cdef bint has_spin
    cdef long_t nblocks
    cdef long_t [::1] charge_blocks
    cdef long_t [::1] block_charge
    cdef long_t [::1] block_sz
    cdef long_t [::1] block_start
    # The position of the first matrix element of each block, if the blocks are stored one after another
    cdef long_t [::1] block_offset
    cdef long_t [::1] block_states
    cdef long_t [::1] block
    cdef long_t [::1] position

    # For 'ssq' the state with the same energy and the next sz, or -1. Coherences are between states with the same label
    cdef long_t [::1] partner
    cdef long_t [::1] label
    cdef bool_t [::1] is_lowest

    # The states of each charge, which are used for the density matrix
    cdef long_t [::1] dm_start
    cdef long_t [::1] dm_states
    cdef long_t [::1] lenlst_
    cdef long_t [::1] dictdm_
    cdef long_t [::1] shiftlst0_
    cdef long_t [::1] shiftlst1_
    cdef long_t [::1] mapdm0_
    cdef bool_t [::1] booldm0_
    cdef bool_t [::1] conjdm0_
    cdef long_t [:, ::1] pairs

    cdef int make_states(self) except -1
    cdef long_t get_nblocks(self, long_t charge) noexcept nogil
    cdef long_t get_block(self, long_t state) noexcept nogil
    cdef long_t get_block_size(self, long_t block) noexcept nogil
    cdef long_t get_nmultiplets(self, long_t charge, long_t ssq) noexcept nogil
    cdef void find_partners(self) noexcept nogil

    cdef int set_all_states(self) except -1
    cdef int number_states(self) except -1
    cdef int number_elements(self, long_t size, bint coherences, bint conjugates) except -1
    cdef int set_element(self, long_t num, long_t b, long_t bp, long_t charge, long_t size, bint conjugates) except -1
    cdef long_t get_element(self, long_t b, long_t bp, long_t charge) noexcept nogil


cdef class StateIndexingPauli(StateIndexing):
    pass


cdef class StateIndexingMatrix(StateIndexing):

    cdef public object ndm0_tot
    cdef public object ndm1_tot


cdef class StateIndexingDM(StateIndexingMatrix):
    pass


cdef class StateIndexingDMc(StateIndexingMatrix):
    pass
