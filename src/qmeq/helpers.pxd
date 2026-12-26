cdef dict update_values(dict values, dict new_values, bint updateq)
cdef int add_values(dict values, dict new_values) except -1
cdef Py_ssize_t get_index(Py_ssize_t i, Py_ssize_t size) except -1
