"""Module containing small functions, which are used by several other modules."""

import cython
import numpy as np


def is_real_type(mtype):
    """Checks if the matrices of the given type have no imaginary part."""
    return not np.issubdtype(mtype, np.complexfloating)


def is_c_array(values, dtype, ndim):
    """Checks if the values can be changed as a C array. The user can give any array or list."""
    if not isinstance(values, np.ndarray) or values.dtype != dtype or values.ndim != ndim:
        return False
    return values.flags.c_contiguous and values.flags.writeable


def update_values(values, new_values, updateq):
    """
    Changes the values in a dictionary.

    Parameters
    ----------
    values : dict
        (Modifies) The old values.
    new_values : dict
        The new values for some of the keys.
    updateq : bool
        If it is False, only the differences are calculated.

    Returns
    -------
    changes : dict
        The differences between the new and old values, which are not zero.
    """
    changes: dict = {}
    for key, value in new_values.items():
        old = values.get(key)
        difference = value if old is None else value - old
        if difference != 0:
            changes[key] = difference
            if updateq:
                values[key] = difference if old is None else old + difference
    return changes


def add_values(values, new_values):
    """Adds the values in the dictionary new_values to the values in another dictionary."""
    for key, value in new_values.items():
        values[key] = values[key] + value if key in values else value
    return 0


def get_index(i, size):
    """Gives a number from 0 to size-1 for an index, which counts from the end if it is negative."""
    position: cython.Py_ssize_t = i if i >= 0 else i + size
    if not 0 <= position < size:
        raise IndexError(f'The index {i} is out of range for {size} values')
    return position
