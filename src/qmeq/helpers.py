"""Module containing small functions, which are used by several other modules."""

import numpy as np


def is_real_type(mtype):
    """Checks if the matrices of the given type have no imaginary part."""
    return not np.issubdtype(mtype, np.complexfloating)
