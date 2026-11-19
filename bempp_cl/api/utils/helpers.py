"""Various helper routines."""

import numpy as _np
import collections as _collections


def create_unique_id():
    """Create a unique id."""
    from uuid import uuid4

    return str(uuid4())


def align_array(arr, dtype, order):
    """
    Make sure that an array is contiguous and aligned with the right type.

    If order='F' use Fortran order. If order='C' use
    C order.
    """
    if order == "F":
        requirements = ["A", "F", "O", "E"]
    elif order == "C":
        requirements = ["A", "C", "O", "E"]
    else:
        raise ValueError("order must be one of 'C' or 'F'.")

    return _np.require(arr, dtype, requirements=requirements)


def assign_parameters(parameters):
    """
    Assign a parameter object based on input.

    If parameters is None return the global_parameters object.
    Otherwise, return the parameters object again.

    """
    import bempp_cl.api

    if parameters is None:
        new_parameters = bempp_cl.api.GLOBAL_PARAMETERS
    else:
        new_parameters = parameters

    return new_parameters


def promote_to_double_precision(array):
    """Convert an array to real or complex double precision."""
    if array.dtype == "float32":
        return array.astype("float64", copy=False)
    if array.dtype == "complex64":
        return array.astype("complex128", copy=False)
    return array


def serialise_list_of_lists(array):
    """
    Serialise a list of lists (or other iterable).

    Returns a tuple (new_array, index_ptr), such
    that array[j] = new_array[index_ptr[j] : index_ptr[j + 1]]
    """
    new_list = []
    index_ptr = [0]

    count = 0
    for sublist in array:
        new_list.extend(sublist)
        count += len(sublist)
        index_ptr.append(count)
    return new_list, index_ptr


TypeContainer = _collections.namedtuple("TypeContainer", "real complex opencl")


def get_type(precision):
    """Return a TypeContainer depending on the given precision."""
    if precision == "single":
        return TypeContainer("float32", "complex64", "float")
    if precision == "double":
        return TypeContainer("float64", "complex128", "double")
    raise ValueError("precision must be one of 'single' or 'double'")


class MemProfiler:
    """Context manager to measure mem usage in bytes."""

    def __init__(self):
        """Construct."""
        import psutil
        import os

        self._process = psutil.Process(os.getpid())
        self.start = 0
        self.end = 0
        self.interval = 0

    def __enter__(self):
        """Enter."""
        self.start = self._process.memory_info()[0]
        return self

    def __exit__(self, *args):
        """Exit."""
        self.end = self._process.memory_info()[0]
        self.interval = self.end - self.start


def numba_decorate(fun):
    """Decorate a function for Numba."""
    import bempp_cl.api
    import numba

    if not bempp_cl.api.USE_JIT:
        return fun
    else:
        return numba.jit(
            nopython=True,
            parallel=True,
            error_model="numpy",
            fastmath=True,
            boundscheck=False,
        )(fun)


def get_mass_matrix(domain, dual_to_range, parameters=None):
    """
    Directly get a mass matrix.

    Frequently, operations need a discrete mass matrix.
    This method provides it and if possible uses the
    mass matrix attribute from the corresponding function
    space in order to allow quick caching.

    """
    from bempp_cl.api.operators.boundary.sparse import identity

    if domain == dual_to_range and parameters is None:
        return domain.mass_matrix()
    else:
        return identity(domain, domain, dual_to_range, parameters=parameters).weak_form()


def get_inverse_mass_matrix(domain, dual_to_range, parameters=None):
    """
    Quickly get an inverse mass matrix operator.

    Uses the cached version from a function space if
    possible.
    """
    from bempp_cl.api.assembly.discrete_boundary_operator import (
        InverseSparseDiscreteBoundaryOperator,
    )

    if domain == dual_to_range and parameters is None:
        return domain.inverse_mass_matrix()
    else:
        return InverseSparseDiscreteBoundaryOperator(
            get_mass_matrix(domain, dual_to_range, parameters=parameters)
        )


def get_l2_projection_operator(domain, range_):
    """
    Return the coefficient-space L2 projector from ``domain`` to ``range_``.

    This returns the discrete operator

        P = M_R^{-1} M_{R,D},

    where ``M_R`` is the mass matrix on the target space and ``M_{R,D}`` is the
    mixed mass matrix between the domain and the target test space.

    If one of the spaces lives on a barycentric refinement, then Bempp's
    compatible barycentric representation is used automatically so long as the
    resulting pair of spaces is defined on the same grid.
    """
    from bempp_cl.api.space.space import return_compatible_representation

    comp_domain, comp_range = return_compatible_representation(domain, range_)

    if comp_domain.grid != comp_range.grid:
        raise ValueError(
            "L2 projection requires the domain and target to admit a common grid representation."
        )

    return get_inverse_mass_matrix(comp_range, comp_range) * get_mass_matrix(comp_domain, comp_range)
