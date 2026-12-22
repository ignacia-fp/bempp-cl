"""Target-owned correction contributions for the MPI same-grid evaluators."""

from types import SimpleNamespace

import numpy as np
from scipy.sparse.linalg import LinearOperator

from .helpers import (
    _apply_near_field,
    _apply_near_values,
    _helmholtz_radial,
    _modified_helmholtz_radial,
    precompute_local_interaction_global_points,
)


def partition(count, size, rank):
    return slice(rank * count // size, (rank + 1) * count // size)


def near_correction(comm, grid, local_points, kernel, options):
    owned = partition(grid.number_of_elements, comm.size, comm.rank)
    nquad = local_points.shape[1]
    points = slice(owned.start * nquad, owned.stop * nquad)
    grid_data = grid.data("double")
    global_points = precompute_local_interaction_global_points(grid_data, local_points)
    radial = _helmholtz_radial if kernel == "helmholtz" else _modified_helmholtz_radial
    kernel_dtype = np.dtype("complex128" if kernel == "helmholtz" else "float64")
    neighbours = grid_data.element_neighbor_indices.copy()
    indptr = grid_data.element_neighbor_indexptr
    for i in range(len(indptr) - 1):
        neighbours[indptr[i]:indptr[i+1]].sort()

    def apply(charges):
        dtype = np.result_type(kernel_dtype, charges.dtype)
        return _apply_near_field(global_points, neighbours, indptr, charges, radial,
                                 options, dtype, owned.start, owned.stop).reshape(-1, 4)

    def evaluate_values(charges):
        dtype = np.result_type(kernel_dtype, charges.dtype)
        return _apply_near_values(global_points, neighbours, indptr, charges, radial,
                                  options, dtype, owned.start, owned.stop)

    apply.evaluate_values = evaluate_values
    return points, apply


def local_singular_matrix(comm, operator):
    from bempp_cl.core.singular_assembler import SingularAssembler

    trial, test = operator.domain, operator.dual_to_range
    owned = partition(test.grid.number_of_elements, comm.size, comm.rank)
    assembler = SingularAssembler(trial, test, operator.parameters)
    return assembler.assemble(
        operator.descriptor, "numba", operator.descriptor.precision, target_slice=owned,
    ).to_sparse()


def partitioned_singular_descriptor(comm, operator):
    """Keep Bempp's evaluator interface while summing shared test contributions."""
    local = local_singular_matrix(comm, operator)

    def apply(values):
        partial = local @ values
        total = np.empty_like(partial)
        comm.Allreduce(partial, total)
        return total

    def adjoint(values):
        partial = local.conjugate().T @ values
        total = np.empty_like(partial)
        comm.Allreduce(partial, total)
        return total

    correction = LinearOperator(local.shape, matvec=apply, rmatvec=adjoint, dtype=local.dtype)
    weak = SimpleNamespace(to_sparse=lambda: correction)
    return operator.descriptor._replace(singular_part=SimpleNamespace(weak_form=lambda: weak))
