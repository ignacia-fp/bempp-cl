"""Target-owned correction contributions for the MPI same-grid evaluators."""

from types import SimpleNamespace

import numpy as np
from scipy.sparse.linalg import LinearOperator

from .helpers import (
    helmholtz_kernel,
    modified_helmholtz_kernel,
    numba_evaluate_local_interactions,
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
    evaluate = helmholtz_kernel if kernel == "helmholtz" else modified_helmholtz_kernel
    dtype = np.dtype("float64")
    result_type = np.dtype("complex128") if kernel == "helmholtz" else dtype

    def apply(charges):
        def local_action(values):
            return numba_evaluate_local_interactions(
                grid_data, global_points, values, evaluate, options, dtype, result_type,
                owned.start, owned.stop,
            ).reshape(-1, 4)

        if kernel == "modified_helmholtz":
            return local_action(charges.real) + 1j * local_action(charges.imag)
        return local_action(charges)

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

    correction = LinearOperator(local.shape, matvec=apply, dtype=local.dtype)
    weak = SimpleNamespace(to_sparse=lambda: correction)
    return operator.descriptor._replace(singular_part=SimpleNamespace(weak_form=lambda: weak))
