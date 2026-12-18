"""Collective same-grid modified Helmholtz single layer using MPI KiFMM."""

import ctypes as ct

import numpy as np

from .kifmm import _load_kifmm_library
from .partitioned_corrections import local_singular_matrix, near_correction


def _partition(count, size, rank):
    return slice(rank * count // size, (rank + 1) * count // size)


class DistributedSik:
    """Weak S_ik action with contiguous input coefficients and output rows.

    The mesh and sparse quadrature/source maps are replicated in this first
    implementation. The point evaluation is distributed. All ranks must
    construct, apply and close the operator collectively.
    """

    def __init__(self, comm, operator, *, local_depth=1, global_depth=2):
        from bempp_cl.api.fmm.fmm_assembler import get_space_map_to_points
        from bempp_cl.api.integration.triangle_gauss import rule

        descriptor = operator.descriptor
        if descriptor.identifier != "modified_helmholtz_single_layer_boundary":
            raise ValueError("DistributedSik requires a modified Helmholtz single-layer operator.")
        trial, test = operator.domain, operator.dual_to_range
        if trial.grid != test.grid or trial.requires_dof_transformation or test.requires_dof_transformation:
            raise ValueError("DistributedSik requires untransformed spaces on the same grid.")
        if descriptor.precision != "double":
            raise ValueError("DistributedSik requires double precision.")
        self._comm = comm
        self._global_cols = trial.global_dof_count
        self.trial_slice = _partition(self._global_cols, comm.size, comm.rank)
        self.test_slice = _partition(test.global_dof_count, comm.size, comm.rank)
        self._handle = None
        self._serial = None
        if comm.size == 1:
            self._serial = operator.weak_form()
            return

        parameters = operator.parameters
        order = max(parameters.quadrature.regular, trial.order + test.order)
        omega = descriptor.options[0]
        grid = trial.grid
        points = grid.map_to_point_cloud(order, precision="double")
        self._npoints = len(points)
        self._point_slice = _partition(self._npoints, comm.size, comm.rank)
        if self._npoints < comm.size:
            raise ValueError("Each rank must own at least one quadrature point.")
        self._source = get_space_map_to_points(trial, order)
        self._target = get_space_map_to_points(test, order, return_transpose=True)
        self._singular = local_singular_matrix(comm, operator)
        self._correction_points, self._near = near_correction(
            comm, grid, rule(order)[0], "modified_helmholtz", np.array([omega]),
        )
        lib = _load_kifmm_library()
        pointer, size = ct.c_void_p, ct.c_size_t
        try:
            create = lib.kifmm_yukawa_mpi_create
            self._apply = lib.kifmm_yukawa_mpi_apply
            self._result = lib.kifmm_yukawa_mpi_result
            self._destroy = lib.kifmm_yukawa_mpi_destroy
        except AttributeError as exc:
            raise RuntimeError("The loaded KiFMM library lacks the modified Helmholtz MPI API.") from exc
        create.argtypes = [ct.c_int, pointer, size, pointer, size, ct.c_double, size, ct.c_uint64, ct.c_uint64]
        create.restype = pointer
        self._apply.argtypes = [pointer, pointer, size]
        self._apply.restype = ct.c_int
        self._result.argtypes = [pointer, ct.POINTER(pointer), ct.POINTER(pointer)]
        self._result.restype = size
        self._destroy.argtypes = [pointer]
        self._destroy.restype = None
        local = np.ascontiguousarray(points[self._point_slice], dtype=np.float64)
        self._handle = create(
            comm.py2f(), local.ctypes.data, len(local), local.ctypes.data, len(local),
            omega, parameters.fmm.expansion_order, local_depth, global_depth,
        )
        if not self._handle:
            raise RuntimeError("Could not construct the distributed KiFMM evaluator.")

    def matvec(self, local_coefficients):
        """Collectively apply the weak form and return the locally owned rows."""
        local = np.asarray(local_coefficients, dtype=np.complex128).reshape(-1)
        expected = self.trial_slice.stop - self.trial_slice.start
        if self._comm.allreduce(int(local.size != expected)):
            raise ValueError("Coefficient block has the wrong size on at least one rank.")
        if self._serial is not None:
            return self._serial @ local
        if not self._handle:
            raise RuntimeError("DistributedSik is closed.")
        coefficients = np.concatenate(self._comm.allgather(local))
        charges = self._source @ coefficients
        local_charges = np.ascontiguousarray(charges[self._point_slice])
        status = self._apply(self._handle, local_charges.ctypes.data, len(local_charges))
        if self._comm.allreduce(status):
            raise RuntimeError("Distributed KiFMM evaluation failed.")
        ids, values = ct.c_void_p(), ct.c_void_p()
        count = self._result(self._handle, ct.byref(ids), ct.byref(values))
        partial = np.zeros(self._npoints, dtype=np.complex128)
        if count:
            indices = np.ctypeslib.as_array((ct.c_size_t * count).from_address(ids.value))
            potentials = np.ctypeslib.as_array((ct.c_double * (2 * count)).from_address(values.value))
            partial[indices] = potentials.view(np.complex128)
        partial[self._correction_points] -= self._near(charges)[:, 0]
        total = np.empty_like(partial)
        self._comm.Allreduce(partial, total)
        regular = self._target @ total
        local_singular = self._singular @ coefficients
        singular = np.empty_like(local_singular)
        self._comm.Allreduce(local_singular, singular)
        return (regular + singular)[self.test_slice]

    def close(self):
        """Release the collective evaluator before MPI finalizes."""
        if self._handle:
            self._destroy(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
