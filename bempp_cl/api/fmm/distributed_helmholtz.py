"""MPI Helmholtz point session for Bempp's scalar boundary evaluators."""

import ctypes as ct

import numpy as np

from .kifmm import _load_kifmm_library
from .distributed_sik import _partition
from .partitioned_corrections import near_correction


class DistributedHelmholtzSession:
    """Collective value/gradient evaluation on a replicated Bempp grid."""

    def __init__(self, comm, grid, kappa, parameters, *, local_depth=1, global_depth=2):
        from bempp_cl.api.integration.triangle_gauss import rule

        self.comm = comm
        order = parameters.quadrature.regular
        points = grid.map_to_point_cloud(order, precision="double")
        self.count = len(points)
        if self.count < comm.size:
            raise ValueError("Each rank must own at least one quadrature point.")
        self.owned = _partition(self.count, comm.size, comm.rank)
        self.correction_points, self.near = near_correction(
            comm, grid, rule(order)[0], "helmholtz", np.array([kappa, 0.0]),
        )
        lib = _load_kifmm_library()
        pointer, size = ct.c_void_p, ct.c_size_t
        create = lib.kifmm_helmholtz_mpi_create
        self._apply = lib.kifmm_helmholtz_mpi_apply
        self._result = lib.kifmm_helmholtz_mpi_result
        self._destroy = lib.kifmm_helmholtz_mpi_destroy
        create.argtypes = [ct.c_int, pointer, size, pointer, size, ct.c_double, size, ct.c_uint64, ct.c_uint64]
        create.restype = pointer
        self._apply.argtypes = [pointer, pointer, size]
        self._apply.restype = ct.c_int
        self._result.argtypes = [pointer, ct.POINTER(pointer), ct.POINTER(pointer)]
        self._result.restype = size
        self._destroy.argtypes = [pointer]
        self._destroy.restype = None
        local = np.ascontiguousarray(points[self.owned], dtype=np.float64)
        self._handle = create(
            comm.py2f(), local.ctypes.data, len(local), local.ctypes.data, len(local),
            kappa, parameters.fmm.expansion_order, local_depth, global_depth,
        )
        if not self._handle:
            raise RuntimeError("Could not construct the MPI Helmholtz evaluator.")

    def evaluate(self, charges):
        """Return corrected point potentials and gradients in global point order."""
        return self._evaluate(charges, values_only=False)

    def evaluate_values(self, charges):
        """Collect only corrected potentials for scalar density evaluations."""
        return self._evaluate(charges, values_only=True)

    def _evaluate(self, charges, values_only):
        local = np.ascontiguousarray(charges[self.owned], dtype=np.complex128)
        status = self._apply(self._handle, local.ctypes.data, len(local))
        if self.comm.allreduce(status):
            raise RuntimeError("MPI Helmholtz evaluation failed.")
        ids, values = ct.c_void_p(), ct.c_void_p()
        count = self._result(self._handle, ct.byref(ids), ct.byref(values))
        partial = np.zeros(self.count if values_only else (self.count, 4), dtype=np.complex128)
        if count:
            indices = np.ctypeslib.as_array((ct.c_size_t * count).from_address(ids.value))
            data = np.ctypeslib.as_array((ct.c_double * (8 * count)).from_address(values.value))
            values = data.view(np.complex128).reshape(-1, 4)
            partial[indices] = values[:, 0] if values_only else values
        correction = self.near.evaluate_values(charges) if values_only else self.near(charges)
        partial[self.correction_points] -= correction
        result = np.empty_like(partial)
        self.comm.Allreduce(partial, result)
        return result

    def close(self):
        """Release the collective session."""
        if self._handle:
            self._destroy(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
