"""Tetraleaf CPU point evaluator with Bempp's existing singular corrections."""

import atexit
import ctypes as ct
from ctypes.util import find_library
from functools import lru_cache
import importlib.util
import os
from threading import Lock
from weakref import WeakSet

import numpy as np

from .kifmm import KifmmInterface, _to_kifmm_coordinates

_live_sessions = WeakSet()
_cleanup_registered = False


def _close_sessions():
    for session in list(_live_sessions):
        session.close()


@lru_cache(maxsize=1)
def _load_library():
    path = os.environ.get("BEMPP_TETRALEAF_LIBRARY") or find_library("bempp_tetraleaf")
    if not path:
        raise OSError("Set BEMPP_TETRALEAF_LIBRARY to the native Tetraleaf bridge.")
    # Publish the bridge's MPI dependency before mpi4py initializes it.
    # MPI interposers on some HPC systems resolve the real MPI entry points
    # through the global dynamic linker namespace.
    lib = ct.CDLL(path, mode=ct.RTLD_GLOBAL)
    lib.bempp_tetraleaf_create.argtypes = [
        ct.c_int, ct.c_double, ct.c_double, ct.c_double, ct.c_size_t, ct.c_size_t,
        ct.c_size_t, ct.c_int, ct.c_bool, ct.c_bool, ct.c_size_t, ct.c_void_p, ct.c_size_t,
        ct.c_void_p, ct.c_size_t,
    ]
    lib.bempp_tetraleaf_create.restype = ct.c_void_p
    lib.bempp_tetraleaf_apply.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_bool, ct.c_void_p, ct.c_size_t,
    ]
    lib.bempp_tetraleaf_apply.restype = ct.c_bool
    lib.bempp_tetraleaf_dipoles.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t]
    lib.bempp_tetraleaf_dipoles.restype = ct.c_bool
    lib.bempp_tetraleaf_destroy.argtypes = [ct.c_void_p]
    lib.bempp_tetraleaf_destroy.restype = None
    return lib


def check_for_tetraleaf():
    """Check installation without initializing MPI."""
    if importlib.util.find_spec("mpi4py") is None:
        return False
    try:
        _load_library()
    except (OSError, AttributeError):
        return False
    return True


def tetraleaf_cache_key(parameters):
    """Include all Tetraleaf settings in the shared FMM cache key."""
    return tuple(TetraleafInterface._backend_options(parameters).values())


class TetraleafInterface(KifmmInterface):
    """Single-rank CPU Tetraleaf session.

    The inherited evaluation and grid assembly paths apply the same quadrature
    corrections as KiFMM. Tetraleaf's degree/tolerance and tree rules are
    independent of KiFMM's expansion order and ncrit.
    """

    @classmethod
    def _backend_options(cls, parameters):
        fmm = parameters.fmm
        return dict(
            tolerance=getattr(fmm, "tetraleaf_tolerance", None),
            laplace_degree=getattr(fmm, "tetraleaf_laplace_degree", None),
            leaf_size=getattr(fmm, "tetraleaf_leaf_size", 0),
            threads=getattr(fmm, "tetraleaf_threads", None),
            tetraleaf_precision=getattr(fmm, "tetraleaf_precision", None),
            batch_size=getattr(fmm, "tetraleaf_batch_size", None),
        )

    def __init__(self, source_points, target_points, mode, wavenumber=None,
                 depth=4, expansion_order=5, ncrit=400, precision="double",
                 singular_correction=None, prune_empty=False,
                 native_precision="double", values_only=False, *,
                 tolerance=None, laplace_degree=None, leaf_size=0,
                 threads=None, tetraleaf_precision=None, batch_size=None):
        # Load the MPI-linked bridge first so external MPI interposers can
        # resolve their underlying MPI symbols during mpi4py initialization.
        self._lib = _load_library()
        # mpi4py owns initialization and finalization. The native bridge uses
        # MPI_COMM_SELF, so standard Bempp sessions remain independent.
        from mpi4py import MPI

        if MPI.Is_finalized() or not MPI.Is_initialized():
            raise RuntimeError("Tetraleaf requires an initialized MPI runtime.")
        global _cleanup_registered
        if not _cleanup_registered:
            atexit.register(_close_sessions)
            _cleanup_registered = True
        self._mpi = MPI
        self._apply_lock = Lock()
        self._handles = {}
        self._batch_handle = None
        self._batch_width = 0
        self._dipole_handle = None
        self._fmm = None
        self._mode = mode
        self._precision = precision
        self._values_only = bool(values_only)
        self._singular_correction = singular_correction
        self._source_points = np.asarray(source_points)
        self._target_points = np.asarray(target_points)
        self._source_coordinates = _to_kifmm_coordinates(source_points)
        self._target_coordinates = (self._source_coordinates if target_points is source_points
                                    else _to_kifmm_coordinates(target_points))
        self._n_source_points = self._source_coordinates.size // 3
        self._n_target_points = self._target_coordinates.size // 3
        if not self._n_source_points or not self._n_target_points:
            raise ValueError("Tetraleaf requires nonempty point clouds.")

        self.native_precision = tetraleaf_precision or native_precision
        if self.native_precision not in ("single", "double") or precision not in ("single", "double"):
            raise ValueError("Expected single or double precision.")
        single = self.native_precision == "single"
        real_dtype = np.float32 if single else np.float64
        complex_dtype = np.complex64 if single else np.complex128
        self._charge_dtype = self._potential_dtype = real_dtype if mode == "laplace" else complex_dtype
        self._real_dtype = real_dtype
        self._native_mode = {"laplace": 0, "helmholtz": 1, "modified_helmholtz": 2}[mode]
        self._k = 0.0 if mode == "laplace" else float(np.real(wavenumber))
        self._damping = 0.0 if mode == "laplace" else float(np.imag(wavenumber))
        if not np.isfinite(self._k) or not np.isfinite(self._damping):
            raise ValueError("Tetraleaf requires a finite wavenumber.")
        if mode == "modified_helmholtz" and (self._k < 0 or self._damping != 0):
            raise ValueError("Modified Helmholtz requires a nonnegative real parameter.")
        if mode == "helmholtz" and self._damping < 0:
            raise ValueError("Tetraleaf requires a nonnegative imaginary wavenumber.")
        if mode != "laplace" and self._k == 0 and self._damping == 0:
            self._native_mode = 0
        self._kernel_parameters = np.array(
            [] if mode == "laplace" else [self._k, self._damping] if mode == "helmholtz" else [self._k],
            dtype=np.float64,
        )
        self._tolerance = float(tolerance if tolerance is not None else (1e-4 if single else 1e-7))
        self._degree = int(laplace_degree if laplace_degree is not None else (8 if single else 20))
        self._leaf = int(leaf_size)
        self._threads = int(threads if threads is not None else os.environ.get("RAYON_NUM_THREADS", os.cpu_count() or 1))
        default_batch = 6 if max(self._n_source_points, self._n_target_points) <= 50000 else 1
        self.batch_size = int(batch_size if batch_size is not None else os.environ.get("BEMPP_TETRALEAF_BATCH", default_batch))
        if not 0 < self._tolerance < 1 or self._degree < 1 or self._leaf < 0 or self._threads < 1 or not 1 <= self.batch_size <= 6:
            raise ValueError("Invalid Tetraleaf tolerance, degree, tree or thread settings.")

        # Existing KiFMM evaluation machinery calls the same buffer interface.
        self._apply_into = self._apply_scalar
        self._batch_into = self._apply_batch
        # Build a scalar potential plan at construction. Gradient, dipole and
        # batch plans are created only if the assembled operators need them.
        self._fmm = self._scalar_handle(False)
        _live_sessions.add(self)

    def _create(self, gradients, width, dipoles=False):
        handle = self._lib.bempp_tetraleaf_create(
            self._native_mode, self._k, self._damping, self._tolerance, self._degree,
            self._leaf, self._threads, 32 if self.native_precision == "single" else 64,
            gradients, dipoles, width, self._source_coordinates.ctypes.data,
            self._n_source_points, self._target_coordinates.ctypes.data,
            self._n_target_points,
        )
        if not handle:
            raise RuntimeError("Tetraleaf could not construct the FMM session.")
        return handle

    def _scalar_handle(self, gradients):
        if gradients not in self._handles:
            self._handles[gradients] = self._create(gradients, 1)
        return self._handles[gradients]

    def _run(self, handle, charges, result, values_only):
        if self._native_mode == 0 and self._mode != "laplace":
            # The zero-frequency limit is Laplace acting on two real planes.
            for part in ("real", "imag"):
                q = np.ascontiguousarray(getattr(charges, part), dtype=self._real_dtype)
                y = np.empty(result.shape, dtype=self._real_dtype)
                if not self._lib.bempp_tetraleaf_apply(handle, q.ctypes.data, q.size,
                                                       values_only, y.ctypes.data, y.size):
                    return False
                getattr(result, part)[...] = y
            return True
        return self._lib.bempp_tetraleaf_apply(handle, charges.ctypes.data, charges.size,
                                                values_only, result.ctypes.data, result.size)

    def _array_at(self, address, size, dtype):
        """View the caller-owned contiguous buffer for the duration of a call."""
        real = np.dtype(self._real_dtype)
        dtype = np.dtype(dtype)
        scalar = ct.c_float if real == np.dtype("float32") else ct.c_double
        return np.ctypeslib.as_array((scalar * (size * dtype.itemsize // real.itemsize)).from_address(address)).view(dtype)

    def _apply_scalar(self, _handle, input_address, ninput, values_only, output_address, noutput):
        if self._fmm is None:
            raise RuntimeError("Tetraleaf session is closed.")
        charges = self._array_at(input_address, ninput, self._charge_dtype)
        output = self._array_at(output_address, noutput, self._potential_dtype)
        return self._run(self._scalar_handle(not values_only), charges, output, values_only)

    def _apply_batch(self, _handle, input_address, ninput, width, output_address, noutput):
        if self._fmm is None:
            raise RuntimeError("Tetraleaf session is closed.")
        charges = self._array_at(input_address, ninput, self._charge_dtype).reshape(width, -1)
        output = self._array_at(output_address, noutput, self._potential_dtype).reshape(width, -1)
        if self._batch_width < width:
            if self._batch_handle:
                self._lib.bempp_tetraleaf_destroy(self._batch_handle)
                self._batch_handle = None
                self._batch_width = 0
            self._batch_handle = self._create(False, width)
            self._batch_width = width
        if width == self._batch_width:
            return self._run(self._batch_handle, charges, output, True)
        # Reuse the wide plan for a shorter final panel without rebuilding it.
        padded = np.zeros((self._batch_width, self._n_source_points), dtype=self._charge_dtype)
        padded[:width] = charges
        result = np.empty((self._batch_width, self._n_target_points), dtype=self._potential_dtype)
        if not self._run(self._batch_handle, padded, result, True):
            return False
        output[:] = result[:width]
        return True

    def evaluate_dipoles(self, vec, normals, apply_singular_correction=True):
        """Apply the source-normal derivative in one native FMM."""
        import bempp_cl.api
        vec = np.asarray(vec)
        normals = np.asarray(normals)
        if vec.shape != (self._n_source_points,) or normals.shape != (self._n_source_points, 3):
            raise ValueError("Invalid Tetraleaf dipole dimensions.")
        if self._mode == "laplace" and np.iscomplexobj(vec):
            return (self.evaluate_dipoles(vec.real, normals, apply_singular_correction)
                    + 1j * self.evaluate_dipoles(vec.imag, normals, apply_singular_correction))
        if bempp_cl.api.GLOBAL_PARAMETERS.fmm.dense_evaluation or bempp_cl.api.GLOBAL_PARAMETERS.fmm.debug:
            return -sum(self.evaluate(vec*normals[:, d], apply_singular_correction)[:, d+1]
                        for d in range(3))
        moments = np.ascontiguousarray(vec[:, None]*normals, dtype=self._charge_dtype)
        result = np.empty(self._n_target_points, dtype=self._potential_dtype)
        with self._apply_lock:
            if self._fmm is None:
                raise RuntimeError("Tetraleaf session is closed.")
            if self._dipole_handle is None:
                self._dipole_handle = self._create(False, 1, dipoles=True)
            if self._native_mode == 0 and self._mode != "laplace":
                for part in ("real", "imag"):
                    q = np.ascontiguousarray(getattr(moments, part), dtype=self._real_dtype)
                    y = np.empty(result.shape, dtype=self._real_dtype)
                    if not self._lib.bempp_tetraleaf_dipoles(self._dipole_handle, q.ctypes.data, q.size,
                                                            y.ctypes.data, y.size):
                        raise RuntimeError("Tetraleaf rejected dipoles.")
                    getattr(result, part)[:] = y
            elif not self._lib.bempp_tetraleaf_dipoles(self._dipole_handle, moments.ctypes.data,
                                                       moments.size, result.ctypes.data, result.size):
                raise RuntimeError("Tetraleaf rejected dipoles.")
            if apply_singular_correction and self._singular_correction is not None:
                correction = getattr(self._singular_correction, "evaluate_dipoles", None)
                if correction is not None:
                    result -= correction(moments)
                else:
                    # The four-column correction differentiates at the target.
                    for d in range(3):
                        q = moments[:, d].copy()
                        result += self._correct_all(vec, q)[:, d+1]
        return result.real if self._mode == "modified_helmholtz" and not np.iscomplexobj(vec) else result

    def close(self):
        """Release native plans before finalizing MPI."""
        if self._mpi.Is_finalized():
            return
        with self._apply_lock:
            for handle in self._handles.values():
                self._lib.bempp_tetraleaf_destroy(handle)
            if self._batch_handle:
                self._lib.bempp_tetraleaf_destroy(self._batch_handle)
            if self._dipole_handle:
                self._lib.bempp_tetraleaf_destroy(self._dipole_handle)
            self._dipole_handle = None
            self._handles.clear()
            self._batch_handle = None
            self._batch_width = 0
            self._fmm = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
