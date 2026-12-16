"""Main interface class to KiFMM via its C API."""

import ctypes as _ct
from ctypes.util import find_library as _find_library
import os as _os
from pathlib import Path as _Path

import numpy as _np


class _FmmEvaluator(_ct.Structure):
    """Opaque runtime KiFMM object."""

    _fields_ = [("ctype", _ct.c_int), ("ctranslation_type", _ct.c_int), ("data", _ct.c_void_p)]


class _ModifiedHelmholtzEvaluator(_ct.Structure):
    """Opaque complex modified-Helmholtz KiFMM object."""

    _fields_ = [("data", _ct.c_void_p)]


class _Potential(_ct.Structure):
    """Potential data returned by KiFMM."""

    _fields_ = [("len", _ct.c_size_t), ("data", _ct.c_void_p), ("scalar", _ct.c_int)]


class _GlobalIndices(_ct.Structure):
    """Permutation data returned by KiFMM."""

    _fields_ = [("len", _ct.c_size_t), ("data", _ct.c_void_p)]


_SCALAR_TYPE_F64 = 1
_SCALAR_TYPE_C64 = 3
_KIFMM_LIB = None


def _library_filename():
    """Return platform-specific KiFMM library filename."""
    if _os.name == "nt":
        return "kifmm.dll"
    if _os.uname().sysname == "Darwin":
        return "libkifmm.dylib"
    return "libkifmm.so"


def _candidate_library_paths():
    """Yield candidate library paths for a local KiFMM build."""
    libname = _library_filename()
    candidates = []

    for env_name in ("BEMPP_KIFMM_LIBRARY", "BEMPP_KIFMM_LIB", "KIFMM_LIBRARY", "KIFMM_LIB"):
        value = _os.environ.get(env_name)
        if value:
            candidates.append(value)

    for env_name in ("BEMPP_KIFMM_ROOT", "KIFMM_ROOT"):
        value = _os.environ.get(env_name)
        if value:
            root = _Path(value).expanduser()
            candidates.extend(
                [
                    root / "target" / "release" / libname,
                    root / "target" / "debug" / libname,
                    root / libname,
                ]
            )

    found = _find_library("kifmm")
    if found:
        candidates.append(found)

    this_file = _Path(__file__).resolve()
    for parent in this_file.parents:
        candidates.extend(
            [
                parent / "kifmm" / "target" / "release" / libname,
                parent / "kifmm" / "target" / "debug" / libname,
                parent / "kifmm" / libname,
            ]
        )

    unique_candidates = []
    seen = set()
    for candidate in candidates:
        candidate = str(candidate)
        if candidate not in seen:
            seen.add(candidate)
            unique_candidates.append(candidate)
    return unique_candidates


def _configure_library(lib):
    """Configure ctypes signatures for the KiFMM functions we use."""
    common_args = [
        _ct.c_bool,
        _ct.POINTER(_ct.c_size_t),
        _ct.c_size_t,
        _ct.c_bool,
        _ct.c_void_p,
        _ct.c_size_t,
        _ct.c_void_p,
        _ct.c_size_t,
        _ct.c_void_p,
        _ct.c_size_t,
        _ct.c_bool,
        _ct.c_uint64,
        _ct.c_uint64,
        _ct.c_size_t,
    ]

    lib.laplace_fft_f64_alloc.argtypes = common_args
    lib.laplace_fft_f64_alloc.restype = _ct.POINTER(_FmmEvaluator)

    lib.helmholtz_fft_f64_alloc.argtypes = [
        _ct.c_bool,
        _ct.POINTER(_ct.c_size_t),
        _ct.c_size_t,
        _ct.c_bool,
        _ct.c_double,
        _ct.c_void_p,
        _ct.c_size_t,
        _ct.c_void_p,
        _ct.c_size_t,
        _ct.c_void_p,
        _ct.c_size_t,
        _ct.c_bool,
        _ct.c_uint64,
        _ct.c_uint64,
        _ct.c_size_t,
    ]
    lib.helmholtz_fft_f64_alloc.restype = _ct.POINTER(_FmmEvaluator)

    lib.modified_helmholtz_fft_f64_alloc.argtypes = lib.helmholtz_fft_f64_alloc.argtypes
    lib.modified_helmholtz_fft_f64_alloc.restype = _ct.POINTER(_ModifiedHelmholtzEvaluator)

    lib.modified_helmholtz_evaluate.argtypes = [_ct.POINTER(_ModifiedHelmholtzEvaluator)]
    lib.modified_helmholtz_evaluate.restype = None
    lib.modified_helmholtz_clear.argtypes = [_ct.POINTER(_ModifiedHelmholtzEvaluator)]
    lib.modified_helmholtz_clear.restype = None
    lib.modified_helmholtz_attach_charges_unordered.argtypes = [
        _ct.POINTER(_ModifiedHelmholtzEvaluator),
        _ct.c_void_p,
        _ct.c_size_t,
    ]
    lib.modified_helmholtz_attach_charges_unordered.restype = None
    lib.modified_helmholtz_all_potentials.argtypes = [_ct.POINTER(_ModifiedHelmholtzEvaluator)]
    lib.modified_helmholtz_all_potentials.restype = _ct.POINTER(_Potential)
    lib.modified_helmholtz_global_indices_target_tree.argtypes = [
        _ct.POINTER(_ModifiedHelmholtzEvaluator)
    ]
    lib.modified_helmholtz_global_indices_target_tree.restype = _ct.POINTER(_GlobalIndices)
    lib.modified_helmholtz_free_evaluator.argtypes = [_ct.POINTER(_ModifiedHelmholtzEvaluator)]
    lib.modified_helmholtz_free_evaluator.restype = None

    lib.evaluate.argtypes = [_ct.POINTER(_FmmEvaluator)]
    lib.evaluate.restype = _ct.c_void_p

    lib.clear.argtypes = [_ct.POINTER(_FmmEvaluator)]
    lib.clear.restype = None

    lib.attach_charges_unordered.argtypes = [_ct.POINTER(_FmmEvaluator), _ct.c_void_p, _ct.c_size_t]
    lib.attach_charges_unordered.restype = None

    lib.all_potentials.argtypes = [_ct.POINTER(_FmmEvaluator)]
    lib.all_potentials.restype = _ct.POINTER(_Potential)

    lib.global_indices_target_tree.argtypes = [_ct.POINTER(_FmmEvaluator)]
    lib.global_indices_target_tree.restype = _ct.POINTER(_GlobalIndices)

    lib.free_fmm_evaluator.argtypes = [_ct.POINTER(_FmmEvaluator)]
    lib.free_fmm_evaluator.restype = None


def _load_kifmm_library(raise_on_error=True):
    """Load KiFMM shared library once and return the configured CDLL."""
    global _KIFMM_LIB

    if _KIFMM_LIB is not None:
        return _KIFMM_LIB

    errors = []
    for candidate in _candidate_library_paths():
        try:
            if _os.sep in candidate and not _Path(candidate).exists():
                continue
            lib = _ct.CDLL(candidate)
            _configure_library(lib)
            _KIFMM_LIB = lib
            return _KIFMM_LIB
        except OSError as exc:
            errors.append(f"{candidate}: {exc}")

    if raise_on_error:
        searched = "\n".join(errors) if errors else "No KiFMM library candidates found."
        raise OSError(
            "Could not load KiFMM. Set BEMPP_KIFMM_LIBRARY or BEMPP_KIFMM_ROOT to a KiFMM build.\n"
            + searched
        )

    return None


def check_for_kifmm():
    """Return true if a compatible KiFMM library can be loaded."""
    return _load_kifmm_library(raise_on_error=False) is not None


def _to_kifmm_coordinates(points):
    """Convert Bempp point cloud arrays to KiFMM's interleaved coordinate layout."""
    arr = _np.asarray(points, dtype=_np.float64)
    if arr.ndim != 2:
        raise ValueError("KiFMM expects a 2D point array.")
    if arr.shape[1] == 3:
        return _np.ascontiguousarray(arr).reshape(-1)
    if arr.shape[0] == 3:
        return _np.ascontiguousarray(arr.T).reshape(-1)
    raise ValueError("Point arrays must have shape (N, 3) or (3, N).")


class KifmmInterface(object):
    """Interface to KiFMM."""

    def __init__(
        self,
        source_points,
        target_points,
        mode,
        wavenumber=None,
        depth=4,
        expansion_order=5,
        ncrit=400,
        precision="double",
        singular_correction=None,
    ):
        """Instantiate a KiFMM session."""
        import bempp_cl.api

        if precision not in ("single", "double"):
            raise ValueError("KiFMM interface expects precision to be 'single' or 'double'.")
        if precision == "single":
            bempp_cl.api.log(
                "KiFMM evaluates internally in double precision and casts results back to single precision.",
                level="debug",
            )

        self._lib = _load_kifmm_library()
        self._singular_correction = singular_correction
        self._source_points = _np.asarray(source_points)
        self._target_points = _np.asarray(target_points)
        self._mode = mode
        self._precision = precision

        self._source_coordinates = _to_kifmm_coordinates(source_points)
        self._target_coordinates = _to_kifmm_coordinates(target_points)
        self._n_source_points = self._source_coordinates.size // 3
        self._n_target_points = self._target_coordinates.size // 3

        if mode == "laplace":
            self._kernel_parameters = _np.array([], dtype="float64")
            self._charge_dtype = _np.float64
            self._potential_dtype = _np.float64
            alloc = self._lib.laplace_fft_f64_alloc
            alloc_extra = ()
        elif mode == "helmholtz":
            if _np.imag(wavenumber) != 0:
                raise ValueError("KiFMM currently supports only real Helmholtz wavenumbers.")
            self._kernel_parameters = _np.array([_np.real(wavenumber), 0.0], dtype="float64")
            self._charge_dtype = _np.complex128
            self._potential_dtype = _np.complex128
            alloc = self._lib.helmholtz_fft_f64_alloc
            alloc_extra = (_ct.c_double(_np.real(wavenumber)),)
        elif mode == "modified_helmholtz":
            if _np.imag(wavenumber) != 0 or _np.real(wavenumber) < 0:
                raise ValueError("KiFMM expects a nonnegative real modified Helmholtz parameter.")
            self._kernel_parameters = _np.array([_np.real(wavenumber)], dtype="float64")
            self._charge_dtype = _np.complex128
            self._potential_dtype = _np.complex128
            alloc = self._lib.modified_helmholtz_fft_f64_alloc
            alloc_extra = (_ct.c_double(_np.real(wavenumber)),)
        else:
            raise ValueError(f"Unsupported KiFMM mode '{mode}'.")

        self._expansion_order = _np.array([expansion_order], dtype=_np.uintp)
        self._charges = _np.zeros(self._n_source_points, dtype=self._charge_dtype)
        self._inverse_target_perm = None

        with bempp_cl.api.Timer(message="Initialising KiFMM."):
            self._fmm = alloc(
                False,
                self._expansion_order.ctypes.data_as(_ct.POINTER(_ct.c_size_t)),
                self._expansion_order.size,
                False,
                *alloc_extra,
                _ct.c_void_p(self._source_coordinates.ctypes.data),
                self._source_coordinates.size,
                _ct.c_void_p(self._target_coordinates.ctypes.data),
                self._target_coordinates.size,
                _ct.c_void_p(self._charges.ctypes.data),
                self._charges.size,
                False,
                _ct.c_uint64(ncrit),
                _ct.c_uint64(0),
                _ct.c_size_t(32),
            )

        if not self._fmm:
            raise RuntimeError("KiFMM allocation returned a null pointer.")

        if mode == "modified_helmholtz":
            self._clear = self._lib.modified_helmholtz_clear
            self._attach_charges = self._lib.modified_helmholtz_attach_charges_unordered
            self._evaluate_fmm = self._lib.modified_helmholtz_evaluate
            self._all_potentials = self._lib.modified_helmholtz_all_potentials
            self._target_indices = self._lib.modified_helmholtz_global_indices_target_tree
            self._free_fmm = self._lib.modified_helmholtz_free_evaluator
        else:
            self._clear = self._lib.clear
            self._attach_charges = self._lib.attach_charges_unordered
            self._evaluate_fmm = self._lib.evaluate
            self._all_potentials = self._lib.all_potentials
            self._target_indices = self._lib.global_indices_target_tree
            self._free_fmm = self._lib.free_fmm_evaluator

        self._inverse_target_perm = self._build_inverse_target_permutation()

    def __del__(self):
        """Free the KiFMM session."""
        try:
            if getattr(self, "_fmm", None):
                self._free_fmm(self._fmm)
                self._fmm = None
        except Exception:
            pass

    @property
    def number_of_source_points(self):
        """Return number of source points."""
        return self._n_source_points

    @property
    def number_of_target_points(self):
        """Return number of target points."""
        return self._n_target_points

    def _build_inverse_target_permutation(self):
        """Return permutation from KiFMM target order back to input order."""
        indices = self._target_indices(self._fmm).contents
        perm = _np.ctypeslib.as_array((_ct.c_size_t * indices.len).from_address(indices.data)).copy()
        inverse = _np.zeros_like(perm)
        for index, value in enumerate(perm):
            inverse[value] = index
        return inverse

    def _copy_result(self):
        """Copy KiFMM output into a Bempp-compatible array."""
        potentials = self._all_potentials(self._fmm).contents

        if self._potential_dtype == _np.float64:
            if potentials.scalar != _SCALAR_TYPE_F64:
                raise ValueError("Unexpected KiFMM scalar type for Laplace evaluation.")
            raw = _np.ctypeslib.as_array((_ct.c_double * potentials.len).from_address(potentials.data)).copy()
        else:
            if potentials.scalar != _SCALAR_TYPE_C64:
                raise ValueError("Unexpected KiFMM scalar type for Helmholtz evaluation.")
            raw = (
                _np.ctypeslib.as_array((_ct.c_double * potentials.len).from_address(potentials.data))
                .copy()
                .view(_np.complex128)
            )

        result = raw.reshape(1, self.number_of_target_points, 4)[0]
        return result[self._inverse_target_perm]

    def evaluate(self, vec, apply_singular_correction=True):
        """Evalute the FMM."""
        import bempp_cl.api
        from bempp_cl.api.fmm.helpers import debug_fmm, dense_interaction_evaluator

        vec = _np.asarray(vec)
        if vec.ndim != 1 or vec.size != self.number_of_source_points:
            raise ValueError(
                "KiFMM expects a one-dimensional charge vector of length " f"{self.number_of_source_points}."
            )

        charges = _np.asarray(vec, dtype=self._charge_dtype)

        with bempp_cl.api.Timer(message="Evaluating KiFMM."):
            if bempp_cl.api.GLOBAL_PARAMETERS.fmm.dense_evaluation:
                result = dense_interaction_evaluator(
                    self._target_points,
                    self._source_points,
                    charges,
                    self._mode,
                    self._kernel_parameters,
                )
            else:
                self._charges = charges
                self._clear(self._fmm)
                self._attach_charges(
                    self._fmm,
                    _ct.c_void_p(self._charges.ctypes.data),
                    self._charges.size,
                )
                self._evaluate_fmm(self._fmm)
                result = self._copy_result()

            if bempp_cl.api.GLOBAL_PARAMETERS.fmm.debug:
                debug_fmm(
                    self._target_points,
                    self._source_points,
                    charges,
                    self._mode,
                    self._kernel_parameters,
                    result,
                )

            if apply_singular_correction and self._singular_correction is not None:
                # Modified Helmholtz uses a complex KiFMM kernel internally even
                # though Bempp's local correction operator is real. Apply that
                # real operator separately to the real and imaginary parts.
                if self._mode == "modified_helmholtz" and _np.iscomplexobj(charges):
                    correction = self._singular_correction @ _np.real(charges)
                    correction = correction + 1j * (self._singular_correction @ _np.imag(charges))
                else:
                    correction = self._singular_correction @ charges
                result -= correction.reshape([-1, 4])

            if self._mode == "modified_helmholtz" and not _np.iscomplexobj(vec):
                result = _np.real(result)

            return result

    def as_matrix(self):
        """Return matrix representation of the FMM."""
        ident = _np.identity(self.number_of_source_points, dtype=self._charge_dtype)
        res = _np.zeros(
            (self.number_of_target_points, self.number_of_source_points),
            dtype=self._potential_dtype,
        )

        for index in range(self.number_of_source_points):
            res[:, index] = self.evaluate(ident[:, index])[:, 0]

        return res

    @classmethod
    def from_grid(
        cls,
        source_grid,
        mode,
        wavenumber=None,
        target_grid=None,
        precision="double",
        parameters=None,
        device_interface=None,
    ):
        """Initialise a KiFMM instance from a given source and target grid."""
        import bempp_cl.api
        from bempp_cl.api.fmm.helpers import get_local_interaction_operator
        from bempp_cl.api.integration.triangle_gauss import rule

        parameters = bempp_cl.api.assign_parameters(parameters)
        quadrature_order = parameters.quadrature.regular
        local_points, _ = rule(quadrature_order)

        if target_grid is None:
            target_grid = source_grid

        source_points = source_grid.map_to_point_cloud(quadrature_order, precision=precision)
        if target_grid != source_grid:
            target_points = target_grid.map_to_point_cloud(quadrature_order, precision=precision)
        else:
            target_points = source_points

        singular_correction = None
        if target_grid == source_grid:
            if mode == "laplace":
                singular_correction = get_local_interaction_operator(
                    source_grid,
                    local_points,
                    "laplace",
                    _np.array([], dtype="float64"),
                    precision,
                    False,
                    device_interface,
                )
            elif mode == "helmholtz":
                singular_correction = get_local_interaction_operator(
                    source_grid,
                    local_points,
                    "helmholtz",
                    _np.array([_np.real(wavenumber), _np.imag(wavenumber)], dtype="float64"),
                    precision,
                    True,
                    device_interface,
                )
            elif mode == "modified_helmholtz":
                singular_correction = get_local_interaction_operator(
                    source_grid,
                    local_points,
                    "modified_helmholtz",
                    _np.array([wavenumber], dtype="float64"),
                    precision,
                    False,
                    device_interface,
                )

        return cls(
            source_points,
            target_points,
            mode,
            wavenumber=wavenumber,
            depth=parameters.fmm.depth,
            expansion_order=parameters.fmm.expansion_order,
            ncrit=parameters.fmm.ncrit,
            precision=precision,
            singular_correction=singular_correction,
        )
