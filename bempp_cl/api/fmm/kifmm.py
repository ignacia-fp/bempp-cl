"""Main interface class to KiFMM via its C API."""

import ctypes as _ct
from ctypes.util import find_library as _find_library
import os as _os
from threading import Lock as _Lock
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

    # Optional extensions. Older KiFMM builds use the original four-column API.
    for name, handle in (
        ("kifmm_fft_apply_into", _FmmEvaluator),
        ("kifmm_modified_helmholtz_fft_apply_into", _ModifiedHelmholtzEvaluator),
    ):
        apply = getattr(lib, name, None)
        if apply is not None:
            apply.argtypes = [
                _ct.POINTER(handle), _ct.c_void_p, _ct.c_size_t, _ct.c_bool, _ct.c_void_p, _ct.c_size_t
            ]
            apply.restype = _ct.c_bool

    for name, handle in (
        ("kifmm_fft_batch_into", _FmmEvaluator),
        ("kifmm_modified_helmholtz_fft_batch_into", _ModifiedHelmholtzEvaluator),
    ):
        batch = getattr(lib, name, None)
        if batch is not None:
            batch.argtypes = [
                _ct.POINTER(handle), _ct.c_void_p, _ct.c_size_t, _ct.c_size_t, _ct.c_void_p, _ct.c_size_t
            ]
            batch.restype = _ct.c_bool

    if hasattr(lib, "kifmm_fft_apply_f32_into"):
        for mode in ("laplace", "helmholtz", "modified_helmholtz"):
            alloc = getattr(lib, mode + "_fft_f32_alloc")
            args = list(getattr(lib, mode + "_fft_f64_alloc").argtypes)
            if mode != "laplace":
                args[4] = _ct.c_float
            alloc.argtypes = args
            alloc.restype = _ct.c_void_p if mode == "modified_helmholtz" else _ct.POINTER(_FmmEvaluator)
        lib.modified_helmholtz_free_evaluator_f32.argtypes = [_ct.c_void_p]
        lib.modified_helmholtz_free_evaluator_f32.restype = None
        for prefix in ("kifmm_fft_", "kifmm_modified_helmholtz_fft_"):
            for op in ("apply", "batch"):
                fn = getattr(lib, prefix + op + "_f32_into")
                args = list(getattr(lib, prefix + op + "_into").argtypes)
                if "modified" in prefix:
                    args[0] = _ct.c_void_p
                fn.argtypes, fn.restype = args, _ct.c_bool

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
        prune_empty=False,
        native_precision="double",
        values_only=False,
    ):
        """Instantiate a KiFMM session."""
        import bempp_cl.api

        if precision not in ("single", "double"):
            raise ValueError("KiFMM interface expects precision to be 'single' or 'double'.")
        if native_precision not in ("single", "double"):
            raise ValueError("Invalid native KiFMM precision.")
        self.native_precision = native_precision
        self._values_only = bool(values_only)
        if precision == "single" and native_precision == "double":
            bempp_cl.api.log(
                "KiFMM evaluates internally in double precision and casts results back to single precision.",
                level="debug",
            )

        self._lib = _load_kifmm_library()
        self._apply_lock = _Lock()
        self._singular_correction = singular_correction
        self._source_points = _np.asarray(source_points)
        self._target_points = _np.asarray(target_points)
        self._mode = mode
        self._precision = precision

        self._source_coordinates = _to_kifmm_coordinates(source_points)
        if target_points is source_points:
            self._target_coordinates = self._source_coordinates
        else:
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

        # Root-only native FFT trees have no leaf output views. Avoid returning
        # uninitialised potentials for clouds smaller than ncrit. One level
        # preserves the direct near interactions without introducing M2L work.
        if int(ncrit) != ncrit or ncrit < 0 or int(depth) != depth or depth < 0:
            raise ValueError("KiFMM ncrit and depth must be nonnegative integers.")
        tree_ncrit, tree_depth = int(ncrit), 0
        if tree_ncrit and max(self._n_source_points, self._n_target_points) <= tree_ncrit:
            tree_ncrit, tree_depth = 0, 1
        elif not tree_ncrit:
            if depth < 1:
                raise ValueError("Set positive ncrit or a positive KiFMM depth.")
            tree_depth = int(depth)
        self._tree_ncrit, self._tree_depth = tree_ncrit, tree_depth
        self._expansion_order = _np.array([expansion_order], dtype=_np.uintp)
        self._charges = _np.zeros(self._n_source_points, dtype=self._charge_dtype)
        self._inverse_target_perm = None

        name = "kifmm_modified_helmholtz_fft_apply_into" if mode == "modified_helmholtz" else "kifmm_fft_apply_into"
        if native_precision == "single":
            if not hasattr(self._lib, "kifmm_fft_apply_f32_into"):
                raise RuntimeError("Single precision requires the precision library.")
            same = self._source_coordinates is self._target_coordinates
            self._source_coordinates = self._source_coordinates.astype(_np.float32)
            self._target_coordinates = self._source_coordinates if same else self._target_coordinates.astype(_np.float32)
            if not (_np.isfinite(self._source_coordinates).all() and _np.isfinite(self._target_coordinates).all()):
                raise ValueError("Non-finite coordinates after conversion to float32")
            self._charge_dtype = self._potential_dtype = _np.float32 if mode == "laplace" else _np.complex64
            self._charges = _np.zeros(self._n_source_points, dtype=self._charge_dtype)
            alloc = getattr(self._lib, mode + "_fft_f32_alloc")
            if alloc_extra:
                alloc_extra = (_ct.c_float(_np.real(wavenumber)),)
            name = name.replace("_into", "_f32_into")
        self._apply_into = getattr(self._lib, name, None)
        self._batch_into = getattr(self._lib, name.replace("_apply_", "_batch_"), None)
        if prune_empty and self._batch_into is None and target_points is not source_points:
            # Older libraries index local expansions with the source tree.
            # Different pruned trees can have incompatible layouts.
            import warnings
            warnings.warn("Disabling pruning for distinct clouds on a legacy KiFMM library.", RuntimeWarning)
            prune_empty = False

        if self._values_only and self._apply_into is None:
            raise RuntimeError("Value-only storage requires the FFT apply interface.")
        with bempp_cl.api.Timer(message="Initialising KiFMM."):
            self._fmm = alloc(
                False,
                self._expansion_order.ctypes.data_as(_ct.POINTER(_ct.c_size_t)),
                self._expansion_order.size,
                self._values_only,
                *alloc_extra,
                _ct.c_void_p(self._source_coordinates.ctypes.data),
                self._source_coordinates.size,
                _ct.c_void_p(self._target_coordinates.ctypes.data),
                self._target_coordinates.size,
                _ct.c_void_p(self._charges.ctypes.data),
                self._charges.size,
                bool(prune_empty),
                _ct.c_uint64(tree_ncrit),
                _ct.c_uint64(tree_depth),
                _ct.c_size_t(32),
            )

        if not self._fmm:
            raise RuntimeError("KiFMM allocation returned a null pointer.")

        if mode == "modified_helmholtz" and native_precision == "single":
            self._free_fmm = self._lib.modified_helmholtz_free_evaluator_f32
        elif mode == "modified_helmholtz":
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

        if self._apply_into is None:
            self._inverse_target_perm = self._build_inverse_target_permutation()

        # Bound the default temporary expansion storage on large meshes.
        default_batch = 6 if max(self._n_source_points, self._n_target_points) <= 50000 else 1
        self.batch_size = int(_os.environ.get("BEMPP_KIFMM_BATCH", default_batch))
        if not 1 <= self.batch_size <= 6:
            raise ValueError("BEMPP_KIFMM_BATCH must be between 1 and 6.")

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
        inverse = _np.empty_like(perm)
        inverse[perm] = _np.arange(perm.size, dtype=perm.dtype)
        return inverse

    def _copy_result(self):
        """Copy KiFMM output into a Bempp-compatible array."""
        potentials = self._all_potentials(self._fmm).contents

        if self._potential_dtype == _np.float64:
            if potentials.scalar != _SCALAR_TYPE_F64:
                raise ValueError("Unexpected KiFMM scalar type for Laplace evaluation.")
            raw = _np.ctypeslib.as_array((_ct.c_double * potentials.len).from_address(potentials.data))
        else:
            if potentials.scalar != _SCALAR_TYPE_C64:
                raise ValueError("Unexpected KiFMM scalar type for Helmholtz evaluation.")
            raw = (
                _np.ctypeslib.as_array((_ct.c_double * potentials.len).from_address(potentials.data))
                .view(_np.complex128)
            )

        result = raw.reshape(1, self.number_of_target_points, 4)[0]
        # Integer indexing makes an owning copy before the next native call.
        if self._inverse_target_perm is None:
            self._inverse_target_perm = self._build_inverse_target_permutation()
        return result[self._inverse_target_perm]

    def evaluate(self, vec, apply_singular_correction=True):
        """Evaluate the potential and its three target derivatives."""
        if self._values_only:
            raise ValueError("This KiFMM session has no gradient storage.")
        if self._mode == "laplace" and _np.iscomplexobj(vec):
            vec = _np.asarray(vec)
            return (self.evaluate(vec.real, apply_singular_correction)
                    + 1j * self.evaluate(vec.imag, apply_singular_correction))
        return self._evaluate(vec, apply_singular_correction, False)

    def evaluate_values(self, vec, apply_singular_correction=True):
        """Evaluate only the potential, reusing the gradient-capable tree."""
        import bempp_cl.api

        if self._mode == "laplace" and _np.iscomplexobj(vec):
            vec = _np.asarray(vec)
            return (self.evaluate_values(vec.real, apply_singular_correction)
                    + 1j * self.evaluate_values(vec.imag, apply_singular_correction))
        settings = bempp_cl.api.GLOBAL_PARAMETERS.fmm
        if self._apply_into is None or settings.dense_evaluation or settings.debug:
            return self.evaluate(vec, apply_singular_correction)[:, 0]
        return self._evaluate(vec, apply_singular_correction, True)[:, 0]

    def _evaluate_sequential_batch(self, vectors, apply_singular_correction):
        """Fill the output one density at a time without stacking temporary results."""
        first = self.evaluate_values(vectors[0], apply_singular_correction)
        result = _np.empty((len(vectors), first.size), dtype=first.dtype)
        result[0] = first
        for i in range(1, len(vectors)):
            result[i] = self.evaluate_values(vectors[i], apply_singular_correction)
        return result

    def evaluate_batch(self, vectors, apply_singular_correction=True):
        """Evaluate a row per density while sharing the tree and kernel evaluations."""
        import bempp_cl.api

        vectors = _np.asarray(vectors)
        if vectors.ndim != 2 or vectors.shape[1] != self.number_of_source_points or not len(vectors):
            raise ValueError("Expected a nonempty matrix with a row per density.")
        if self._mode == "laplace" and _np.iscomplexobj(vectors):
            return (self.evaluate_batch(vectors.real, apply_singular_correction)
                    + 1j * self.evaluate_batch(vectors.imag, apply_singular_correction))
        settings = bempp_cl.api.GLOBAL_PARAMETERS.fmm
        if settings.dense_evaluation or settings.debug or len(vectors) == 1:
            return self._evaluate_sequential_batch(vectors, apply_singular_correction)
        if self._batch_into is None or self.batch_size == 1:
            # Even when the native FMM must process one density at a time,
            # the near-field correction can share radial kernel evaluations.
            correct = getattr(self._singular_correction, "evaluate_batch", None)
            if apply_singular_correction and correct is not None:
                charges = _np.require(vectors, dtype=self._charge_dtype, requirements=["C", "A"])
                result = self._evaluate_sequential_batch(vectors, False)
                correction = correct(charges)
                if self._mode == "modified_helmholtz" and not _np.iscomplexobj(vectors):
                    correction = correction.real
                result -= correction
                return result
            return self._evaluate_sequential_batch(vectors, apply_singular_correction)
        charges = _np.require(vectors, dtype=self._charge_dtype, requirements=["C", "A"])
        result = _np.empty((len(vectors), self.number_of_target_points), dtype=self._potential_dtype)
        for i in range(0, len(vectors), self.batch_size):
            x = charges[i:i+self.batch_size]
            y = result[i:i+self.batch_size]
            if len(x) == 1:
                y[0] = self.evaluate_values(vectors[i], False)
                continue
            with self._apply_lock:
                if not self._batch_into(self._fmm, x.ctypes.data, x.size, len(x), y.ctypes.data, y.size):
                    raise RuntimeError("KiFMM rejected the matrix application.")
        if apply_singular_correction and self._singular_correction is not None:
            correct = getattr(self._singular_correction, "evaluate_batch", None)
            if correct is not None:
                result -= correct(charges)
            else:
                for i, row in enumerate(charges):
                    result[i] -= self._correct_all(vectors[i], row)[:, 0]
        return result.real if self._mode == "modified_helmholtz" and not _np.iscomplexobj(vectors) else result

    def _evaluate(self, vec, apply_singular_correction, values_only):
        """Return a target-major array with one or four columns."""
        import bempp_cl.api
        from bempp_cl.api.fmm.helpers import debug_fmm, dense_interaction_evaluator

        vec = _np.asarray(vec)
        if vec.ndim != 1 or vec.size != self.number_of_source_points:
            raise ValueError(
                "KiFMM expects a one-dimensional charge vector of length " f"{self.number_of_source_points}."
            )

        charges = _np.require(vec, dtype=self._charge_dtype, requirements=["C", "A"])

        # ctypes releases the GIL. Cached sessions share mutable native buffers.
        with self._apply_lock, bempp_cl.api.Timer(message="Evaluating KiFMM."):
            if bempp_cl.api.GLOBAL_PARAMETERS.fmm.dense_evaluation:
                result = dense_interaction_evaluator(
                    self._target_points,
                    self._source_points,
                    charges,
                    self._mode,
                    self._kernel_parameters,
                )
            elif self._apply_into is not None:
                result = _np.empty((self.number_of_target_points, 1 if values_only else 4), dtype=self._potential_dtype)
                if not self._apply_into(
                    self._fmm, charges.ctypes.data, charges.size, values_only, result.ctypes.data, result.size
                ):
                    raise RuntimeError("KiFMM rejected the FFT application.")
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
                potential_correction = getattr(self._singular_correction, "evaluate_values", None)
                if values_only and potential_correction is not None:
                    # The direct Numba correction accepts complex charges even for a real kernel.
                    result[:, 0] -= potential_correction(charges)
                else:
                    result -= self._correct_all(vec, charges)[:, :result.shape[1]]

            if self._mode == "modified_helmholtz" and not _np.iscomplexobj(vec):
                result = _np.real(result)

            return result

    def _correct_all(self, vec, charges):
        """Apply a four-component correction, including sparse and OpenCL implementations."""
        if self._mode == "modified_helmholtz" and _np.iscomplexobj(charges):
            correction = self._singular_correction @ _np.real(charges)
            if _np.iscomplexobj(vec):
                correction = correction + 1j * (self._singular_correction @ _np.imag(charges))
        else:
            correction = self._singular_correction @ charges
        return correction.reshape([-1, 4])

    def as_matrix(self):
        """Return matrix representation of the FMM."""
        # Bound temporary storage independently of the number of columns.
        width = self.batch_size if self._batch_into is not None else 1
        n = self.number_of_source_points
        unit = _np.zeros((width, n), dtype=self._charge_dtype)
        res = _np.empty((self.number_of_target_points, n), dtype=self._potential_dtype)
        for first in range(0, n, width):
            count = min(n-first, width)
            rows = _np.arange(count)
            unit[rows, first+rows] = 1
            res[:, first:first+count] = self.evaluate_batch(unit[:count]).T
            unit[rows, first+rows] = 0

        return res

    @classmethod
    def _backend_options(cls, parameters):
        return {}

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
            native_precision=getattr(parameters.fmm, "kifmm_precision", "double"),
            singular_correction=singular_correction,
            prune_empty=target_grid == source_grid and getattr(parameters.fmm, "kifmm_prune_empty", False),
            **cls._backend_options(parameters),
        )
