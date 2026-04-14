"""Profile Maxwell FMM matvecs and split backend work from Bempp-side work."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

import bempp_cl.api


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _extract_closure(function):
    return dict(zip(function.__code__.co_freevars, [cell.cell_contents for cell in function.__closure__]))


def _backend_name(fmm_interface):
    if hasattr(fmm_interface, "_module") and hasattr(fmm_interface, "_tree"):
        return "exafmm"
    if hasattr(fmm_interface, "_lib") and hasattr(fmm_interface, "_fmm"):
        return "kifmm"
    return type(fmm_interface).__name__.lower()


def _timed_fmm_eval(fmm_interface, charge_vec):
    backend = _backend_name(fmm_interface)
    timings = {
        "fmm_prepare": 0.0,
        "fmm_core": 0.0,
        "fmm_extract": 0.0,
        "fmm_local_correction": 0.0,
    }

    if bempp_cl.api.GLOBAL_PARAMETERS.fmm.dense_evaluation:
        t0 = time.perf_counter()
        result = fmm_interface.evaluate(charge_vec)
        timings["fmm_core"] = time.perf_counter() - t0
        timings["total"] = sum(timings.values())
        return result, timings

    if backend == "exafmm":
        t0 = time.perf_counter()
        fmm_interface._module.update_charges(fmm_interface._tree, charge_vec)
        timings["fmm_prepare"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        fmm_interface._module.clear_values(fmm_interface._tree)
        timings["fmm_prepare"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        result = fmm_interface._module.evaluate(fmm_interface._tree, fmm_interface._fmm)
        timings["fmm_core"] = time.perf_counter() - t0

        charges = charge_vec
    elif backend == "kifmm":
        charges = np.asarray(charge_vec, dtype=fmm_interface._charge_dtype)
        fmm_interface._charges = charges

        t0 = time.perf_counter()
        fmm_interface._lib.clear(fmm_interface._fmm)
        timings["fmm_prepare"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        fmm_interface._lib.attach_charges_unordered(
            fmm_interface._fmm,
            fmm_interface._charges.ctypes.data,
            fmm_interface._charges.size,
        )
        timings["fmm_prepare"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        fmm_interface._lib.evaluate(fmm_interface._fmm)
        timings["fmm_core"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        result = fmm_interface._copy_result()
        timings["fmm_extract"] = time.perf_counter() - t0
    else:
        raise ValueError(f"Unsupported FMM backend for profiling: {backend}")

    if fmm_interface._singular_correction is not None:
        t0 = time.perf_counter()
        result -= (fmm_interface._singular_correction @ charges).reshape([-1, 4])
        timings["fmm_local_correction"] = time.perf_counter() - t0

    timings["total"] = sum(timings.values())
    return result, timings


def _empty_bucket():
    return {
        "source_maps": 0.0,
        "target_maps": 0.0,
        "fmm_prepare": 0.0,
        "fmm_core": 0.0,
        "fmm_extract": 0.0,
        "fmm_local_correction": 0.0,
        "misc_numpy": 0.0,
        "singular_part": 0.0,
        "total": 0.0,
    }


def _profile_electric(op, x):
    closure = _extract_closure(op._evaluator._evaluator)
    fmm_interface = closure["fmm_interface"]
    domain_rwg_map = closure["domain_rwg_map"]
    dual_rwg_map = closure["dual_rwg_map"]
    domain_div_map = closure["domain_div_map"]
    dual_div_map = closure["dual_div_map"]
    singular_part = closure["singular_part"]
    wavenumber = closure["wavenumber"]

    bucket = _empty_bucket()

    t_total = time.perf_counter()
    result = np.zeros(closure["dual_to_range"].global_dof_count, dtype=np.complex128)

    for index in range(3):
        t0 = time.perf_counter()
        charges = domain_rwg_map[index] @ x
        bucket["source_maps"] += time.perf_counter() - t0

        fmm_res, call = _timed_fmm_eval(fmm_interface, charges)
        bucket["fmm_prepare"] += call["fmm_prepare"]
        bucket["fmm_core"] += call["fmm_core"]
        bucket["fmm_extract"] += call["fmm_extract"]
        bucket["fmm_local_correction"] += call["fmm_local_correction"]

        t0 = time.perf_counter()
        result += dual_rwg_map[index] @ fmm_res[:, 0]
        bucket["target_maps"] += time.perf_counter() - t0

    t0 = time.perf_counter()
    result *= -1j * wavenumber
    bucket["misc_numpy"] += time.perf_counter() - t0

    t0 = time.perf_counter()
    div_charges = domain_div_map @ x
    bucket["source_maps"] += time.perf_counter() - t0

    fmm_res, call = _timed_fmm_eval(fmm_interface, div_charges)
    bucket["fmm_prepare"] += call["fmm_prepare"]
    bucket["fmm_core"] += call["fmm_core"]
    bucket["fmm_extract"] += call["fmm_extract"]
    bucket["fmm_local_correction"] += call["fmm_local_correction"]

    t0 = time.perf_counter()
    result -= 1 / (1j * wavenumber) * (dual_div_map @ fmm_res[:, 0])
    bucket["target_maps"] += time.perf_counter() - t0

    t0 = time.perf_counter()
    result += singular_part @ x
    bucket["singular_part"] += time.perf_counter() - t0

    bucket["total"] = time.perf_counter() - t_total
    return result, bucket, fmm_interface


def _profile_magnetic(op, x):
    closure = _extract_closure(op._evaluator._evaluator)
    fmm_interface = closure["fmm_interface"]
    domain_rwg_map = closure["domain_rwg_map"]
    dual_rwg_map = closure["dual_rwg_map"]
    singular_part = closure["singular_part"]

    bucket = _empty_bucket()
    values = []

    t_total = time.perf_counter()

    for index in range(3):
        t0 = time.perf_counter()
        charges = domain_rwg_map[index] @ x
        bucket["source_maps"] += time.perf_counter() - t0

        fmm_res, call = _timed_fmm_eval(fmm_interface, charges)
        bucket["fmm_prepare"] += call["fmm_prepare"]
        bucket["fmm_core"] += call["fmm_core"]
        bucket["fmm_extract"] += call["fmm_extract"]
        bucket["fmm_local_correction"] += call["fmm_local_correction"]
        values.append(fmm_res[:, 1:])

    t0 = time.perf_counter()
    curl_x = values[2][:, 1] - values[1][:, 2]
    curl_y = values[0][:, 2] - values[2][:, 0]
    curl_z = values[1][:, 0] - values[0][:, 1]
    bucket["misc_numpy"] += time.perf_counter() - t0

    t0 = time.perf_counter()
    result = -(dual_rwg_map[0] @ curl_x + dual_rwg_map[1] @ curl_y + dual_rwg_map[2] @ curl_z)
    bucket["target_maps"] += time.perf_counter() - t0

    t0 = time.perf_counter()
    result += singular_part @ x
    bucket["singular_part"] += time.perf_counter() - t0

    bucket["total"] = time.perf_counter() - t_total
    return result, bucket, fmm_interface


def _mean_buckets(buckets):
    return {key: float(np.mean([bucket[key] for bucket in buckets])) for key in buckets[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", choices=["electric", "magnetic"], default="electric")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--device-interface", choices=["numba", "opencl"], default="numba")
    parser.add_argument("--fmm-backend", choices=["auto", "exafmm", "kifmm"], default="auto")
    parser.add_argument("--expansion-order", type=int, default=10)
    parser.add_argument("--wavenumber", type=float, default=1.5)
    args = parser.parse_args()

    repo_root = _repo_root()
    test_data = repo_root / "test" / "data"

    bempp_cl.api.DEFAULT_DEVICE_INTERFACE = args.device_interface
    bempp_cl.api.GLOBAL_PARAMETERS.fmm.expansion_order = args.expansion_order
    resolved_backend = bempp_cl.api.select_fmm_backend(args.fmm_backend)
    bempp_cl.api.GLOBAL_PARAMETERS.fmm.backend = resolved_backend

    grid = bempp_cl.api.import_grid(str(test_data / "fmm_grid.msh"))
    vec = np.load(test_data / "fmm_rwg_vec.npy")

    rwg = bempp_cl.api.function_space(grid, "RWG", 0)
    snc = bempp_cl.api.function_space(grid, "SNC", 0)

    operator_factory = {
        "electric": bempp_cl.api.operators.boundary.maxwell.electric_field,
        "magnetic": bempp_cl.api.operators.boundary.maxwell.magnetic_field,
    }[args.operator]
    profile_impl = {
        "electric": _profile_electric,
        "magnetic": _profile_magnetic,
    }[args.operator]

    t0 = time.perf_counter()
    op = operator_factory(rwg, rwg, snc, args.wavenumber, assembler=resolved_backend).weak_form()
    assembly_seconds = time.perf_counter() - t0

    # Warm the path once so one-time setup does not dominate the repeated timings.
    _ = op @ vec

    actual_times = []
    manual_buckets = []
    max_diffs = []
    fmm_interface = None

    for _ in range(args.repetitions):
        t0 = time.perf_counter()
        actual = op @ vec
        actual_times.append(time.perf_counter() - t0)

        manual, bucket, fmm_interface = profile_impl(op, vec)
        manual_buckets.append(bucket)
        max_diffs.append(float(np.max(np.abs(actual - manual))))

    summary = {
        "operator": args.operator,
        "assembly_seconds": assembly_seconds,
        "actual_matvec_seconds": {
            "runs": actual_times,
            "mean": float(np.mean(actual_times)),
            "min": float(np.min(actual_times)),
            "max": float(np.max(actual_times)),
        },
        "manual_profile_seconds_mean": _mean_buckets(manual_buckets),
        "manual_vs_actual_max_abs_diff": {
            "runs": max_diffs,
            "max": float(np.max(max_diffs)),
        },
        "shape": list(op.shape),
        "number_of_source_points": fmm_interface.number_of_source_points,
        "number_of_target_points": fmm_interface.number_of_target_points,
        "expansion_order": args.expansion_order,
        "device_interface": args.device_interface,
        "requested_fmm_backend": args.fmm_backend,
        "resolved_fmm_backend": resolved_backend,
        "profiled_backend": _backend_name(fmm_interface),
        "host_platform": platform.machine(),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
