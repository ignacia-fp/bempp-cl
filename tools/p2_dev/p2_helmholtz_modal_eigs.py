#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.special import factorial, lpmv, spherical_jn, spherical_yn


CSV_HEADER = [
    "kappa",
    "ell",
    "m",
    "meshMode",
    "ppwlTarget",
    "ppwl",
    "lambda",
    "radius",
    "hTarget",
    "h",
    "boundaryRefineLevel",
    "surfaceArea",
    "ntri",
    "ndofP2",
    "assembler",
    "quadratureOrder",
    "slpRealStatus",
    "lambdaTheoSlpRealRe",
    "lambdaTheoSlpRealIm",
    "lambdaDiscSlpRealRe",
    "lambdaDiscSlpRealIm",
    "lambdaRelErrSlpReal",
    "absResSlpReal",
    "relResSlpReal",
    "slpImagStatus",
    "lambdaTheoSlpImagRe",
    "lambdaTheoSlpImagIm",
    "lambdaDiscSlpImagRe",
    "lambdaDiscSlpImagIm",
    "lambdaRelErrSlpImag",
    "absResSlpImag",
    "relResSlpImag",
    "dlpStatus",
    "lambdaTheoDlpRe",
    "lambdaTheoDlpIm",
    "lambdaDiscDlpRe",
    "lambdaDiscDlpIm",
    "lambdaRelErrDlp",
    "absResDlp",
    "relResDlp",
    "adlpStatus",
    "lambdaTheoAdlpRe",
    "lambdaTheoAdlpIm",
    "lambdaDiscAdlpRe",
    "lambdaDiscAdlpIm",
    "lambdaRelErrAdlp",
    "absResAdlp",
    "relResAdlp",
    "hypStatus",
    "lambdaTheoHypRe",
    "lambdaTheoHypIm",
    "lambdaDiscHypRe",
    "lambdaDiscHypIm",
    "lambdaRelErrHyp",
    "absResHyp",
    "relResHyp",
    "discDiffDlpAdlp",
]


def import_bempp(repo_path: str):
    sys.path.insert(0, repo_path)
    import bempp_cl.api
    from bempp_cl.api.operators.boundary import helmholtz

    return bempp_cl.api, helmholtz


def parse_csv_list(text: str, cast):
    values = []
    for piece in text.split(","):
        piece = piece.strip()
        if piece:
            values.append(cast(piece))
    return values


def average_meshwidth(surface_area: float, ntri: int) -> float:
    return math.sqrt(4.0 * surface_area / (math.sqrt(3.0) * ntri))


def spherical_h1(ell: int, z):
    return spherical_jn(ell, z) + 1j * spherical_yn(ell, z)


def spherical_h1_prime(ell: int, z):
    return spherical_jn(ell, z, derivative=True) + 1j * spherical_yn(ell, z, derivative=True)


def spherical_harmonic(points: np.ndarray, ell: int, m: int) -> np.ndarray:
    rr = np.linalg.norm(points, axis=0)
    theta = np.arccos(np.clip(points[2, :] / rr, -1.0, 1.0))
    phi = np.mod(np.arctan2(points[1, :], points[0, :]), 2.0 * math.pi)

    if m >= 0:
        norm = math.sqrt(
            (2.0 * ell + 1.0)
            / (4.0 * math.pi)
            * float(factorial(ell - m, exact=False))
            / float(factorial(ell + m, exact=False))
        )
        return ((-1) ** m) * norm * lpmv(m, ell, np.cos(theta)) * np.exp(1j * m * phi)

    pos = -m
    y_pos = spherical_harmonic(points, ell, pos)
    return ((-1) ** pos) * np.conjugate(y_pos)


def build_mode_projection_parameters(bempp_api, quadrature_order: int):
    params = bempp_api.DefaultParameters()
    params.quadrature.regular = quadrature_order
    return params


def build_mode_grid_function(bempp_api, space, ell: int, m: int, *, quadrature_order: int):
    parameters = build_mode_projection_parameters(bempp_api, quadrature_order)

    @bempp_api.complex_callable(jit=False)
    def mode_fun(x, n, domain_index, result):
        point = np.asarray(x, dtype=float).reshape(3, 1)
        result[0] = spherical_harmonic(point, ell, m)[0]

    return bempp_api.GridFunction(space, fun=mode_fun, parameters=parameters)


def lambda_single_layer(kappa_complex, ell: int, radius: float) -> complex:
    z = kappa_complex * radius
    return 1j * kappa_complex * radius * radius * spherical_jn(ell, z) * spherical_h1(ell, z)


def lambda_adjoint_double_layer(kappa: float, ell: int, radius: float) -> complex:
    z = kappa * radius
    return 0.5 + 1j * (kappa**2) * radius * radius * spherical_jn(ell, z) * spherical_h1_prime(ell, z)


def lambda_double_layer(kappa: float, ell: int, radius: float) -> complex:
    # On the sphere, the modal eigenvalues for K and K' coincide on Y_l^m.
    return lambda_adjoint_double_layer(kappa, ell, radius)


def lambda_hypersingular(kappa: float, ell: int, radius: float) -> complex:
    lam_v = lambda_single_layer(kappa, ell, radius)
    lam_kp = lambda_adjoint_double_layer(kappa, ell, radius)
    return (0.25 - lam_kp * lam_kp) / lam_v


def relative_ratio_error(lambda_disc: complex, lambda_theo: complex, atol: float = 1.0e-14) -> float:
    if abs(lambda_theo) < atol:
        return float("nan")
    return float(abs(lambda_disc / lambda_theo - 1.0))


def fit_eigenpair_to_mode(operator, mode_domain, mode_range, dual_space):
    actual = np.asarray(operator.weak_form() * mode_domain.coefficients).reshape(-1)
    template = np.asarray(mode_range.projections(dual_space)).reshape(-1)
    denom = np.vdot(template, template)
    if abs(denom) <= 1.0e-30:
        lam_disc = complex(float("nan"), float("nan"))
    else:
        lam_disc = np.vdot(template, actual) / denom
    return actual, template, lam_disc


def absolute_load_residual(actual: np.ndarray, template: np.ndarray, lambda_theo: complex) -> float:
    return float(np.linalg.norm(actual - lambda_theo * template))


def relative_load_residual(actual: np.ndarray, template: np.ndarray, lambda_theo: complex) -> float:
    template_norm = np.linalg.norm(template)
    if template_norm <= 1.0e-30:
        return float("nan")
    return float(np.linalg.norm(actual - lambda_theo * template) / template_norm)


def evaluate_modal_operator(lambda_theo: complex, operator, mode_domain, mode_range, dual_space) -> dict:
    actual, template, lam_disc = fit_eigenpair_to_mode(operator, mode_domain, mode_range, dual_space)
    return {
        "status": "ok",
        "lambdaDisc": lam_disc,
        "lambdaRelErr": relative_ratio_error(lam_disc, lambda_theo),
        "absRes": absolute_load_residual(actual, template, lambda_theo),
        "relRes": relative_load_residual(actual, template, lambda_theo),
    }


def failed_metrics(exc: Exception) -> dict:
    nan = float("nan")
    return {
        "status": f"{type(exc).__name__}: {exc}",
        "lambdaDisc": complex(nan, nan),
        "lambdaRelErr": nan,
        "absRes": nan,
        "relRes": nan,
    }


def build_mesh(args, bempp_api, kappa: float):
    lam = 2.0 * math.pi / kappa
    h_target = lam / args.ppwl_target

    if args.mesh_mode == "gmsh-h":
        grid = bempp_api.shapes.sphere(r=args.radius, h=h_target)
        level = -1
    else:
        grid = bempp_api.shapes.regular_sphere(args.regular_level)
        level = args.regular_level

    surface_area = float(np.sum(grid.volumes))
    h = average_meshwidth(surface_area, grid.number_of_elements)
    return {
        "grid": grid,
        "level": level,
        "hTarget": h_target,
        "h": h,
        "surfaceArea": surface_area,
        "ppwl": lam / h,
    }


def run_case(args, bempp_api, helmholtz, kappa: float, ell: int, m: int) -> dict:
    mesh = build_mesh(args, bempp_api, kappa)
    space = bempp_api.function_space(mesh["grid"], "P", 2)
    mode = build_mode_grid_function(
        bempp_api,
        space,
        ell,
        m,
        quadrature_order=args.quadrature_order,
    )

    lam = 2.0 * math.pi / kappa
    lam_slp_real = lambda_single_layer(kappa, ell, args.radius)
    lam_slp_imag = lambda_single_layer(1j * kappa, ell, args.radius)
    lam_dlp = lambda_double_layer(kappa, ell, args.radius)
    lam_adlp = lambda_adjoint_double_layer(kappa, ell, args.radius)
    lam_hyp = lambda_hypersingular(kappa, ell, args.radius)

    try:
        slp_real = evaluate_modal_operator(
            lam_slp_real,
            helmholtz.single_layer(space, space, space, kappa, assembler=args.assembler),
            mode,
            mode,
            space,
        )
    except Exception as exc:
        slp_real = failed_metrics(exc)

    try:
        slp_imag = evaluate_modal_operator(
            lam_slp_imag,
            helmholtz.single_layer(space, space, space, 1j * kappa, assembler=args.assembler),
            mode,
            mode,
            space,
        )
    except Exception as exc:
        slp_imag = failed_metrics(exc)

    try:
        dlp = evaluate_modal_operator(
            lam_dlp,
            helmholtz.double_layer(space, space, space, kappa, assembler=args.assembler),
            mode,
            mode,
            space,
        )
    except Exception as exc:
        dlp = failed_metrics(exc)

    try:
        adlp = evaluate_modal_operator(
            lam_adlp,
            helmholtz.adjoint_double_layer(space, space, space, kappa, assembler=args.assembler),
            mode,
            mode,
            space,
        )
    except Exception as exc:
        adlp = failed_metrics(exc)

    try:
        hyp = evaluate_modal_operator(
            lam_hyp,
            helmholtz.hypersingular(space, space, space, kappa, assembler=args.assembler),
            mode,
            mode,
            space,
        )
    except Exception as exc:
        hyp = failed_metrics(exc)

    dlp_adlp_diff = (
        float(abs(dlp["lambdaDisc"] - adlp["lambdaDisc"]))
        if np.isfinite(dlp["lambdaDisc"].real) and np.isfinite(adlp["lambdaDisc"].real)
        else float("nan")
    )

    row = {
        "kappa": kappa,
        "ell": ell,
        "m": m,
        "meshMode": args.mesh_mode,
        "ppwlTarget": args.ppwl_target,
        "ppwl": mesh["ppwl"],
        "lambda": lam,
        "radius": args.radius,
        "hTarget": mesh["hTarget"],
        "h": mesh["h"],
        "boundaryRefineLevel": mesh["level"],
        "surfaceArea": mesh["surfaceArea"],
        "ntri": mesh["grid"].number_of_elements,
        "ndofP2": space.global_dof_count,
        "assembler": args.assembler,
        "quadratureOrder": args.quadrature_order,
        "slpRealStatus": slp_real["status"],
        "lambdaTheoSlpRealRe": lam_slp_real.real,
        "lambdaTheoSlpRealIm": lam_slp_real.imag,
        "lambdaDiscSlpRealRe": slp_real["lambdaDisc"].real,
        "lambdaDiscSlpRealIm": slp_real["lambdaDisc"].imag,
        "lambdaRelErrSlpReal": slp_real["lambdaRelErr"],
        "absResSlpReal": slp_real["absRes"],
        "relResSlpReal": slp_real["relRes"],
        "slpImagStatus": slp_imag["status"],
        "lambdaTheoSlpImagRe": lam_slp_imag.real,
        "lambdaTheoSlpImagIm": lam_slp_imag.imag,
        "lambdaDiscSlpImagRe": slp_imag["lambdaDisc"].real,
        "lambdaDiscSlpImagIm": slp_imag["lambdaDisc"].imag,
        "lambdaRelErrSlpImag": slp_imag["lambdaRelErr"],
        "absResSlpImag": slp_imag["absRes"],
        "relResSlpImag": slp_imag["relRes"],
        "dlpStatus": dlp["status"],
        "lambdaTheoDlpRe": lam_dlp.real,
        "lambdaTheoDlpIm": lam_dlp.imag,
        "lambdaDiscDlpRe": dlp["lambdaDisc"].real,
        "lambdaDiscDlpIm": dlp["lambdaDisc"].imag,
        "lambdaRelErrDlp": dlp["lambdaRelErr"],
        "absResDlp": dlp["absRes"],
        "relResDlp": dlp["relRes"],
        "adlpStatus": adlp["status"],
        "lambdaTheoAdlpRe": lam_adlp.real,
        "lambdaTheoAdlpIm": lam_adlp.imag,
        "lambdaDiscAdlpRe": adlp["lambdaDisc"].real,
        "lambdaDiscAdlpIm": adlp["lambdaDisc"].imag,
        "lambdaRelErrAdlp": adlp["lambdaRelErr"],
        "absResAdlp": adlp["absRes"],
        "relResAdlp": adlp["relRes"],
        "hypStatus": hyp["status"],
        "lambdaTheoHypRe": lam_hyp.real,
        "lambdaTheoHypIm": lam_hyp.imag,
        "lambdaDiscHypRe": hyp["lambdaDisc"].real,
        "lambdaDiscHypIm": hyp["lambdaDisc"].imag,
        "lambdaRelErrHyp": hyp["lambdaRelErr"],
        "absResHyp": hyp["absRes"],
        "relResHyp": hyp["relRes"],
        "discDiffDlpAdlp": dlp_adlp_diff,
    }

    print(
        f"kappa={kappa:g} ell={ell} m={m} ppwl={mesh['ppwl']:.5g} ndofP2={space.global_dof_count} "
        f"slpErr={row['lambdaRelErrSlpReal']:.3e} "
        f"dlpErr={row['lambdaRelErrDlp']:.3e} "
        f"adlpErr={row['lambdaRelErrAdlp']:.3e} "
        f"hypErr={row['lambdaRelErrHyp']:.3e}",
        flush=True,
    )
    return row


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Check the spherical-harmonic eigenvalue relations for Helmholtz "
            "boundary operators assembled with P2 basis functions in bempp-cl-wp2."
        )
    )
    parser.add_argument(
        "--repo",
        default="/workspace/bempp-cl-wp2",
        help="Path to the editable bempp-cl checkout mounted inside Docker.",
    )
    parser.add_argument(
        "--csv",
        default="/workspace/bempp-cl-wp2/tools/p2_dev/results/p2_helmholtz_modal_eigs.csv",
    )
    parser.add_argument("--kappas", default="4")
    parser.add_argument("--ells", default="0,1,2")
    parser.add_argument("--ms", default="0")
    parser.add_argument("--ppwl-target", type=float, default=8.0)
    parser.add_argument("--radius", type=float, default=1.0)
    parser.add_argument("--mesh-mode", choices=("gmsh-h", "regular"), default="gmsh-h")
    parser.add_argument("--regular-level", type=int, default=2)
    parser.add_argument("--assembler", choices=("dense", "fmm"), default="dense")
    parser.add_argument("--quadrature-order", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    kappas = parse_csv_list(args.kappas, float)
    ells = parse_csv_list(args.ells, int)
    ms = parse_csv_list(args.ms, int)
    if not kappas:
        raise SystemExit("No kappas were provided.")
    if not ells:
        raise SystemExit("No ell values were provided.")
    if not ms:
        raise SystemExit("No m values were provided.")
    for ell in ells:
        for m in ms:
            if abs(m) > ell:
                raise SystemExit(f"Invalid spherical-harmonic mode: need |m| <= ell, got ell={ell}, m={m}.")
    if args.ppwl_target <= 0.0:
        raise SystemExit("--ppwl-target must be positive.")
    if args.radius <= 0.0:
        raise SystemExit("--radius must be positive.")
    if not (1 <= args.quadrature_order <= 20):
        raise SystemExit("--quadrature-order must be between 1 and 20.")

    if args.dry_run:
        print(
            "planned "
            f"kappas={','.join(str(v) for v in kappas)} "
            f"ells={','.join(str(v) for v in ells)} "
            f"ms={','.join(str(v) for v in ms)} "
            f"ppwlTarget={args.ppwl_target:g} "
            f"assembler={args.assembler} meshMode={args.mesh_mode}",
            flush=True,
        )
        return

    bempp_api, helmholtz = import_bempp(args.repo)

    if args.mesh_mode == "gmsh-h" and bempp_api.GMSH_PATH is None:
        raise SystemExit("mesh-mode='gmsh-h' was requested, but Gmsh is not available in this environment.")

    if args.assembler == "fmm" and not bempp_api.check_for_fmm():
        raise SystemExit("assembler='fmm' was requested, but ExaFMM is not available in this environment.")

    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing CSV to {csv_path}", flush=True)

    with csv_path.open("w", newline="", buffering=1) as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_HEADER)
        writer.writeheader()
        for kappa in kappas:
            for ell in ells:
                for m in ms:
                    if abs(m) > ell:
                        continue
                    row = run_case(args, bempp_api, helmholtz, kappa, ell, m)
                    writer.writerow(row)
                    handle.flush()

    print(f"Wrote {csv_path}", flush=True)


if __name__ == "__main__":
    main()
