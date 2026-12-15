"""Modal sphere checks for the cubic and quartic scalar spaces.

These tests use a spherical harmonic on the unit sphere as a manufactured
eigenfunction.  They deliberately assemble one formulation at a time so the
test remains small while exercising the P3/P4 Helmholtz kernels.
"""

import math

import numpy as np
import pytest

import bempp_cl.api
from bempp_cl.api import function_space
from bempp_cl.api.operators.boundary import helmholtz, sparse


special = pytest.importorskip("scipy.special")

KAPPA = 4.0
ELL = 2
MODE = 0


def _hankel1(ell, value):
    return special.spherical_jn(ell, value) + 1j * special.spherical_yn(ell, value)


def _hankel1_prime(ell, value):
    return special.spherical_jn(ell, value, derivative=True) + 1j * special.spherical_yn(
        ell, value, derivative=True
    )


def _spherical_harmonic(points):
    radius = np.linalg.norm(points, axis=0)
    theta = np.arccos(np.clip(points[2, :] / radius, -1.0, 1.0))
    phi = np.mod(np.arctan2(points[1, :], points[0, :]), 2.0 * math.pi)
    normalization = math.sqrt((2 * ELL + 1) / (4 * math.pi))
    return normalization * special.lpmv(MODE, ELL, np.cos(theta)) * np.exp(1j * MODE * phi)


def _mode_grid_function(space):
    parameters = bempp_cl.api.DefaultParameters()
    parameters.quadrature.regular = 20

    @bempp_cl.api.complex_callable(jit=False)
    def mode_fun(x, normal, domain_index, result):
        result[0] = _spherical_harmonic(np.asarray(x, dtype=float).reshape(3, 1))[0]

    return bempp_cl.api.GridFunction(space, fun=mode_fun, parameters=parameters)


def _theoretical_eigenvalues():
    z = KAPPA
    slp = 1j * KAPPA * special.spherical_jn(ELL, z) * _hankel1(ELL, z)
    adjoint_double = 0.5 + 1j * KAPPA**2 * special.spherical_jn(ELL, z) * _hankel1_prime(ELL, z)
    half_minus_kp = 0.5 - adjoint_double
    hypersingular = -1j * KAPPA**3 * special.spherical_jn(ELL, z, derivative=True) * _hankel1_prime(ELL, z)
    sik = special.ive(ELL + 0.5, z) * special.kve(ELL + 0.5, z)
    return {
        "Sik": sik,
        "HalfMinusKp": half_minus_kp,
        "Hyp": hypersingular,
        "Breg": 1j * half_minus_kp + hypersingular * sik,
        "Slp": slp,
    }


def _modal_metrics(matrix, coefficients, weak_target, eigenvalue):
    action = matrix @ coefficients
    fitted = np.vdot(weak_target, action) / np.vdot(weak_target, weak_target)
    residual = np.linalg.norm(action - eigenvalue * weak_target) / np.linalg.norm(eigenvalue * weak_target)
    return fitted, residual


@pytest.mark.parametrize("degree", [3, 4])
def test_p34_modal_helmholtz_operators_are_finite_on_refined_sphere(degree):
    """P3/P4 modal actions are finite for S_ik, 1/2-K', H, and Breg."""
    # Keep this as a compact regression check. Convergence over refined grids
    # belongs to the external validation script, not the unit-test suite.
    grid = bempp_cl.api.shapes.regular_sphere(0)
    space = function_space(grid, "P", degree)
    parameters = bempp_cl.api.DefaultParameters()
    # Deliberately retain the unsafe historical defaults. The assembler must
    # promote these to degree 6 for P3 and degree 8 for P4.
    parameters.quadrature.regular = 4
    parameters.quadrature.singular = 4

    mode = _mode_grid_function(space)
    coefficients = np.asarray(mode.coefficients).reshape(-1)
    weak_target = np.asarray(mode.projections(space)).reshape(-1)
    # Some dense backends expose NumPy matrix subclasses. Convert them to
    # ndarrays so compositions retain vector, rather than row-matrix, actions.
    mass = np.asarray(sparse.identity(space, space, space, parameters=parameters).weak_form().to_dense())
    sik = np.asarray(
        helmholtz.single_layer(space, space, space, 1j * KAPPA, assembler="dense", parameters=parameters)
        .weak_form()
        .to_dense()
    )
    hmkp = 0.5 * mass - np.asarray(
        helmholtz.adjoint_double_layer(space, space, space, KAPPA, assembler="dense", parameters=parameters)
        .weak_form()
        .to_dense()
    )
    hyp = np.asarray(
        helmholtz.hypersingular(space, space, space, KAPPA, assembler="dense", parameters=parameters)
        .weak_form()
        .to_dense()
    )
    breg = 1j * hmkp + hyp @ np.linalg.solve(mass, sik)

    eigenvalues = _theoretical_eigenvalues()
    matrices = {"Sik": sik, "HalfMinusKp": hmkp, "Hyp": hyp, "Breg": breg}
    for name, matrix in matrices.items():
        fitted, residual = _modal_metrics(matrix, coefficients, weak_target, eigenvalues[name])
        assert np.isfinite(fitted)
        assert np.isfinite(residual)
        # The octahedral sphere is intentionally coarse; this only catches a
        # broken operator action, not a particular convergence rate.
        assert residual < 2.0, (degree, name, fitted, eigenvalues[name], residual)
