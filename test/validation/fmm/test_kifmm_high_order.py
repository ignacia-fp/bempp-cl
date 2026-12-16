"""Dense/KiFMM validation for high-order mixed scalar formulations."""

import numpy as np
import pytest
from scipy.sparse.linalg import splu

import bempp_cl.api


def _relative_error(actual, expected):
    return np.linalg.norm(actual - expected) / np.linalg.norm(expected)


def _operators(dp0, companion, kappa, assembler, parameters):
    helmholtz = bempp_cl.api.operators.boundary.helmholtz
    return (
        helmholtz.adjoint_double_layer(
            dp0, dp0, dp0, kappa, assembler=assembler, parameters=parameters
        ).weak_form(),
        helmholtz.single_layer(
            dp0,
            companion,
            companion,
            1j * kappa,
            assembler=assembler,
            parameters=parameters,
        ).weak_form(),
        helmholtz.hypersingular(
            companion,
            companion,
            companion,
            kappa,
            assembler=assembler,
            parameters=parameters,
        ).weak_form(),
    )


def _formulation_action(values, mass_dp0, mass_solver, mixed_mass, operators):
    kp, sik, hyp = operators
    regularized = mass_solver.solve(sik @ values)
    regularized = hyp @ regularized
    regularized = mass_solver.solve(regularized)
    return 1j * (0.5 * (mass_dp0 @ values) - kp @ values) + mixed_mass @ regularized


@pytest.mark.parametrize("order", [2, 3, 4])
def test_dp0_high_order_regularized_neumann_kifmm_matches_dense(order):
    """KiFMM should preserve the DP0-Pq formulation for q=2,3,4."""
    if not bempp_cl.api.check_for_fmm("kifmm"):
        pytest.skip("A compatible KiFMM library is not available.")

    grid = bempp_cl.api.shapes.regular_sphere(1)
    dp0 = bempp_cl.api.function_space(grid, "DP", 0, scatter=False)
    companion = bempp_cl.api.function_space(grid, "P", order, scatter=False)
    parameters = bempp_cl.api.DefaultParameters()
    parameters.fmm.backend = "kifmm"
    parameters.quadrature.regular = 8
    parameters.quadrature.singular = 8

    sparse = bempp_cl.api.operators.boundary.sparse
    mass_dp0 = sparse.identity(
        dp0, dp0, dp0, parameters=parameters
    ).weak_form().to_sparse().tocsc()
    mass = sparse.identity(
        companion, companion, companion, parameters=parameters
    ).weak_form().to_sparse().tocsc().astype(np.complex128)
    mixed_mass = sparse.identity(
        companion, companion, dp0, parameters=parameters
    ).weak_form().to_sparse().tocsr().astype(np.complex128)
    mass_solver = splu(mass)

    dense = _operators(dp0, companion, 4.0, "dense", parameters)
    kifmm = _operators(dp0, companion, 4.0, "fmm", parameters)
    rng = np.random.default_rng(20261216)
    dp0_values = rng.standard_normal(dp0.global_dof_count) + 1j * rng.standard_normal(
        dp0.global_dof_count
    )
    companion_values = rng.standard_normal(
        companion.global_dof_count
    ) + 1j * rng.standard_normal(companion.global_dof_count)

    np.testing.assert_allclose(kifmm[0] @ dp0_values, dense[0] @ dp0_values, rtol=5e-7)
    np.testing.assert_allclose(kifmm[1] @ dp0_values, dense[1] @ dp0_values, rtol=5e-7)
    np.testing.assert_allclose(
        kifmm[2] @ companion_values, dense[2] @ companion_values, rtol=5e-7
    )
    np.testing.assert_allclose(
        _formulation_action(dp0_values, mass_dp0, mass_solver, mixed_mass, kifmm),
        _formulation_action(dp0_values, mass_dp0, mass_solver, mixed_mass, dense),
        rtol=5e-7,
    )
    bempp_cl.api.clear_fmm_cache()
