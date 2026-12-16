"""Tests for the scalar quartic triangle shapeset."""

import numpy as np

import bempp_cl.api
from bempp_cl.api import function_space
from bempp_cl.api.operators.boundary import sparse
from bempp_cl.api.space.shapesets import Shapeset


def test_p4_shapeset_is_nodal_and_forms_a_partition_of_unity():
    """The quartic basis interpolates its fifteen reference nodes exactly."""
    nodes = np.array(
        (
            (0.0, 0.0), (1.0, 0.0), (0.0, 1.0),
            (1.0 / 4.0, 0.0), (1.0 / 2.0, 0.0), (3.0 / 4.0, 0.0),
            (0.0, 3.0 / 4.0), (0.0, 1.0 / 2.0), (0.0, 1.0 / 4.0),
            (3.0 / 4.0, 1.0 / 4.0), (1.0 / 2.0, 1.0 / 2.0), (1.0 / 4.0, 3.0 / 4.0),
            (1.0 / 4.0, 1.0 / 4.0), (1.0 / 2.0, 1.0 / 4.0), (1.0 / 4.0, 1.0 / 2.0),
        )
    ).T
    shapeset = Shapeset("p4_discontinuous")
    values = shapeset.evaluate(nodes)[0]
    gradients = shapeset.gradient(nodes)[0]

    assert np.allclose(values, np.eye(15))
    assert np.allclose(values.sum(axis=0), 1.0)
    assert np.allclose(gradients.sum(axis=1), 0.0)


def test_p4_shapeset_gradients_match_finite_differences():
    """The optimized quartic gradient agrees with value differentiation."""
    points = np.array(((0.17, 0.31, 0.23), (0.21, 0.14, 0.53)))
    shapeset = Shapeset("p4_discontinuous")
    gradients = shapeset.gradient(points)[0]
    step = 1e-7

    for coordinate in range(2):
        offset = np.zeros_like(points)
        offset[coordinate] = step
        finite_difference = (
            shapeset.evaluate(points + offset)[0]
            - shapeset.evaluate(points - offset)[0]
        ) / (2.0 * step)
        assert np.allclose(gradients[coordinate], finite_difference, rtol=2e-6, atol=2e-7)


def test_p4_mass_matrix_is_full_rank_with_default_quadrature():
    """Assembly promotes unsafe default quadrature for quartic products."""
    grid = bempp_cl.api.shapes.regular_sphere(0)
    space = function_space(grid, "P", 4)
    parameters = bempp_cl.api.DefaultParameters()

    mass = np.asarray(
        sparse.identity(space, space, space, parameters=parameters)
        .weak_form()
        .to_dense()
    )

    assert np.linalg.matrix_rank(mass) == space.global_dof_count
    assert np.linalg.cond(mass) < 100.0
    # Assembly must not silently modify a parameter object owned by a caller.
    assert parameters.quadrature.regular == 4
    assert parameters.quadrature.singular == 4
