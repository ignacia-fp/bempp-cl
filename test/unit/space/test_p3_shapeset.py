"""Tests for the scalar cubic triangle shapeset."""

import numpy as np

from bempp_cl.api.space.shapesets import Shapeset


def test_p3_shapeset_is_nodal_and_forms_a_partition_of_unity():
    """The cubic basis interpolates its ten reference nodes exactly."""
    nodes = np.array(
        (
            (0.0, 0.0),
            (1.0, 0.0),
            (0.0, 1.0),
            (1.0 / 3.0, 0.0),
            (2.0 / 3.0, 0.0),
            (0.0, 2.0 / 3.0),
            (0.0, 1.0 / 3.0),
            (2.0 / 3.0, 1.0 / 3.0),
            (1.0 / 3.0, 2.0 / 3.0),
            (1.0 / 3.0, 1.0 / 3.0),
        )
    ).T
    shapeset = Shapeset("p3_discontinuous")
    values = shapeset.evaluate(nodes)[0]
    gradients = shapeset.gradient(nodes)[0]

    assert np.allclose(values, np.eye(10))
    assert np.allclose(values.sum(axis=0), 1.0)
    assert np.allclose(gradients.sum(axis=1), 0.0)


def test_p3_shapeset_gradients_match_finite_differences():
    """The optimized cubic gradient agrees with value differentiation."""
    points = np.array(((0.17, 0.31, 0.23), (0.21, 0.14, 0.53)))
    shapeset = Shapeset("p3_discontinuous")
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
