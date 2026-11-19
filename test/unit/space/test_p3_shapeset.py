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
