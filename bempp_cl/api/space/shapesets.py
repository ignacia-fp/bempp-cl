"""Definition of shapesets on the reference element."""

import numba as _numba
import numpy as _np


class Shapeset(object):
    """Definintion of a shapeset on a reference element."""

    def __init__(self, identifier):
        """Define a shapeset from its identifier."""
        data = _SHAPESETS[identifier]

        self._evaluate = data["evaluate"]
        self._gradient = data["gradient"]
        self._number_of_shape_functions = data["number_of_shape_functions"]
        self._identifier = data["identifier"]
        self._dimension = data["dimension"]

    @property
    def evaluate(self):
        """Evaluate the shapeset."""
        return self._evaluate

    @property
    def gradient(self):
        """Evaluate the gradient of the shapeset."""
        return self._gradient

    @property
    def number_of_shape_functions(self):
        """Return the number of shape functions."""
        return self._number_of_shape_functions

    @property
    def identifier(self):
        """Return identifier of this shapeset."""
        return self._identifier

    @property
    def dimension(self):
        """Return the dimension of the shapeset."""
        return self._dimension


@_numba.njit
def _p0_shapeset_evaluate(local_coordinates):
    """Evaluate P0 shapeset."""
    return _np.ones((1, 1, local_coordinates.shape[1]), dtype=local_coordinates.dtype)


@_numba.njit
def _p0_shapeset_gradient(local_coordinates):
    """Evaluate P0 gradient."""
    return _np.zeros((1, 2, 1, local_coordinates.shape[1]), dtype=local_coordinates.dtype)


@_numba.njit
def _p1_disc_shapeset_evaluate(local_coordinates):
    """Evaluate P1 discontinuous shapeset."""
    return _np.expand_dims(
        _np.vstack(
            (
                1 - local_coordinates[0, :] - local_coordinates[1, :],
                local_coordinates[0, :],
                local_coordinates[1, :],
            )
        ),
        0,
    )


@_numba.njit
def _p1_disc_shapeset_gradient(local_coordinates):
    """Evaluate P1 discontinuous shapeset gradient."""
    dtype = local_coordinates.dtype
    grad = _np.zeros((1, 2, 3, local_coordinates.shape[1]), dtype=dtype)
    grad[0, 0, :, :] = _np.vstack(
        (
            -_np.ones(local_coordinates.shape[1], dtype=dtype),
            _np.ones(local_coordinates.shape[1], dtype=dtype),
            _np.zeros(local_coordinates.shape[1], dtype=dtype),
        )
    )
    grad[0, 1, :, :] = _np.vstack(
        (
            -_np.ones(local_coordinates.shape[1], dtype=dtype),
            _np.zeros(local_coordinates.shape[1], dtype=dtype),
            _np.ones(local_coordinates.shape[1], dtype=dtype),
        )
    )
    return grad


@_numba.njit
def _p2_disc_shapeset_evaluate(local_coordinates):
    """Evaluate P2 discontinuous shapeset."""
    l1 = local_coordinates[0, :]
    l2 = local_coordinates[1, :]
    l0 = 1.0 - l1 - l2

    return _np.expand_dims(
        _np.vstack(
            (
                l0 * (2.0 * l0 - 1.0),
                l1 * (2.0 * l1 - 1.0),
                l2 * (2.0 * l2 - 1.0),
                4.0 * l0 * l1,
                4.0 * l2 * l0,
                4.0 * l1 * l2,
            )
        ),
        0,
    )


@_numba.njit
def _p2_disc_shapeset_gradient(local_coordinates):
    """Evaluate P2 discontinuous shapeset gradient."""
    dtype = local_coordinates.dtype
    x = local_coordinates[0, :]
    y = local_coordinates[1, :]
    npoints = local_coordinates.shape[1]

    grad = _np.zeros((1, 2, 6, npoints), dtype=dtype)

    grad[0, 0, 0, :] = 4.0 * x + 4.0 * y - 3.0
    grad[0, 1, 0, :] = 4.0 * x + 4.0 * y - 3.0

    grad[0, 0, 1, :] = 4.0 * x - 1.0
    grad[0, 1, 1, :] = 0.0

    grad[0, 0, 2, :] = 0.0
    grad[0, 1, 2, :] = 4.0 * y - 1.0

    grad[0, 0, 3, :] = 4.0 - 8.0 * x - 4.0 * y
    grad[0, 1, 3, :] = -4.0 * x

    grad[0, 0, 4, :] = -4.0 * y
    grad[0, 1, 4, :] = 4.0 - 4.0 * x - 8.0 * y

    grad[0, 0, 5, :] = 4.0 * y
    grad[0, 1, 5, :] = 4.0 * x

    return grad


# P3 nodal basis on the reference triangle. The rows are barycentric
# multi-indices (alpha_0, alpha_1, alpha_2), ordered as vertices, edge nodes,
# and then the interior node. This is the same entity ordering used by the
# continuous P3 local-to-global map in scalar_spaces.py.
_P3_MULTI_INDICES = _np.array(
    (
        (3, 0, 0),
        (0, 3, 0),
        (0, 0, 3),
        (2, 1, 0),
        (1, 2, 0),
        (1, 0, 2),
        (2, 0, 1),
        (0, 2, 1),
        (0, 1, 2),
        (1, 1, 1),
    ),
    dtype=_np.int64,
)


@_numba.njit
def _p3_disc_shapeset_evaluate(local_coordinates):
    """Evaluate the nodal cubic Lagrange shapeset on a triangle."""
    npoints = local_coordinates.shape[1]
    values = _np.empty((1, 10, npoints), dtype=local_coordinates.dtype)

    for point_index in range(npoints):
        lambdas = _np.empty(3, dtype=local_coordinates.dtype)
        lambdas[0] = 1.0 - local_coordinates[0, point_index] - local_coordinates[1, point_index]
        lambdas[1] = local_coordinates[0, point_index]
        lambdas[2] = local_coordinates[1, point_index]

        for basis_index in range(10):
            value = 1.0
            denominator = 1.0
            for coordinate in range(3):
                for offset in range(_P3_MULTI_INDICES[basis_index, coordinate]):
                    value *= 3.0 * lambdas[coordinate] - offset
                    denominator *= offset + 1.0
            values[0, basis_index, point_index] = value / denominator

    return values


@_numba.njit
def _p3_disc_shapeset_gradient(local_coordinates):
    """Evaluate reference gradients of the nodal cubic Lagrange shapeset."""
    npoints = local_coordinates.shape[1]
    gradients = _np.zeros((1, 2, 10, npoints), dtype=local_coordinates.dtype)

    for point_index in range(npoints):
        lambdas = _np.empty(3, dtype=local_coordinates.dtype)
        lambdas[0] = 1.0 - local_coordinates[0, point_index] - local_coordinates[1, point_index]
        lambdas[1] = local_coordinates[0, point_index]
        lambdas[2] = local_coordinates[1, point_index]

        for basis_index in range(10):
            factors = _np.empty(9, dtype=local_coordinates.dtype)
            dx = _np.empty(9, dtype=local_coordinates.dtype)
            dy = _np.empty(9, dtype=local_coordinates.dtype)
            factor_count = 0
            denominator = 1.0

            for coordinate in range(3):
                for offset in range(_P3_MULTI_INDICES[basis_index, coordinate]):
                    factors[factor_count] = 3.0 * lambdas[coordinate] - offset
                    if coordinate == 0:
                        dx[factor_count] = -3.0
                        dy[factor_count] = -3.0
                    elif coordinate == 1:
                        dx[factor_count] = 3.0
                        dy[factor_count] = 0.0
                    else:
                        dx[factor_count] = 0.0
                        dy[factor_count] = 3.0
                    denominator *= offset + 1.0
                    factor_count += 1

            for factor_index in range(factor_count):
                product = 1.0
                for other_index in range(factor_count):
                    if other_index != factor_index:
                        product *= factors[other_index]
                gradients[0, 0, basis_index, point_index] += dx[factor_index] * product / denominator
                gradients[0, 1, basis_index, point_index] += dy[factor_index] * product / denominator

    return gradients


# P4 nodal basis ordered as vertices, three nodes on each oriented edge, and
# the three interior nodes. This follows the same entity ordering as P3.
_P4_MULTI_INDICES = _np.array(
    (
        (4, 0, 0),
        (0, 4, 0),
        (0, 0, 4),
        (3, 1, 0),
        (2, 2, 0),
        (1, 3, 0),
        (1, 0, 3),
        (2, 0, 2),
        (3, 0, 1),
        (0, 3, 1),
        (0, 2, 2),
        (0, 1, 3),
        (2, 1, 1),
        (1, 2, 1),
        (1, 1, 2),
    ),
    dtype=_np.int64,
)


@_numba.njit
def _p4_disc_shapeset_evaluate(local_coordinates):
    """Evaluate the nodal quartic Lagrange shapeset on a triangle."""
    npoints = local_coordinates.shape[1]
    values = _np.empty((1, 15, npoints), dtype=local_coordinates.dtype)

    for point_index in range(npoints):
        lambdas = _np.empty(3, dtype=local_coordinates.dtype)
        lambdas[0] = 1.0 - local_coordinates[0, point_index] - local_coordinates[1, point_index]
        lambdas[1] = local_coordinates[0, point_index]
        lambdas[2] = local_coordinates[1, point_index]

        for basis_index in range(15):
            value = 1.0
            denominator = 1.0
            for coordinate in range(3):
                for offset in range(_P4_MULTI_INDICES[basis_index, coordinate]):
                    value *= 4.0 * lambdas[coordinate] - offset
                    denominator *= offset + 1.0
            values[0, basis_index, point_index] = value / denominator

    return values


@_numba.njit
def _p4_disc_shapeset_gradient(local_coordinates):
    """Evaluate reference gradients of the nodal quartic Lagrange shapeset."""
    npoints = local_coordinates.shape[1]
    gradients = _np.zeros((1, 2, 15, npoints), dtype=local_coordinates.dtype)

    for point_index in range(npoints):
        lambdas = _np.empty(3, dtype=local_coordinates.dtype)
        lambdas[0] = 1.0 - local_coordinates[0, point_index] - local_coordinates[1, point_index]
        lambdas[1] = local_coordinates[0, point_index]
        lambdas[2] = local_coordinates[1, point_index]

        for basis_index in range(15):
            factors = _np.empty(12, dtype=local_coordinates.dtype)
            dx = _np.empty(12, dtype=local_coordinates.dtype)
            dy = _np.empty(12, dtype=local_coordinates.dtype)
            factor_count = 0
            denominator = 1.0

            for coordinate in range(3):
                for offset in range(_P4_MULTI_INDICES[basis_index, coordinate]):
                    factors[factor_count] = 4.0 * lambdas[coordinate] - offset
                    if coordinate == 0:
                        dx[factor_count] = -4.0
                        dy[factor_count] = -4.0
                    elif coordinate == 1:
                        dx[factor_count] = 4.0
                        dy[factor_count] = 0.0
                    else:
                        dx[factor_count] = 0.0
                        dy[factor_count] = 4.0
                    denominator *= offset + 1.0
                    factor_count += 1

            for factor_index in range(factor_count):
                product = 1.0
                for other_index in range(factor_count):
                    if other_index != factor_index:
                        product *= factors[other_index]
                gradients[0, 0, basis_index, point_index] += dx[factor_index] * product / denominator
                gradients[0, 1, basis_index, point_index] += dy[factor_index] * product / denominator

    return gradients


@_numba.njit
def _rwg0_shapeset_evaluate(local_coordinates):
    """Evaluate RWG 0 shapeset."""
    dtype = local_coordinates.dtype
    vals = _np.zeros((2, 3, local_coordinates.shape[1]), dtype=dtype)
    vals[0, :, :] = _np.vstack((local_coordinates[0], local_coordinates[0] - 1, local_coordinates[0]))
    vals[1, :, :] = _np.vstack((local_coordinates[1] - 1, local_coordinates[1], local_coordinates[1]))
    return vals


@_numba.njit
def _rwg0_shapeset_gradient(local_coordinates):
    """Evaluate RWG 0 shapeset gradient."""
    dtype = local_coordinates.dtype
    npoints = local_coordinates.shape[1]
    grad = _np.zeros((2, 2, 3, npoints), dtype=_np.dtype)
    # Mixed derivates (derivative in direction j of
    # component i with i neq j) are zero.
    grad[0, 0, :, :] = _np.ones((3, npoints), dtype=dtype)
    grad[1, 1, :, :] = _np.ones((3, npoints), dtype=dtype)
    return grad


@_numba.njit
def _snc0_shapeset_gradient(local_coordinates):
    """Evaluate SNC 0 shapeset gradient."""
    dtype = local_coordinates.dtype
    temp = _np.eye(2, dtype=dtype)
    grad = _np.zeros((2, 2), dtype=dtype)
    grad[0] = -temp[1]
    grad[1] = temp[0]
    return grad


_SHAPESETS = {
    "p0_discontinuous": {
        "evaluate": _p0_shapeset_evaluate,
        "gradient": _p0_shapeset_gradient,
        "number_of_shape_functions": 1,
        "identifier": "p0_discontinuous",
        "dimension": 1,
    },
    "p1_discontinuous": {
        "evaluate": _p1_disc_shapeset_evaluate,
        "gradient": _p1_disc_shapeset_gradient,
        "number_of_shape_functions": 3,
        "identifier": "p1_discontinuous",
        "dimension": 1,
    },
    "p2_discontinuous": {
        "evaluate": _p2_disc_shapeset_evaluate,
        "gradient": _p2_disc_shapeset_gradient,
        "number_of_shape_functions": 6,
        "identifier": "p2_discontinuous",
        "dimension": 1,
    },
    "p3_discontinuous": {
        "evaluate": _p3_disc_shapeset_evaluate,
        "gradient": _p3_disc_shapeset_gradient,
        "number_of_shape_functions": 10,
        "identifier": "p3_discontinuous",
        "dimension": 1,
    },
    "p4_discontinuous": {
        "evaluate": _p4_disc_shapeset_evaluate,
        "gradient": _p4_disc_shapeset_gradient,
        "number_of_shape_functions": 15,
        "identifier": "p4_discontinuous",
        "dimension": 1,
    },
    "rwg0": {
        "evaluate": _rwg0_shapeset_evaluate,
        "gradient": _rwg0_shapeset_gradient,
        "number_of_shape_functions": 3,
        "identifier": "rwg0",
        "dimension": 2,
    },
    "snc0": {
        "evaluate": _rwg0_shapeset_evaluate,
        "gradient": _snc0_shapeset_gradient,
        "number_of_shape_functions": 3,
        "identifier": "snc0",
        "dimension": 2,
    },
}
