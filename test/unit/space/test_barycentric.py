# pylint: disable=redefined-outer-name
# pylint: disable=C0103

import numpy as _np
import pytest

pytestmark = pytest.mark.usefixtures("default_parameters", "helpers")


@pytest.mark.parametrize("space_info", [("RWG", 0), ("DP", 0), ("P", 1)])
def test_barycentric(space_info, helpers, precision):
    """Test barycentric space."""
    import bempp_cl.api
    import math

    grid = bempp_cl.api.shapes.regular_sphere(2)
    space = bempp_cl.api.function_space(grid, space_info[0], space_info[1])
    space_bary = space.barycentric_representation()

    # Define a function on this space

    rand = _np.random.RandomState(0)
    coeffs = rand.randn(space.global_dof_count)

    fun = bempp_cl.api.GridFunction(space, coefficients=coeffs)
    fun_bary = bempp_cl.api.GridFunction(space_bary, coefficients=coeffs)

    assert math.isclose(fun.l2_norm(), fun_bary.l2_norm(), rel_tol=helpers.default_tolerance(precision))


def _barycentric_coordinates(point, a, b, c):
    """Return barycentric coordinates of a point in a parent triangle."""
    mat = _np.column_stack((b - a, c - a))
    rhs = point - a
    alpha_beta, _, _, _ = _np.linalg.lstsq(mat, rhs, rcond=None)
    alpha = alpha_beta[0]
    beta = alpha_beta[1]
    return _np.array([1.0 - alpha - beta, alpha, beta], dtype=_np.float64)


def test_p1_barycentric_representation_matches_nodal_embedding(helpers, precision):
    """The P1 barycentric representation should match the exact nodal prolongation."""
    import bempp_cl.api

    grid = bempp_cl.api.shapes.regular_sphere(2)
    space = bempp_cl.api.function_space(grid, "P", 1)
    space_bary = space.barycentric_representation()

    transform = _np.asarray(space_bary.dof_transformation.toarray())

    parent_elem = int(space.support_elements[0])
    coarse_cols = space.local2global[parent_elem]
    bary_elems = 6 * parent_elem + _np.arange(6, dtype=int)

    row_indices = []
    for bary_elem in bary_elems:
        row_indices.extend(3 * bary_elem + _np.arange(3, dtype=int))
    row_indices = _np.asarray(row_indices, dtype=int)

    parent_vertices = space.grid.vertices[:, space.grid.elements[:, parent_elem]]
    a = parent_vertices[:, 0]
    b = parent_vertices[:, 1]
    c = parent_vertices[:, 2]

    expected_rows = []
    for bary_elem in bary_elems:
        child_vertices = space_bary.grid.vertices[:, space_bary.grid.elements[:, bary_elem]]
        for local_vertex in range(3):
            expected_rows.append(_barycentric_coordinates(child_vertices[:, local_vertex], a, b, c))
    expected_block = _np.asarray(expected_rows, dtype=_np.float64)

    actual_block = transform[_np.ix_(row_indices, coarse_cols)]
    assert _np.allclose(actual_block, expected_block, rtol=helpers.default_tolerance(precision), atol=1e-12)


def _evaluate_reference_p2_basis(points):
    """Evaluate the reference P2 basis at a list of reference-triangle points."""
    x = points[:, 0]
    y = points[:, 1]
    l0 = 1.0 - x - y
    l1 = x
    l2 = y
    return _np.column_stack(
        (
            l0 * (2.0 * l0 - 1.0),
            l1 * (2.0 * l1 - 1.0),
            l2 * (2.0 * l2 - 1.0),
            4.0 * l0 * l1,
            4.0 * l2 * l0,
            4.0 * l1 * l2,
        )
    )


def test_p2_barycentric_representation_matches_nodal_embedding(helpers, precision):
    """The P2 barycentric representation should match the exact nodal prolongation."""
    import bempp_cl.api

    grid = bempp_cl.api.shapes.regular_sphere(2)
    space = bempp_cl.api.function_space(grid, "P", 2)
    space_bary = space.barycentric_representation()

    transform = _np.asarray(space_bary.dof_transformation.toarray())

    parent_elem = int(space.support_elements[0])
    coarse_cols = space.local2global[parent_elem]
    bary_elems = 6 * parent_elem + _np.arange(6, dtype=int)

    row_indices = []
    expected_rows = []

    v0 = _np.array([0.0, 0.0])
    v1 = _np.array([1.0, 0.0])
    v2 = _np.array([0.0, 1.0])
    m01 = _np.array([0.5, 0.0])
    m20 = _np.array([0.0, 0.5])
    m12 = _np.array([0.5, 0.5])
    bary = _np.array([1.0 / 3.0, 1.0 / 3.0])
    bary_triangles = [
        (v0, m01, bary),
        (v1, bary, m01),
        (v1, m12, bary),
        (v2, bary, m12),
        (v2, m20, bary),
        (v0, bary, m20),
    ]

    for local_bary_elem, _ in enumerate(bary_elems):
        row_indices.extend(6 * bary_elems[local_bary_elem] + _np.arange(6, dtype=int))
        a, b, c = bary_triangles[local_bary_elem]
        nodes = _np.vstack(
            (
                a,
                b,
                c,
                0.5 * (a + b),
                0.5 * (c + a),
                0.5 * (b + c),
            )
        )
        expected_rows.extend(_evaluate_reference_p2_basis(nodes))

    expected_block = _np.asarray(expected_rows, dtype=_np.float64)
    actual_block = transform[_np.ix_(_np.asarray(row_indices, dtype=int), coarse_cols)]
    assert _np.allclose(actual_block, expected_block, rtol=helpers.default_tolerance(precision), atol=1e-12)
