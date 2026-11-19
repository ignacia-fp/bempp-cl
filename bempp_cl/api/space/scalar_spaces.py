"""Definition of scalar function spaces."""

from bempp_cl.helpers import timeit as _timeit

import numpy as _np
import numba as _numba
from bempp_cl.api import log


@_timeit
def p0_discontinuous_function_space(
    grid,
    support_elements=None,
    segments=None,
    swapped_normals=None,
    include_boundary_dofs=None,
    truncate_at_segment_edge=None,
):
    """Define a space of piecewise constant functions."""
    from .space import SpaceBuilder, _process_segments

    if include_boundary_dofs is not None:
        log("Setting include_boundary_dofs has no effect on this space type.", "warning")
    if truncate_at_segment_edge is not None:
        log(
            "Setting truncate_at_segment_edge has no effect on this space type.",
            "warning",
        )

    support, normal_multipliers = _process_segments(grid, support_elements, segments, swapped_normals)

    elements_in_support = _np.flatnonzero(support)
    support_size = len(elements_in_support)

    local2global = _np.zeros((grid.number_of_elements, 1), dtype="uint32")
    local2global[support] = _np.expand_dims(_np.arange(support_size, dtype="uint32"), 1)

    local_multipliers = _np.zeros((grid.number_of_elements, 1), dtype="float64")
    local_multipliers[support] = 1

    collocation_points = _np.array([[1.0 / 3], [1.0 / 3]])

    return (
        SpaceBuilder(grid)
        .set_codomain_dimension(1)
        .set_support(support)
        .set_normal_multipliers(normal_multipliers)
        .set_order(0)
        .set_is_localised(True)
        .set_shapeset("p0_discontinuous")
        .set_identifier("p0_discontinuous")
        .set_local2global(local2global)
        .set_local_multipliers(local_multipliers)
        .set_collocation_points(collocation_points)
        .set_barycentric_representation(p0_barycentric_discontinuous_function_space)
        .set_numba_surface_gradient(_numba_p0_surface_gradient)
        .build()
    )


@_timeit
def p0_barycentric_discontinuous_function_space(coarse_space):
    """Define a space of piecewise constant functions over a barycentric grid."""
    from .space import SpaceBuilder
    from scipy.sparse import coo_matrix

    number_of_support_elements = coarse_space.number_of_support_elements
    bary_grid_number_of_elements = 6 * coarse_space.grid.number_of_elements

    bary_support_elements = 6 * _np.repeat(coarse_space.support_elements, 6) + _np.tile(
        _np.arange(6), number_of_support_elements
    )

    bary_support_size = len(bary_support_elements)

    support = _np.zeros(6 * coarse_space.grid.number_of_elements, dtype=_np.bool_)
    support[bary_support_elements] = True

    normal_multipliers = _np.repeat(coarse_space.normal_multipliers, 6)

    coarse_dofs = _np.repeat(_np.arange(number_of_support_elements, dtype=_np.uint32), 6)
    bary_dofs = _np.arange(6 * number_of_support_elements, dtype=_np.uint32)
    values = _np.ones(6 * number_of_support_elements, dtype=_np.float64)

    local2global = _np.zeros((bary_grid_number_of_elements, 1), dtype="uint32")
    local_multipliers = _np.zeros((bary_grid_number_of_elements, 1), dtype="uint32")

    local2global[support] = _np.arange(bary_support_size).reshape(bary_support_size, 1)

    local_multipliers[support] = 1

    transform = coo_matrix(
        (values, (bary_dofs, coarse_dofs)),
        shape=(bary_support_size, number_of_support_elements),
        dtype=_np.float64,
    ).tocsr()

    dof_transformation = transform @ coarse_space.map_to_localised_space

    collocation_points = _np.array([[1.0 / 3], [1.0 / 3]])

    return (
        SpaceBuilder(coarse_space.grid.barycentric_refinement)
        .set_codomain_dimension(1)
        .set_support(support)
        .set_normal_multipliers(normal_multipliers)
        .set_order(0)
        .set_is_localised(True)
        .set_is_barycentric(True)
        .set_shapeset("p0_discontinuous")
        .set_identifier("p0_discontinuous")
        .set_local2global(local2global)
        .set_local_multipliers(local_multipliers)
        .set_collocation_points(collocation_points)
        .set_dof_transformation(dof_transformation)
        .set_numba_surface_gradient(_numba_p0_surface_gradient)
        .build()
    )


@_timeit
def p1_discontinuous_function_space(
    grid,
    support_elements=None,
    segments=None,
    swapped_normals=None,
    include_boundary_dofs=None,
    truncate_at_segment_edge=None,
):
    """Define a discontinuous space of piecewise linear functions."""
    from .space import SpaceBuilder, _process_segments

    if include_boundary_dofs is not None:
        log("Setting include_boundary_dofs has no effect on this space type.", "warning")
    if truncate_at_segment_edge is not None:
        log(
            "Setting truncate_at_segment_edge has no effect on this space type.",
            "warning",
        )

    support, normal_multipliers = _process_segments(grid, support_elements, segments, swapped_normals)

    elements_in_support = _np.flatnonzero(support)
    support_size = len(elements_in_support)

    local2global = _np.zeros((grid.number_of_elements, 3), dtype="uint32")
    local2global[support] = _np.arange(3 * support_size).reshape(support_size, 3)

    local_multipliers = _np.zeros((grid.number_of_elements, 3), dtype="float64")
    local_multipliers[support] = 1

    return (
        SpaceBuilder(grid)
        .set_codomain_dimension(1)
        .set_support(support)
        .set_normal_multipliers(normal_multipliers)
        .set_order(1)
        .set_is_localised(True)
        .set_shapeset("p1_discontinuous")
        .set_identifier("p1_discontinuous")
        .set_local2global(local2global)
        .set_local_multipliers(local_multipliers)
        .set_numba_surface_gradient(_numba_p1_surface_gradient)
        .build()
    )


@_timeit
def p1_continuous_function_space(
    grid,
    support_elements=None,
    segments=None,
    swapped_normals=None,
    include_boundary_dofs=False,
    truncate_at_segment_edge=True,
):
    """Define a space of continuous piecewise linear functions."""
    from .space import SpaceBuilder, _process_segments

    support, normal_multipliers = _process_segments(grid, support_elements, segments, swapped_normals)

    # Create list of vertex neighbors. Needed for dofmap computation

    # vertex_neighbors = [[] for _ in range(grid.number_of_vertices)]
    # for index in range(grid.number_of_elements):
    # for vertex in grid.elements[:, index]:
    # vertex_neighbors[vertex].append(index)
    # vertex_neighbors1, index_ptr1 = serialise_list_of_lists(vertex_neighbors)

    vertex_neighbors, index_ptr = grid.vertex_neighbors

    local2global, local_multipliers, support = _compute_p1_dof_map(
        grid.data(),
        support,
        include_boundary_dofs,
        truncate_at_segment_edge,
        vertex_neighbors,
        index_ptr,
    )

    return (
        SpaceBuilder(grid)
        .set_codomain_dimension(1)
        .set_support(support)
        .set_normal_multipliers(normal_multipliers)
        .set_order(1)
        .set_is_localised(False)
        .set_shapeset("p1_discontinuous")
        .set_identifier("p1_continuous")
        .set_local2global(local2global)
        .set_local_multipliers(local_multipliers)
        .set_barycentric_representation(p1_barycentric_continuous_function_space)
        .set_numba_surface_gradient(_numba_p1_surface_gradient)
        .build()
    )


@_timeit
def p2_discontinuous_function_space(
    grid,
    support_elements=None,
    segments=None,
    swapped_normals=None,
    include_boundary_dofs=None,
    truncate_at_segment_edge=None,
):
    """Define a discontinuous space of piecewise quadratic functions."""
    from .space import SpaceBuilder, _process_segments

    if include_boundary_dofs is not None:
        log("Setting include_boundary_dofs has no effect on this space type.", "warning")
    if truncate_at_segment_edge is not None:
        log(
            "Setting truncate_at_segment_edge has no effect on this space type.",
            "warning",
        )

    support, normal_multipliers = _process_segments(grid, support_elements, segments, swapped_normals)

    elements_in_support = _np.flatnonzero(support)
    support_size = len(elements_in_support)

    local2global = _np.zeros((grid.number_of_elements, 6), dtype="uint32")
    local2global[support] = _np.arange(6 * support_size).reshape(support_size, 6)

    local_multipliers = _np.zeros((grid.number_of_elements, 6), dtype="float64")
    local_multipliers[support] = 1

    return (
        SpaceBuilder(grid)
        .set_codomain_dimension(1)
        .set_support(support)
        .set_normal_multipliers(normal_multipliers)
        .set_order(2)
        .set_is_localised(True)
        .set_shapeset("p2_discontinuous")
        .set_identifier("p2_discontinuous")
        .set_local2global(local2global)
        .set_local_multipliers(local_multipliers)
        .set_numba_surface_gradient(_numba_p2_surface_gradient)
        .build()
    )


@_timeit
def p3_discontinuous_function_space(
    grid,
    support_elements=None,
    segments=None,
    swapped_normals=None,
    include_boundary_dofs=None,
    truncate_at_segment_edge=None,
):
    """Define a discontinuous space of piecewise cubic functions."""
    from .space import SpaceBuilder, _process_segments

    if include_boundary_dofs is not None:
        log("Setting include_boundary_dofs has no effect on this space type.", "warning")
    if truncate_at_segment_edge is not None:
        log(
            "Setting truncate_at_segment_edge has no effect on this space type.",
            "warning",
        )

    support, normal_multipliers = _process_segments(grid, support_elements, segments, swapped_normals)
    support_size = int(_np.count_nonzero(support))

    local2global = _np.zeros((grid.number_of_elements, 10), dtype="uint32")
    local2global[support] = _np.arange(10 * support_size).reshape(support_size, 10)

    local_multipliers = _np.zeros((grid.number_of_elements, 10), dtype="float64")
    local_multipliers[support] = 1

    return (
        SpaceBuilder(grid)
        .set_codomain_dimension(1)
        .set_support(support)
        .set_normal_multipliers(normal_multipliers)
        .set_order(3)
        .set_is_localised(True)
        .set_shapeset("p3_discontinuous")
        .set_identifier("p3_discontinuous")
        .set_local2global(local2global)
        .set_local_multipliers(local_multipliers)
        .set_numba_surface_gradient(_numba_p3_surface_gradient)
        .build()
    )


@_timeit
def p4_discontinuous_function_space(
    grid,
    support_elements=None,
    segments=None,
    swapped_normals=None,
    include_boundary_dofs=None,
    truncate_at_segment_edge=None,
):
    """Define a discontinuous space of piecewise quartic functions."""
    from .space import SpaceBuilder, _process_segments

    if include_boundary_dofs is not None:
        log("Setting include_boundary_dofs has no effect on this space type.", "warning")
    if truncate_at_segment_edge is not None:
        log("Setting truncate_at_segment_edge has no effect on this space type.", "warning")

    support, normal_multipliers = _process_segments(grid, support_elements, segments, swapped_normals)
    support_size = int(_np.count_nonzero(support))
    local2global = _np.zeros((grid.number_of_elements, 15), dtype="uint32")
    local2global[support] = _np.arange(15 * support_size).reshape(support_size, 15)
    local_multipliers = _np.zeros((grid.number_of_elements, 15), dtype="float64")
    local_multipliers[support] = 1

    return (
        SpaceBuilder(grid)
        .set_codomain_dimension(1)
        .set_support(support)
        .set_normal_multipliers(normal_multipliers)
        .set_order(4)
        .set_is_localised(True)
        .set_shapeset("p4_discontinuous")
        .set_identifier("p4_discontinuous")
        .set_local2global(local2global)
        .set_local_multipliers(local_multipliers)
        .set_numba_surface_gradient(_numba_p4_surface_gradient)
        .build()
    )


@_timeit
def p2_continuous_function_space(
    grid,
    support_elements=None,
    segments=None,
    swapped_normals=None,
    include_boundary_dofs=False,
    truncate_at_segment_edge=True,
):
    """Define a space of continuous piecewise quadratic functions."""
    from .space import SpaceBuilder, _process_segments
    from bempp_cl.api.utils.helpers import serialise_list_of_lists

    support, normal_multipliers = _process_segments(grid, support_elements, segments, swapped_normals)

    vertex_neighbors, vertex_index_ptr = grid.vertex_neighbors
    edge_neighbors, edge_index_ptr = serialise_list_of_lists(grid.edge_neighbors)

    local2global, local_multipliers, support = _compute_p2_dof_map(
        grid.data(),
        support,
        include_boundary_dofs,
        truncate_at_segment_edge,
        vertex_neighbors,
        vertex_index_ptr,
        edge_neighbors,
        edge_index_ptr,
    )

    return (
        SpaceBuilder(grid)
        .set_codomain_dimension(1)
        .set_support(support)
        .set_normal_multipliers(normal_multipliers)
        .set_order(2)
        .set_is_localised(False)
        .set_shapeset("p2_discontinuous")
        .set_identifier("p2_continuous")
        .set_local2global(local2global)
        .set_local_multipliers(local_multipliers)
        .set_barycentric_representation(p2_barycentric_continuous_function_space)
        .set_numba_surface_gradient(_numba_p2_surface_gradient)
        .build()
    )


@_timeit
def p3_continuous_function_space(
    grid,
    support_elements=None,
    segments=None,
    swapped_normals=None,
    include_boundary_dofs=False,
    truncate_at_segment_edge=True,
):
    """Define a space of continuous piecewise cubic functions.

    Cubic Lagrange elements have one degree of freedom at each vertex, two
    oriented degrees of freedom on each edge, and one degree of freedom in
    each triangle interior. The local ordering matches ``p3_discontinuous``.
    """
    from .space import SpaceBuilder, _process_segments

    support, normal_multipliers = _process_segments(grid, support_elements, segments, swapped_normals)
    local2global, local_multipliers, support = _compute_p3_dof_map(
        grid,
        support,
        include_boundary_dofs,
        truncate_at_segment_edge,
    )

    return (
        SpaceBuilder(grid)
        .set_codomain_dimension(1)
        .set_support(support)
        .set_normal_multipliers(normal_multipliers)
        .set_order(3)
        .set_is_localised(False)
        .set_shapeset("p3_discontinuous")
        .set_identifier("p3_continuous")
        .set_local2global(local2global)
        .set_local_multipliers(local_multipliers)
        .set_barycentric_representation(p3_barycentric_continuous_function_space)
        .set_numba_surface_gradient(_numba_p3_surface_gradient)
        .build()
    )


def _compute_p3_dof_map(grid, support, include_boundary_dofs, truncate_at_segment_edge):
    """Construct the continuous cubic local-to-global map.

    P3 edge nodes are oriented by the globally sorted edge endpoints, so the
    same physical node gets one global index on both adjacent triangles.
    """
    del truncate_at_segment_edge  # The supported element set defines the trace space.

    number_of_elements = grid.number_of_elements
    number_of_vertices = grid.number_of_vertices
    number_of_edges = grid.number_of_edges
    elements = grid.elements

    local2global_raw = -_np.ones((number_of_elements, 10), dtype=_np.int64)
    vertex_used = _np.zeros(number_of_vertices, dtype=_np.bool_)
    edge_used = _np.zeros(number_of_edges, dtype=_np.bool_)
    face_used = _np.zeros(number_of_elements, dtype=_np.bool_)

    # In a full closed surface every vertex and edge of a supported face is
    # interior. For a segment, keep boundary trace DOFs only when requested.
    for element_index in _np.flatnonzero(support):
        for local_vertex in range(3):
            vertex = elements[local_vertex, element_index]
            if include_boundary_dofs or not grid.vertex_on_boundary[vertex]:
                local2global_raw[element_index, local_vertex] = vertex
                vertex_used[vertex] = True

        for local_edge in range(3):
            edge = grid.element_edges[local_edge, element_index]
            if include_boundary_dofs or not grid.edge_on_boundary[edge]:
                edge_used[edge] = True
                start_local, end_local = ((0, 1), (2, 0), (1, 2))[local_edge]
                start_vertex = elements[start_local, element_index]
                end_vertex = elements[end_local, element_index]
                # The local edge basis is ordered from start_local to end_local.
                # Global edges are stored with ascending vertex indices.
                if start_vertex < end_vertex:
                    local2global_raw[element_index, 3 + 2 * local_edge] = number_of_vertices + 2 * edge
                    local2global_raw[element_index, 4 + 2 * local_edge] = number_of_vertices + 2 * edge + 1
                else:
                    local2global_raw[element_index, 3 + 2 * local_edge] = number_of_vertices + 2 * edge + 1
                    local2global_raw[element_index, 4 + 2 * local_edge] = number_of_vertices + 2 * edge

        # The face node belongs to the element and is always available on a
        # supported element, including an open segment.
        face_used[element_index] = True
        local2global_raw[element_index, 9] = number_of_vertices + 2 * number_of_edges + element_index

    vertex_dofs = _np.flatnonzero(vertex_used)
    edge_dofs = _np.flatnonzero(edge_used)
    face_dofs = _np.flatnonzero(face_used)
    raw_to_global = -_np.ones(number_of_vertices + 2 * number_of_edges + number_of_elements, dtype=_np.int64)
    raw_to_global[vertex_dofs] = _np.arange(len(vertex_dofs), dtype=_np.int64)
    edge_offset = len(vertex_dofs)
    raw_to_global[number_of_vertices + 2 * edge_dofs] = edge_offset + 2 * _np.arange(len(edge_dofs), dtype=_np.int64)
    raw_to_global[number_of_vertices + 2 * edge_dofs + 1] = edge_offset + 2 * _np.arange(len(edge_dofs), dtype=_np.int64) + 1
    face_offset = edge_offset + 2 * len(edge_dofs)
    raw_to_global[number_of_vertices + 2 * number_of_edges + face_dofs] = face_offset + _np.arange(
        len(face_dofs), dtype=_np.int64
    )

    support_final = _np.zeros(number_of_elements, dtype=_np.bool_)
    local2global = _np.zeros((number_of_elements, 10), dtype=_np.uint32)
    local_multipliers = _np.zeros((number_of_elements, 10), dtype=_np.float64)
    for element_index in _np.flatnonzero(support):
        used = local2global_raw[element_index] >= 0
        if not _np.any(used):
            continue
        support_final[element_index] = True
        mapped = raw_to_global[local2global_raw[element_index, used]]
        local2global[element_index, used] = mapped.astype(_np.uint32)
        local_multipliers[element_index, used] = 1.0
        # Unused trace nodes must point to a valid local DOF but carry zero
        # multiplier so they do not enter assembly.
        local2global[element_index, ~used] = mapped.max()

    return local2global, local_multipliers, support_final


@_timeit
def p4_continuous_function_space(
    grid,
    support_elements=None,
    segments=None,
    swapped_normals=None,
    include_boundary_dofs=False,
    truncate_at_segment_edge=True,
):
    """Define a space of continuous piecewise quartic functions."""
    from .space import SpaceBuilder, _process_segments

    support, normal_multipliers = _process_segments(grid, support_elements, segments, swapped_normals)
    local2global, local_multipliers, support = _compute_p4_dof_map(
        grid, support, include_boundary_dofs, truncate_at_segment_edge
    )
    return (
        SpaceBuilder(grid)
        .set_codomain_dimension(1)
        .set_support(support)
        .set_normal_multipliers(normal_multipliers)
        .set_order(4)
        .set_is_localised(False)
        .set_shapeset("p4_discontinuous")
        .set_identifier("p4_continuous")
        .set_local2global(local2global)
        .set_local_multipliers(local_multipliers)
        .set_barycentric_representation(p4_barycentric_continuous_function_space)
        .set_numba_surface_gradient(_numba_p4_surface_gradient)
        .build()
    )


def _compute_p4_dof_map(grid, support, include_boundary_dofs, truncate_at_segment_edge):
    """Construct the continuous quartic local-to-global map."""
    del truncate_at_segment_edge
    nelements = grid.number_of_elements
    nvertices = grid.number_of_vertices
    nedges = grid.number_of_edges
    raw = -_np.ones((nelements, 15), dtype=_np.int64)
    vertex_used = _np.zeros(nvertices, dtype=_np.bool_)
    edge_used = _np.zeros(nedges, dtype=_np.bool_)
    face_used = _np.zeros(nelements, dtype=_np.bool_)
    edge_vertices = ((0, 1), (2, 0), (1, 2))

    for element_index in _np.flatnonzero(support):
        for local_vertex in range(3):
            vertex = grid.elements[local_vertex, element_index]
            if include_boundary_dofs or not grid.vertex_on_boundary[vertex]:
                raw[element_index, local_vertex] = vertex
                vertex_used[vertex] = True
        for local_edge, (start_local, end_local) in enumerate(edge_vertices):
            edge = grid.element_edges[local_edge, element_index]
            if include_boundary_dofs or not grid.edge_on_boundary[edge]:
                edge_used[edge] = True
                start = grid.elements[start_local, element_index]
                for local_node in range(3):
                    edge_node = local_node if start < grid.elements[end_local, element_index] else 2 - local_node
                    raw[element_index, 3 + 3 * local_edge + local_node] = nvertices + 3 * edge + edge_node
        face_used[element_index] = True
        raw[element_index, 12:15] = nvertices + 3 * nedges + 3 * element_index + _np.arange(3)

    used_vertices = _np.flatnonzero(vertex_used)
    used_edges = _np.flatnonzero(edge_used)
    used_faces = _np.flatnonzero(face_used)
    raw_to_global = -_np.ones(nvertices + 3 * nedges + 3 * nelements, dtype=_np.int64)
    raw_to_global[used_vertices] = _np.arange(len(used_vertices))
    edge_offset = len(used_vertices)
    for local_node in range(3):
        raw_to_global[nvertices + 3 * used_edges + local_node] = edge_offset + 3 * _np.arange(len(used_edges)) + local_node
    face_offset = edge_offset + 3 * len(used_edges)
    for local_node in range(3):
        raw_to_global[nvertices + 3 * nedges + 3 * used_faces + local_node] = (
            face_offset + 3 * _np.arange(len(used_faces)) + local_node
        )

    support_final = _np.zeros(nelements, dtype=_np.bool_)
    local2global = _np.zeros((nelements, 15), dtype=_np.uint32)
    local_multipliers = _np.zeros((nelements, 15), dtype=_np.float64)
    for element_index in _np.flatnonzero(support):
        used = raw[element_index] >= 0
        mapped = raw_to_global[raw[element_index, used]]
        support_final[element_index] = True
        local2global[element_index, used] = mapped.astype(_np.uint32)
        local2global[element_index, ~used] = mapped.max()
        local_multipliers[element_index, used] = 1.0
    return local2global, local_multipliers, support_final


def _evaluate_reference_p2_basis(points):
    """Evaluate the reference P2 Lagrange basis at given triangle points."""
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


def _p2_barycentric_block():
    """Return the parent-to-barycentric local P2 prolongation block."""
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

    block = _np.zeros((36, 6), dtype=_np.float64)
    for tri_index, (a, b, c) in enumerate(bary_triangles):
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
        block[6 * tri_index : 6 * (tri_index + 1), :] = _evaluate_reference_p2_basis(nodes)
    return block


@_timeit
def p2_barycentric_continuous_function_space(coarse_space):
    """Define a continuous P2 space represented on the barycentric refinement."""
    from .space import SpaceBuilder
    from scipy.sparse import coo_matrix

    number_of_support_elements = coarse_space.number_of_support_elements
    bary_grid_number_of_elements = 6 * coarse_space.grid.number_of_elements
    bary_support_elements = 6 * _np.repeat(coarse_space.support_elements, 6) + _np.tile(
        _np.arange(6), number_of_support_elements
    )
    bary_support_size = len(bary_support_elements)

    support = _np.zeros(bary_grid_number_of_elements, dtype=_np.bool_)
    support[bary_support_elements] = True

    normal_multipliers = _np.repeat(coarse_space.normal_multipliers, 6)

    local2global = _np.zeros((bary_grid_number_of_elements, 6), dtype="uint32")
    local_multipliers = _np.zeros((bary_grid_number_of_elements, 6), dtype="uint32")
    local2global[support] = _np.arange(6 * bary_support_size).reshape(bary_support_size, 6)
    local_multipliers[support] = 1

    block = _p2_barycentric_block()
    rows_per_element, cols_per_element = _np.indices(block.shape)
    rows_per_element = rows_per_element.ravel()
    cols_per_element = cols_per_element.ravel()
    values_per_element = block.ravel()

    total_entries = number_of_support_elements * block.size
    bary_dofs = _np.empty(total_entries, dtype=_np.uint32)
    coarse_dofs = _np.empty(total_entries, dtype=_np.uint32)
    values = _np.empty(total_entries, dtype=_np.float64)

    count = 0
    for elem_index in range(number_of_support_elements):
        bary_dofs[count : count + block.size] = 36 * elem_index + rows_per_element
        coarse_dofs[count : count + block.size] = 6 * elem_index + cols_per_element
        values[count : count + block.size] = values_per_element
        count += block.size

    transform = coo_matrix(
        (values, (bary_dofs, coarse_dofs)),
        shape=(6 * bary_support_size, 6 * number_of_support_elements),
        dtype=_np.float64,
    ).tocsr()

    dof_transformation = transform @ coarse_space.map_to_localised_space

    return (
        SpaceBuilder(coarse_space.grid.barycentric_refinement)
        .set_codomain_dimension(1)
        .set_support(support)
        .set_normal_multipliers(normal_multipliers)
        .set_order(2)
        .set_is_localised(True)
        .set_is_barycentric(True)
        .set_shapeset("p2_discontinuous")
        .set_identifier("p2_continuous")
        .set_local2global(local2global)
        .set_local_multipliers(local_multipliers)
        .set_dof_transformation(dof_transformation)
        .set_numba_surface_gradient(_numba_p2_surface_gradient)
        .build()
    )


_P3_REFERENCE_NODES = _np.array(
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
)
_P3_MULTI_INDICES = (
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
)


def _evaluate_reference_p3_basis(points):
    """Evaluate the reference P3 nodal Lagrange basis at triangle points."""
    barycentric = _np.column_stack((1.0 - points[:, 0] - points[:, 1], points[:, 0], points[:, 1]))
    values = _np.empty((len(points), 10), dtype=_np.float64)
    for basis_index, alpha in enumerate(_P3_MULTI_INDICES):
        value = _np.ones(len(points), dtype=_np.float64)
        denominator = 1.0
        for coordinate, count in enumerate(alpha):
            for offset in range(count):
                value *= 3.0 * barycentric[:, coordinate] - offset
                denominator *= offset + 1.0
        values[:, basis_index] = value / denominator
    return values


def _p3_barycentric_block():
    """Return the exact parent-to-barycentric local P3 restriction block."""
    v0 = _np.array([0.0, 0.0])
    v1 = _np.array([1.0, 0.0])
    v2 = _np.array([0.0, 1.0])
    m01 = _np.array([0.5, 0.0])
    m20 = _np.array([0.0, 0.5])
    m12 = _np.array([0.5, 0.5])
    bary = _np.array([1.0 / 3.0, 1.0 / 3.0])
    bary_triangles = (
        (v0, m01, bary),
        (v1, bary, m01),
        (v1, m12, bary),
        (v2, bary, m12),
        (v2, m20, bary),
        (v0, bary, m20),
    )

    block = _np.zeros((60, 10), dtype=_np.float64)
    for tri_index, (a, b, c) in enumerate(bary_triangles):
        local_nodes = _P3_REFERENCE_NODES
        parent_nodes = (
            (1.0 - local_nodes[:, 0] - local_nodes[:, 1])[:, None] * a
            + local_nodes[:, 0, None] * b
            + local_nodes[:, 1, None] * c
        )
        block[10 * tri_index : 10 * (tri_index + 1), :] = _evaluate_reference_p3_basis(parent_nodes)
    return block


@_timeit
def p3_barycentric_continuous_function_space(coarse_space):
    """Represent a continuous P3 space exactly on its barycentric refinement."""
    from .space import SpaceBuilder
    from scipy.sparse import coo_matrix

    number_of_support_elements = coarse_space.number_of_support_elements
    bary_grid_number_of_elements = 6 * coarse_space.grid.number_of_elements
    bary_support_elements = 6 * _np.repeat(coarse_space.support_elements, 6) + _np.tile(
        _np.arange(6), number_of_support_elements
    )
    bary_support_size = len(bary_support_elements)

    support = _np.zeros(bary_grid_number_of_elements, dtype=_np.bool_)
    support[bary_support_elements] = True
    normal_multipliers = _np.repeat(coarse_space.normal_multipliers, 6)

    local2global = _np.zeros((bary_grid_number_of_elements, 10), dtype="uint32")
    local_multipliers = _np.zeros((bary_grid_number_of_elements, 10), dtype="uint32")
    local2global[support] = _np.arange(10 * bary_support_size).reshape(bary_support_size, 10)
    local_multipliers[support] = 1

    block = _p3_barycentric_block()
    rows_per_element, cols_per_element = _np.indices(block.shape)
    rows_per_element = rows_per_element.ravel()
    cols_per_element = cols_per_element.ravel()
    values_per_element = block.ravel()
    total_entries = number_of_support_elements * block.size
    bary_dofs = _np.empty(total_entries, dtype=_np.uint32)
    coarse_dofs = _np.empty(total_entries, dtype=_np.uint32)
    values = _np.empty(total_entries, dtype=_np.float64)
    count = 0
    for elem_index in range(number_of_support_elements):
        bary_dofs[count : count + block.size] = 60 * elem_index + rows_per_element
        coarse_dofs[count : count + block.size] = 10 * elem_index + cols_per_element
        values[count : count + block.size] = values_per_element
        count += block.size

    transform = coo_matrix(
        (values, (bary_dofs, coarse_dofs)),
        shape=(10 * bary_support_size, 10 * number_of_support_elements),
        dtype=_np.float64,
    ).tocsr()
    dof_transformation = transform @ coarse_space.map_to_localised_space

    return (
        SpaceBuilder(coarse_space.grid.barycentric_refinement)
        .set_codomain_dimension(1)
        .set_support(support)
        .set_normal_multipliers(normal_multipliers)
        .set_order(3)
        .set_is_localised(True)
        .set_is_barycentric(True)
        .set_shapeset("p3_discontinuous")
        .set_identifier("p3_continuous")
        .set_local2global(local2global)
        .set_local_multipliers(local_multipliers)
        .set_dof_transformation(dof_transformation)
        .set_numba_surface_gradient(_numba_p3_surface_gradient)
        .build()
    )


_P4_REFERENCE_NODES = _np.array(
    (
        (0.0, 0.0), (1.0, 0.0), (0.0, 1.0),
        (1.0 / 4.0, 0.0), (1.0 / 2.0, 0.0), (3.0 / 4.0, 0.0),
        (0.0, 3.0 / 4.0), (0.0, 1.0 / 2.0), (0.0, 1.0 / 4.0),
        (3.0 / 4.0, 1.0 / 4.0), (1.0 / 2.0, 1.0 / 2.0), (1.0 / 4.0, 3.0 / 4.0),
        (1.0 / 4.0, 1.0 / 4.0), (1.0 / 2.0, 1.0 / 4.0), (1.0 / 4.0, 1.0 / 2.0),
    )
)
_P4_MULTI_INDICES = (
    (4, 0, 0), (0, 4, 0), (0, 0, 4),
    (3, 1, 0), (2, 2, 0), (1, 3, 0),
    (1, 0, 3), (2, 0, 2), (3, 0, 1),
    (0, 3, 1), (0, 2, 2), (0, 1, 3),
    (2, 1, 1), (1, 2, 1), (1, 1, 2),
)


def _evaluate_reference_p4_basis(points):
    """Evaluate the reference P4 nodal Lagrange basis at triangle points."""
    barycentric = _np.column_stack((1.0 - points[:, 0] - points[:, 1], points[:, 0], points[:, 1]))
    values = _np.empty((len(points), 15), dtype=_np.float64)
    for basis_index, alpha in enumerate(_P4_MULTI_INDICES):
        value = _np.ones(len(points), dtype=_np.float64)
        denominator = 1.0
        for coordinate, count in enumerate(alpha):
            for offset in range(count):
                value *= 4.0 * barycentric[:, coordinate] - offset
                denominator *= offset + 1.0
        values[:, basis_index] = value / denominator
    return values


def _p4_barycentric_block():
    """Return the exact parent-to-barycentric local P4 restriction block."""
    vertices = (_np.array([0.0, 0.0]), _np.array([1.0, 0.0]), _np.array([0.0, 1.0]))
    v0, v1, v2 = vertices
    m01, m20, m12 = _np.array([0.5, 0.0]), _np.array([0.0, 0.5]), _np.array([0.5, 0.5])
    bary = _np.array([1.0 / 3.0, 1.0 / 3.0])
    bary_triangles = ((v0, m01, bary), (v1, bary, m01), (v1, m12, bary),
                      (v2, bary, m12), (v2, m20, bary), (v0, bary, m20))
    block = _np.zeros((90, 15), dtype=_np.float64)
    for tri_index, (a, b, c) in enumerate(bary_triangles):
        nodes = _P4_REFERENCE_NODES
        parent_nodes = ((1.0 - nodes[:, 0] - nodes[:, 1])[:, None] * a
                        + nodes[:, 0, None] * b + nodes[:, 1, None] * c)
        block[15 * tri_index : 15 * (tri_index + 1), :] = _evaluate_reference_p4_basis(parent_nodes)
    return block


@_timeit
def p4_barycentric_continuous_function_space(coarse_space):
    """Represent a continuous P4 space exactly on its barycentric refinement."""
    from .space import SpaceBuilder
    from scipy.sparse import coo_matrix

    ncoarse = coarse_space.number_of_support_elements
    bary_nelements = 6 * coarse_space.grid.number_of_elements
    bary_elements = 6 * _np.repeat(coarse_space.support_elements, 6) + _np.tile(_np.arange(6), ncoarse)
    nbary = len(bary_elements)
    support = _np.zeros(bary_nelements, dtype=_np.bool_)
    support[bary_elements] = True
    normal_multipliers = _np.repeat(coarse_space.normal_multipliers, 6)
    local2global = _np.zeros((bary_nelements, 15), dtype="uint32")
    local_multipliers = _np.zeros((bary_nelements, 15), dtype="uint32")
    local2global[support] = _np.arange(15 * nbary).reshape(nbary, 15)
    local_multipliers[support] = 1

    block = _p4_barycentric_block()
    rows, cols = _np.indices(block.shape)
    entries = ncoarse * block.size
    bary_dofs = _np.empty(entries, dtype=_np.uint32)
    coarse_dofs = _np.empty(entries, dtype=_np.uint32)
    values = _np.empty(entries, dtype=_np.float64)
    for elem_index in range(ncoarse):
        start = elem_index * block.size
        bary_dofs[start : start + block.size] = 90 * elem_index + rows.ravel()
        coarse_dofs[start : start + block.size] = 15 * elem_index + cols.ravel()
        values[start : start + block.size] = block.ravel()
    transform = coo_matrix((values, (bary_dofs, coarse_dofs)), shape=(15 * nbary, 15 * ncoarse)).tocsr()

    return (
        SpaceBuilder(coarse_space.grid.barycentric_refinement)
        .set_codomain_dimension(1).set_support(support).set_normal_multipliers(normal_multipliers)
        .set_order(4).set_is_localised(True).set_is_barycentric(True)
        .set_shapeset("p4_discontinuous").set_identifier("p4_continuous")
        .set_local2global(local2global).set_local_multipliers(local_multipliers)
        .set_dof_transformation(transform @ coarse_space.map_to_localised_space)
        .set_numba_surface_gradient(_numba_p4_surface_gradient).build()
    )


@_timeit
def p1_barycentric_continuous_function_space(coarse_space):
    """Define a continuous P1 space represented on the barycentric refinement."""
    from .space import SpaceBuilder
    from scipy.sparse import coo_matrix

    number_of_support_elements = coarse_space.number_of_support_elements
    bary_grid_number_of_elements = 6 * coarse_space.grid.number_of_elements

    bary_support_elements = 6 * _np.repeat(coarse_space.support_elements, 6) + _np.tile(
        _np.arange(6), number_of_support_elements
    )

    bary_support_size = len(bary_support_elements)

    support = _np.zeros(6 * coarse_space.grid.number_of_elements, dtype=_np.bool_)
    support[bary_support_elements] = True

    normal_multipliers = _np.repeat(coarse_space.normal_multipliers, 6)

    coeffs = [
        _np.array(
            [
                [1.0, 1 / 3, 1 / 2],
                [1.0, 1 / 2, 1 / 3],
                [0.0, 1 / 3, 1 / 2],
                [0.0, 0.0, 1 / 3],
                [0.0, 1 / 3, 0.0],
                [0.0, 1 / 2, 1 / 3],
            ]
        ),
        _np.array(
            [
                [0.0, 1 / 3, 0.0],
                [0.0, 1 / 2, 1 / 3],
                [1.0, 1 / 3, 1 / 2],
                [1.0, 1 / 2, 1 / 3],
                [0.0, 1 / 3, 1 / 2],
                [0.0, 0.0, 1 / 3],
            ]
        ),
        _np.array(
            [
                [0.0, 1 / 3, 1 / 2],
                [0.0, 0.0, 1 / 3],
                [0.0, 1 / 3, 0.0],
                [0.0, 1 / 2, 1 / 3],
                [1.0, 1 / 3, 1 / 2],
                [1.0, 1 / 2, 1 / 3],
            ]
        ),
    ]

    # The legacy coefficient tables are correct up to a cyclic shift of the six
    # barycentric child triangles. Reorder them to match the actual child-element
    # numbering used by grid.barycentric_refinement.
    child_order = [1, 2, 3, 4, 5, 0]
    coeffs = [values[child_order] for values in coeffs]

    coarse_dofs, bary_dofs, values = generate_p1_map(coarse_space.grid.data(), coarse_space.support_elements, coeffs)

    local2global = _np.zeros((bary_grid_number_of_elements, 3), dtype="uint32")
    local_multipliers = _np.zeros((bary_grid_number_of_elements, 3), dtype="uint32")

    local2global[support] = _np.arange(3 * bary_support_size).reshape(bary_support_size, 3)

    local_multipliers[support] = 1

    transform = coo_matrix(
        (values, (bary_dofs, coarse_dofs)),
        shape=(3 * bary_support_size, 3 * number_of_support_elements),
        dtype=_np.float64,
    ).tocsr()

    dof_transformation = transform @ coarse_space.map_to_localised_space

    collocation_points = _np.array([[1.0 / 3], [1.0 / 3]])

    return (
        SpaceBuilder(coarse_space.grid.barycentric_refinement)
        .set_codomain_dimension(1)
        .set_support(support)
        .set_normal_multipliers(normal_multipliers)
        .set_order(1)
        .set_is_localised(True)
        .set_is_barycentric(True)
        .set_shapeset("p1_discontinuous")
        .set_identifier("p1_continuous")
        .set_local2global(local2global)
        .set_local_multipliers(local_multipliers)
        .set_collocation_points(collocation_points)
        .set_dof_transformation(dof_transformation)
        .set_numba_surface_gradient(_numba_p1_surface_gradient)
        .build()
    )


@_numba.njit(cache=True)
def generate_p1_map(grid_data, support_elements, coeffs):
    """Actually generate the sparse matrix data."""
    number_of_elements = len(support_elements)

    coarse_dofs = _np.empty(3 * 18 * number_of_elements, dtype=_np.uint32)
    bary_dofs = _np.empty(3 * 18 * number_of_elements, dtype=_np.uint32)
    values = _np.empty(3 * 18 * number_of_elements, dtype=_np.float64)

    # Iterate through the global dofs and fill up the
    # corresponding coefficients.

    count = 0

    for index, elem_index in enumerate(support_elements):
        # Assign the dofs for the six barycentric elements

        bary_elements = _np.arange(6) + 6 * index
        for local_dof in range(3):
            coarse_dof = 3 * index + local_dof
            bary_coeffs = coeffs[local_dof]
            coarse_dofs[count : count + 18] = coarse_dof
            bary_dofs[count : count + 18] = _np.arange(3 * bary_elements[0], 3 * bary_elements[0] + 18)
            values[count : count + 18] = bary_coeffs.ravel()
            count += 18
    return coarse_dofs, bary_dofs, values


@_timeit
@_numba.njit(cache=True)
def _compute_p1_dof_map(
    grid_data,
    support,
    include_boundary_dofs,
    truncate_at_segment_edge,
    vertex_neighbors,
    index_ptr,
):
    """Compute the local2global and local_multipliers maps for P1 space."""

    def find_index(array, value):
        """Return first position of value in array."""
        for index, val in enumerate(array):
            if val == value:
                return index
        return -1

    elements_in_support = []
    for index, val in enumerate(support):
        if val:
            elements_in_support.append(index)

    number_of_elements = grid_data.elements.shape[1]
    number_of_vertices = grid_data.vertices.shape[1]
    local2global = -_np.ones((number_of_elements, 3), dtype=_np.int32)

    vertex_is_dof = _np.zeros(number_of_vertices, dtype=_np.bool_)
    extended_support = []

    for element_index in elements_in_support:
        for local_index in range(3):
            vertex = grid_data.elements[local_index, element_index]
            neighbors = vertex_neighbors[index_ptr[vertex] : index_ptr[vertex + 1]]
            non_support_neighbors = [n for n in neighbors if not support[n]]
            node_is_interior = len(non_support_neighbors) == 0 and not grid_data.vertex_on_boundary[vertex]
            if include_boundary_dofs or node_is_interior:
                # Just add dof
                local2global[element_index, local_index] = vertex
                vertex_is_dof[vertex] = True
            if len(non_support_neighbors) > 0 and not truncate_at_segment_edge and include_boundary_dofs:
                for en in non_support_neighbors:
                    extended_support.append(en)
                    other_local_index = find_index(grid_data.elements[:, en], vertex)
                    local2global[en, other_local_index] = vertex
                    # vertex_is_dof was already set to True in previous if.

    # We have now all the vertices that have dofs attached and local2global
    # has the vertex index if it is used and -1 otherwise.

    # Now need to convert vertex indices into actual dof indices. For subgrids
    # these two are not identical.

    support_final = _np.zeros(number_of_elements, dtype=_np.bool_)
    local2global_final = _np.zeros((number_of_elements, 3), dtype=_np.uint32)
    local_multipliers = _np.zeros((number_of_elements, 3), dtype=_np.float64)

    dofs = -_np.ones(number_of_vertices)
    used_dofs = _np.flatnonzero(vertex_is_dof)
    global_dof_count = len(used_dofs)
    dofs[used_dofs] = _np.arange(global_dof_count)

    # Iterate through all support elements and replace vertex indices by
    # dof indices

    elements_in_support.extend(set(extended_support))

    for element_index in elements_in_support:
        for local_index in range(3):
            vertex_index = local2global[element_index, local_index]
            if vertex_index == -1:
                continue
            mapped_dof = dofs[vertex_index]
            support_final[element_index] = True
            local2global_final[element_index, local_index] = mapped_dof
            local_multipliers[element_index, local_index] = 1
        # If not every local index was used in a grid we need to
        # map the non-used local dofs to some global dof. Use the
        # one with maximal index in element. The corresponding
        # multipliers are set to zero so that these artificial dofs
        # do not influence computations.
        if support_final[element_index]:
            max_dof = _np.max(local2global_final[element_index])
            for local_index in range(3):
                if local2global[element_index, local_index] == -1:
                    local2global_final[element_index, local_index] = max_dof

    return local2global_final, local_multipliers, support_final


@_timeit
@_numba.njit(cache=True)
def _compute_p2_dof_map(
    grid_data,
    support,
    include_boundary_dofs,
    truncate_at_segment_edge,
    vertex_neighbors,
    vertex_index_ptr,
    edge_neighbors,
    edge_index_ptr,
):
    """Compute the local2global and local_multipliers maps for P2 space."""

    def find_index(array, value):
        """Return first position of value in array."""
        for index, val in enumerate(array):
            if val == value:
                return index
        return -1

    elements_in_support = []
    for index, val in enumerate(support):
        if val:
            elements_in_support.append(index)

    number_of_elements = grid_data.elements.shape[1]
    number_of_vertices = grid_data.vertices.shape[1]
    number_of_edges = grid_data.edges.shape[1]

    local2global = -_np.ones((number_of_elements, 6), dtype=_np.int32)

    vertex_is_dof = _np.zeros(number_of_vertices, dtype=_np.bool_)
    edge_is_dof = _np.zeros(number_of_edges, dtype=_np.bool_)
    extended_support = []

    for element_index in elements_in_support:
        for local_index in range(3):
            vertex = grid_data.elements[local_index, element_index]
            neighbors = vertex_neighbors[vertex_index_ptr[vertex] : vertex_index_ptr[vertex + 1]]
            non_support_neighbors = [n for n in neighbors if not support[n]]
            node_is_interior = len(non_support_neighbors) == 0 and not grid_data.vertex_on_boundary[vertex]
            if include_boundary_dofs or node_is_interior:
                local2global[element_index, local_index] = vertex
                vertex_is_dof[vertex] = True
            if len(non_support_neighbors) > 0 and not truncate_at_segment_edge and include_boundary_dofs:
                for en in non_support_neighbors:
                    extended_support.append(en)
                    other_local_index = find_index(grid_data.elements[:, en], vertex)
                    local2global[en, other_local_index] = vertex

        for local_edge_index in range(3):
            edge = grid_data.element_edges[local_edge_index, element_index]
            neighbors = edge_neighbors[edge_index_ptr[edge] : edge_index_ptr[edge + 1]]
            non_support_neighbors = [n for n in neighbors if not support[n]]
            edge_is_interior = len(non_support_neighbors) == 0 and len(neighbors) > 1
            if include_boundary_dofs or edge_is_interior:
                local2global[element_index, 3 + local_edge_index] = number_of_vertices + edge
                edge_is_dof[edge] = True
            if len(non_support_neighbors) > 0 and not truncate_at_segment_edge and include_boundary_dofs:
                for en in non_support_neighbors:
                    extended_support.append(en)
                    other_local_index = find_index(grid_data.element_edges[:, en], edge)
                    local2global[en, 3 + other_local_index] = number_of_vertices + edge

    support_final = _np.zeros(number_of_elements, dtype=_np.bool_)
    local2global_final = _np.zeros((number_of_elements, 6), dtype=_np.uint32)
    local_multipliers = _np.zeros((number_of_elements, 6), dtype=_np.float64)

    dofs = -_np.ones(number_of_vertices + number_of_edges)
    used_vertex_dofs = _np.flatnonzero(vertex_is_dof)
    used_edge_dofs = _np.flatnonzero(edge_is_dof)
    number_of_vertex_dofs = len(used_vertex_dofs)
    dofs[used_vertex_dofs] = _np.arange(number_of_vertex_dofs)
    dofs[number_of_vertices + used_edge_dofs] = number_of_vertex_dofs + _np.arange(len(used_edge_dofs))

    elements_in_support.extend(set(extended_support))

    for element_index in elements_in_support:
        for local_index in range(6):
            dof_index = local2global[element_index, local_index]
            if dof_index == -1:
                continue
            mapped_dof = dofs[dof_index]
            support_final[element_index] = True
            local2global_final[element_index, local_index] = mapped_dof
            local_multipliers[element_index, local_index] = 1
        if support_final[element_index]:
            max_dof = _np.max(local2global_final[element_index])
            for local_index in range(6):
                if local2global[element_index, local_index] == -1:
                    local2global_final[element_index, local_index] = max_dof

    return local2global_final, local_multipliers, support_final


@_numba.njit
def _numba_p0_surface_gradient(
    element_index,
    shapeset_gradient,
    local_coordinates,
    grid_data,
    local_multipliers,
    normal_multipliers,
):
    """Evaluate the surface gradient."""
    return _np.zeros((1, 3, 1, local_coordinates.shape[1]), dtype=_np.float64)


@_numba.njit
def _numba_p1_surface_gradient(
    element_index,
    shapeset_gradient,
    local_coordinates,
    grid_data,
    local_multipliers,
    normal_multipliers,
):
    """Evaluate the surface gradient."""
    reference_values = shapeset_gradient(local_coordinates)
    result = _np.empty((1, 3, 3, local_coordinates.shape[1]), dtype=_np.float64)
    for index in range(3):
        result[0, :, index, :] = grid_data.jac_inv_trans[element_index].dot(reference_values[0, :, index, :])
    return result


@_numba.njit
def _numba_p2_surface_gradient(
    element_index,
    shapeset_gradient,
    local_coordinates,
    grid_data,
    local_multipliers,
    normal_multipliers,
):
    """Evaluate the surface gradient."""
    reference_values = shapeset_gradient(local_coordinates)
    result = _np.empty((1, 3, 6, local_coordinates.shape[1]), dtype=_np.float64)
    for index in range(6):
        result[0, :, index, :] = grid_data.jac_inv_trans[element_index].dot(reference_values[0, :, index, :])
    return result


@_numba.njit
def _numba_p3_surface_gradient(
    element_index,
    shapeset_gradient,
    local_coordinates,
    grid_data,
    local_multipliers,
    normal_multipliers,
):
    """Evaluate the surface gradient for cubic scalar basis functions."""
    reference_values = shapeset_gradient(local_coordinates)
    result = _np.empty((1, 3, 10, local_coordinates.shape[1]), dtype=_np.float64)
    for index in range(10):
        result[0, :, index, :] = grid_data.jac_inv_trans[element_index].dot(reference_values[0, :, index, :])
    return result


@_numba.njit
def _numba_p4_surface_gradient(
    element_index,
    shapeset_gradient,
    local_coordinates,
    grid_data,
    local_multipliers,
    normal_multipliers,
):
    """Evaluate the surface gradient for quartic scalar basis functions."""
    reference_values = shapeset_gradient(local_coordinates)
    result = _np.empty((1, 3, 15, local_coordinates.shape[1]), dtype=_np.float64)
    for index in range(15):
        result[0, :, index, :] = grid_data.jac_inv_trans[element_index].dot(reference_values[0, :, index, :])
    return result
