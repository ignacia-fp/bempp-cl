"""Define scalar spaces on the dual grid."""

import numpy as _np
from bempp_cl.api import log

from .scalar_spaces import (
    p1_continuous_function_space,
    p0_discontinuous_function_space,
    _numba_p0_surface_gradient,
    _numba_p1_surface_gradient,
)


def _barycentric_slot_to_subtriangle_and_vertex(slot):
    """Return the barycentric subtriangle and local vertex for a slot."""
    return divmod(slot, 3)


def _representative_barycentric_p1_dof(space, coarse_element, slots):
    """Return the continuous barycentric P1 dof shared by the given local slots."""
    global_dof = None

    for slot in slots:
        subtriangle, local_vertex = _barycentric_slot_to_subtriangle_and_vertex(slot)
        bary_element = 6 * coarse_element + subtriangle

        if space.local_multipliers[bary_element, local_vertex] == 0:
            raise ValueError("Expected an active barycentric P1 dof but found a zero multiplier.")

        candidate = int(space.local2global[bary_element, local_vertex])

        if global_dof is None:
            global_dof = candidate
        elif global_dof != candidate:
            raise ValueError("Barycentric P1 slots that should define one node map to different global dofs.")

    if global_dof is None:
        raise ValueError("Could not determine a barycentric P1 dof representative.")

    return global_dof


def dual0_function_space(
    grid,
    support_elements=None,
    segments=None,
    swapped_normals=None,
    include_boundary_dofs=False,
    truncate_at_segment_edge=False,
):
    """Define a space of DP0 functions on the dual grid."""
    from .space import SpaceBuilder, invert_local2global
    from scipy.sparse import coo_matrix

    coarse_space = p1_continuous_function_space(
        grid,
        support_elements,
        segments,
        swapped_normals,
        include_boundary_dofs=include_boundary_dofs,
        truncate_at_segment_edge=truncate_at_segment_edge,
    )

    number_of_support_elements = coarse_space.number_of_support_elements

    bary_support_elements = 6 * _np.repeat(coarse_space.support_elements, 6) + _np.tile(
        _np.arange(6), number_of_support_elements
    )

    bary_grid = grid.barycentric_refinement
    bary_support_size = len(bary_support_elements)

    support = _np.zeros(bary_grid.number_of_elements, dtype=_np.bool_)
    support[bary_support_elements] = True

    local2global = _np.zeros((bary_grid.number_of_elements, 1), dtype="uint32")
    local_multipliers = _np.zeros((bary_grid.number_of_elements, 1), dtype="uint32")

    local2global[support] = _np.arange(bary_support_size).reshape(bary_support_size, 1)

    local_multipliers[support] = 1
    global2local = invert_local2global(local2global, local_multipliers)

    _bary_dofs = []
    _coarse_dofs = []

    support_numbers = {j: i for i, j in enumerate(coarse_space.support_elements)}

    for global_dof_index in range(coarse_space.global_dof_count):
        local_dofs = coarse_space.global2local[global_dof_index]

        for face, vertex in local_dofs:
            if support[face] or not truncate_at_segment_edge:
                face_n = support_numbers[face]
                _coarse_dofs.append(global_dof_index)
                _coarse_dofs.append(global_dof_index)
                _bary_dofs.append(6 * face_n + (2 * vertex - 1) % 6)
                _bary_dofs.append(6 * face_n + 2 * vertex)

    nentries = len(_bary_dofs)

    coarse_dofs = _np.zeros(nentries, dtype=_np.uint32)
    coarse_dofs[:] = _coarse_dofs

    bary_dofs = _np.zeros(nentries, dtype=_np.uint32)
    bary_dofs[:] = _bary_dofs

    values = _np.ones(nentries, dtype=_np.float64)

    dof_transformation = coo_matrix(
        (values, (bary_dofs, coarse_dofs)),
        shape=(bary_support_size, coarse_space.global_dof_count),
        dtype=_np.float64,
    ).tocsr()

    collocation_points = _np.array([[1.0 / 3], [1.0 / 3]])

    return (
        SpaceBuilder(bary_grid)
        .set_codomain_dimension(1)
        .set_support(support)
        .set_order(0)
        .set_is_localised(True)
        .set_is_barycentric(True)
        .set_shapeset("p0_discontinuous")
        .set_identifier("p0_discontinuous")
        .set_local2global(local2global)
        .set_global2local(global2local)
        .set_local_multipliers(local_multipliers)
        .set_collocation_points(collocation_points)
        .set_dof_transformation(dof_transformation)
        .set_numba_surface_gradient(_numba_p0_surface_gradient)
        .build()
    )


def dual1_function_space(
    grid,
    support_elements=None,
    segments=None,
    swapped_normals=None,
    include_boundary_dofs=None,
    truncate_at_segment_edge=False,
):
    """Define a space of DP1 functions on the dual grid."""
    from .space import SpaceBuilder
    from scipy.sparse import coo_matrix

    if include_boundary_dofs is not None:
        log("Setting include_boundary_dofs has no effect on this space type.", "warning")

    coarse_space = p0_discontinuous_function_space(grid, support_elements, segments, swapped_normals)

    coarse_support = _np.zeros(grid.number_of_elements, dtype=_np.bool_)
    coarse_support[coarse_space.support_elements] = True

    for global_dof_index in range(coarse_space.global_dof_count):
        local_dofs = coarse_space.global2local[global_dof_index]
        element_index = local_dofs[0][0]

        for e in range(3):
            edge = coarse_space.grid.element_edges[e][element_index]
            for neighbour in coarse_space.grid.edge_neighbors[edge]:
                if not truncate_at_segment_edge:
                    coarse_support[neighbour] = True
        for v in range(3):
            vertex = coarse_space.grid.elements[v][element_index]
            start = coarse_space.grid.vertex_neighbors.indexptr[vertex]
            end = coarse_space.grid.vertex_neighbors.indexptr[vertex + 1]
            neighbours = coarse_space.grid.vertex_neighbors.indices[start:end]
            for neighbour in neighbours:
                if not truncate_at_segment_edge:
                    coarse_support[neighbour] = True

    bary_grid = grid.barycentric_refinement
    support_elements = [i for i, j in enumerate(coarse_support) if j]
    coarse_elements = _np.array(support_elements, dtype=_np.uint32)
    bary_support_elements = 6 * _np.repeat(coarse_elements, 6) + _np.tile(_np.arange(6), len(support_elements))

    bary_space = p1_continuous_function_space(
        bary_grid,
        support_elements=bary_support_elements,
        include_boundary_dofs=True,
        truncate_at_segment_edge=False,
    )

    edge_slots = ([1, 5], [13, 17], [7, 11])
    vertex_slots = ([0, 15], [3, 6], [9, 12])
    barycentre_slots = [2, 4, 8, 10, 14, 16]

    coarse_dofs = []
    bary_p1_dofs = []
    values = []

    for global_dof_index in range(coarse_space.global_dof_count):
        local_dofs = coarse_space.global2local[global_dof_index]
        element_index = local_dofs[0][0]

        coarse_dofs.append(global_dof_index)
        bary_p1_dofs.append(_representative_barycentric_p1_dof(bary_space, element_index, barycentre_slots))
        values.append(1.0)

        for e in range(3):
            coarse_dofs.append(global_dof_index)
            bary_p1_dofs.append(_representative_barycentric_p1_dof(bary_space, element_index, edge_slots[e]))
            values.append(0.5)

        for v in range(3):
            vertex = coarse_space.grid.elements[v][element_index]
            start = coarse_space.grid.vertex_neighbors.indexptr[vertex]
            end = coarse_space.grid.vertex_neighbors.indexptr[vertex + 1]
            neighbour_count = end - start
            coarse_dofs.append(global_dof_index)
            bary_p1_dofs.append(_representative_barycentric_p1_dof(bary_space, element_index, vertex_slots[v]))
            values.append(1.0 / neighbour_count)

    dof_transformation = coo_matrix(
        (values, (bary_p1_dofs, coarse_dofs)),
        shape=(bary_space.global_dof_count, coarse_space.global_dof_count),
        dtype=_np.float64,
    ).tocsr()

    raw_bary_space = bary_space.localised_space
    raw_dof_transformation = (bary_space.map_to_localised_space @ dof_transformation).tocsr()

    return (
        SpaceBuilder(bary_grid)
        .set_codomain_dimension(1)
        .set_support(raw_bary_space.support)
        .set_order(1)
        .set_is_localised(True)
        .set_is_barycentric(True)
        .set_shapeset("p1_discontinuous")
        .set_identifier("p1_discontinuous")
        .set_local2global(raw_bary_space.local2global)
        .set_global2local(raw_bary_space.global2local)
        .set_local_multipliers(raw_bary_space.local_multipliers)
        .set_normal_multipliers(raw_bary_space.normal_multipliers)
        .set_dof_transformation(raw_dof_transformation)
        .set_numba_surface_gradient(_numba_p1_surface_gradient)
        .build()
    )
