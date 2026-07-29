"""Unit tests for Space objects."""

# pylint: disable=redefined-outer-name
# pylint: disable=C0103

import numpy as _np
import pytest
import bempp_cl.api

pytestmark = pytest.mark.usefixtures("default_parameters", "helpers")

grids = pytest.mark.parametrize(
    "grid",
    [
        bempp_cl.api.shapes.cube(),
        bempp_cl.api.shapes.screen(_np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]), h=0.2),
    ],
)


def _vertex_neighbors(grid, vertex_index):
    return grid.vertex_neighbors.indices[
        grid.vertex_neighbors.indexptr[vertex_index] : grid.vertex_neighbors.indexptr[vertex_index + 1]
    ]


def _local_h1_entities(grid, elem_index, degree):
    entities = []

    for local_index, vertex_index in enumerate(grid.elements[:, elem_index]):
        entities.append((local_index, _vertex_neighbors(grid, vertex_index), grid.vertex_on_boundary[vertex_index]))

    if degree == 2:
        for local_edge_index, edge_index in enumerate(grid.element_edges[:, elem_index]):
            entities.append((3 + local_edge_index, list(grid.edge_neighbors[edge_index]), grid.edge_on_boundary[edge_index]))

    return entities


@grids
@pytest.mark.parametrize("degree", [1, 2])
def test_p_color_map(grid, degree):
    """Test if the color map for H1 scalar spaces is correct."""
    space = bempp_cl.api.function_space(grid, "P", degree)

    colors_unique = True

    for local_dofs in space.global2local:
        colors = [space.color_map[elem] for elem, _ in local_dofs]
        if len(colors) != len(set(colors)):
            colors_unique = False

    assert colors_unique


@grids
def test_rwg_color_map(grid):
    """Test if the color map for RWG spaces is correct."""
    space = bempp_cl.api.function_space(grid, "RWG", 0)

    colors_unique = True

    for local_dofs in space.global2local:
        colors = [space.color_map[elem] for elem, _ in local_dofs]
        if len(colors) != len(set(colors)):
            colors_unique = False

    assert colors_unique


@grids
@pytest.mark.parametrize("degree", [1, 2])
def test_p_open_segment(grid, degree):
    """Check an open segment for H1 scalar spaces."""
    space = bempp_cl.api.function_space(grid, "P", degree, segments=[1])

    dofs_empty = True
    boundary_dofs_empty = True

    for elem_index in range(grid.number_of_elements):
        if space.support[elem_index]:
            for local_index, neighbors, is_boundary_entity in _local_h1_entities(grid, elem_index, degree):
                if is_boundary_entity or _np.any(space.support[neighbors] == False):
                    if space.local_multipliers[elem_index, local_index] != 0:
                        boundary_dofs_empty = False
        else:
            if _np.any(space.local_multipliers[elem_index] != 0):
                dofs_empty = False

    assert dofs_empty
    assert boundary_dofs_empty


@grids
@pytest.mark.parametrize("degree", [1, 2])
def test_p_extended_segment(grid, degree):
    """Check an extended segment for H1 scalar spaces."""
    space = bempp_cl.api.function_space(
        grid,
        "P",
        degree,
        segments=[1],
        include_boundary_dofs=True,
        truncate_at_segment_edge=False,
    )

    eligible_index_pairs = set()

    for vertex_index in range(grid.number_of_vertices):
        neighbors = _vertex_neighbors(grid, vertex_index)
        if 1 in grid.domain_indices[neighbors]:
            # Vertex adjacent an element with domain index 1
            for index_pair in zip(*_np.where(grid.elements == vertex_index)):
                eligible_index_pairs.add(index_pair)

    if degree == 2:
        for edge_index in range(grid.number_of_edges):
            if 1 in grid.domain_indices[list(grid.edge_neighbors[edge_index])]:
                for local_edge_index, elem_index in zip(*_np.where(grid.element_edges == edge_index)):
                    eligible_index_pairs.add((3 + local_edge_index, elem_index))

    for local_index in range(space.local2global.shape[1]):
        for elem_index in range(grid.number_of_elements):
            if (local_index, elem_index) in eligible_index_pairs:
                assert space.local_multipliers[elem_index, local_index] == 1
            else:
                assert space.local_multipliers[elem_index, local_index] == 0


@grids
@pytest.mark.parametrize("degree", [1, 2])
def test_p_closed_segment(grid, degree):
    """Check a closed segment for H1 scalar spaces."""
    space = bempp_cl.api.function_space(grid, "P", degree, segments=[1], include_boundary_dofs=True)

    dofs_empty = True
    support_dofs_included = True

    for elem_index in range(grid.number_of_elements):
        if space.support[elem_index]:
            if _np.any(space.local_multipliers[elem_index] == 0):
                support_dofs_included = False
        else:
            if _np.any(space.local_multipliers[elem_index] != 0):
                dofs_empty = False

    assert dofs_empty
    assert support_dofs_included


@grids
def test_rwg_open_segment(grid):
    """Check an RWG open segment."""
    space = bempp_cl.api.function_space(grid, "RWG", 0, segments=[1])

    dofs_empty = True
    boundary_dofs_empty = True

    for elem_index in range(grid.number_of_elements):
        if space.support[elem_index]:
            if _np.any(
                space.support[
                    grid.element_neighbors.indices[
                        grid.element_neighbors.indexptr[elem_index] : grid.element_neighbors.indexptr[elem_index + 1]
                    ]
                ]
                is False
            ):
                # Element is on the boundary
                for index, edge_index in enumerate(grid.element_edges[:, elem_index]):
                    neighbors = list(grid.edge_neighbors[edge_index])
                    if _np.any(space.support[neighbors] is False):
                        # Edge is on the boundary
                        if space.local_multipliers[elem_index, index] != 0:
                            boundary_dofs_empty = False
        else:
            if _np.any(space.local_multipliers[elem_index] != 0):
                dofs_empty = False

    assert dofs_empty
    assert boundary_dofs_empty


@grids
def test_rwg_closed_segment(grid):
    """Check an RWG closed segment."""
    space = bempp_cl.api.function_space(grid, "RWG", 0, segments=[1], include_boundary_dofs=True)

    for elem_index in range(grid.number_of_elements):
        if space.support[elem_index]:
            assert _np.all(space.local_multipliers[elem_index] != 0)
        else:
            assert _np.all(space.local_multipliers[elem_index] == 0)


@grids
def test_snc_closed_segment(grid):
    """Check an SNC closed segment."""
    space = bempp_cl.api.function_space(grid, "SNC", 0, segments=[1], include_boundary_dofs=True)

    for elem_index in range(grid.number_of_elements):
        if space.support[elem_index]:
            assert _np.all(space.local_multipliers[elem_index] != 0)
        else:
            assert _np.all(space.local_multipliers[elem_index] == 0)


@grids
def test_snc_open_segment(grid):
    """Check an SNC open segment."""
    space = bempp_cl.api.function_space(grid, "SNC", 0, segments=[1])

    dofs_empty = True
    boundary_dofs_empty = True

    for elem_index in range(grid.number_of_elements):
        if space.support[elem_index]:
            if _np.any(
                space.support[
                    grid.element_neighbors.indices[
                        grid.element_neighbors.indexptr[elem_index] : grid.element_neighbors.indexptr[elem_index + 1]
                    ]
                ]
                is False
            ):
                # Element is on the boundary
                for index, edge_index in enumerate(grid.element_edges[:, elem_index]):
                    neighbors = list(grid.edge_neighbors[edge_index])
                    if _np.any(space.support[neighbors] is False):
                        # Edge is on the boundary
                        if space.local_multipliers[elem_index, index] != 0:
                            boundary_dofs_empty = False
        else:
            if _np.any(space.local_multipliers[elem_index] != 0):
                dofs_empty = False

    assert dofs_empty
    assert boundary_dofs_empty


@grids
def test_dp1_closed_segment(grid):
    """Check an DP1 closed segment."""
    space = bempp_cl.api.function_space(grid, "DP", 1, segments=[1])

    for elem_index in range(grid.number_of_elements):
        if space.support[elem_index]:
            assert _np.all(space.local_multipliers[elem_index] != 0)
        else:
            assert _np.all(space.local_multipliers[elem_index] == 0)
