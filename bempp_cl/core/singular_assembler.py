"""Singular assembly."""

import numpy as _np

from bempp_cl.api.assembly import assembler as _assembler
from bempp_cl.api.integration import duffy_galerkin as _duffy_galerkin

import collections as _collections
from functools import lru_cache as _lru_cache


class SingularAssembler(_assembler.AssemblerBase):
    """Assembler for the singular part of boundary integral operators."""

    def __init__(self, domain, dual_to_range, parameters=None):
        """Instantiate the assembler."""
        super().__init__(domain, dual_to_range, parameters)

    def assemble(self, operator_descriptor, device_interface, precision, *args, **kwargs):
        """Assemble the singular part."""
        from bempp_cl.api.assembly.discrete_boundary_operator import (
            SparseDiscreteBoundaryOperator,
        )
        from bempp_cl.api.utils.helpers import get_type, promote_to_double_precision
        from scipy.sparse import coo_matrix, csr_matrix
        from bempp_cl.api.space.space import return_compatible_representation

        domain, dual_to_range = return_compatible_representation(self.domain, self.dual_to_range)
        row_dof_count = dual_to_range.global_dof_count
        col_dof_count = domain.global_dof_count
        row_grid_dofs = dual_to_range.grid_dof_count
        col_grid_dofs = domain.grid_dof_count

        if domain.grid != dual_to_range.grid:
            types = get_type(operator_descriptor.precision)
            dtype = types.complex if operator_descriptor.is_complex else types.real
            if self.parameters.assembly.always_promote_to_double:
                dtype = promote_to_double_precision(_np.empty(0, dtype=dtype)).dtype
            return SparseDiscreteBoundaryOperator(csr_matrix((row_dof_count, col_dof_count), dtype=dtype))

        trial_local2global = domain.local2global.ravel()
        test_local2global = dual_to_range.local2global.ravel()
        trial_multipliers = domain.local_multipliers.ravel()
        test_multipliers = dual_to_range.local_multipliers.ravel()

        rows, cols, values = assemble_singular_part(
            domain.localised_space,
            dual_to_range.localised_space,
            self.parameters,
            operator_descriptor,
            device_interface,
            target_slice=kwargs.get("target_slice"),
        )
        global_rows = test_local2global[rows]
        global_cols = trial_local2global[cols]
        # The local result belongs to this assembly and is no longer needed.
        global_values = values
        global_values *= trial_multipliers[cols]
        global_values *= test_multipliers[rows]

        if self.parameters.assembly.always_promote_to_double:
            global_values = promote_to_double_precision(global_values)

        mat = coo_matrix(
            (global_values, (global_rows, global_cols)),
            shape=(row_grid_dofs, col_grid_dofs),
        ).tocsr()

        if domain.requires_dof_transformation:
            mat = mat @ domain.dof_transformation

        if dual_to_range.requires_dof_transformation:
            mat = dual_to_range.dof_transformation.T @ mat

        return SparseDiscreteBoundaryOperator(mat)


def assemble_singular_part(
    domain, dual_to_range, parameters, operator_descriptor, device_interface, target_slice=None
):
    """Actually assemble the Numba kernel."""
    from bempp_cl.api.utils.helpers import get_type
    from bempp_cl.core.dispatcher import singular_assembler_dispatcher
    import bempp_cl.api

    precision = operator_descriptor.precision
    kernel_options = operator_descriptor.options
    is_complex = operator_descriptor.is_complex

    grid = domain.grid
    order = parameters.quadrature.singular

    test_support = dual_to_range.support
    if target_slice is not None:
        test_support = _np.zeros_like(test_support)
        test_support[target_slice] = dual_to_range.support[target_slice]
    rule = _SingularQuadratureRuleInterfaceGalerkin(grid, order, test_support, domain.support)

    number_of_test_shape_functions = dual_to_range.number_of_shape_functions
    number_of_trial_shape_functions = domain.number_of_shape_functions

    [
        test_points,
        trial_points,
        quad_weights,
        test_elements,
        trial_elements,
        test_offsets,
        trial_offsets,
        weights_offsets,
        number_of_quad_points,
    ] = rule.get_arrays()

    if (device_interface == "numba" and precision == "double"
            and operator_descriptor.assembly_type == "default_scalar"
            and domain.shapeset.identifier == dual_to_range.shapeset.identifier == "p0_discontinuous"):
        from .scalar_dp0 import assemble_dp0

        values = assemble_dp0(
            operator_descriptor, domain, dual_to_range, test_points, trial_points, quad_weights,
            test_elements, trial_elements, test_offsets, trial_offsets, weights_offsets, number_of_quad_points,
        )
        if values is not None:
            return test_elements, trial_elements, values

    if is_complex:
        result_type = get_type(precision).complex
    else:
        result_type = get_type(precision).real

    # The vertex-adjacent Duffy rule has an exact test/trial exchange
    # permutation. The edge-adjacent rule does not, so retain both edge
    # directions. Reuse only blocks of the same scalar symmetric operator
    # when the reverse pair is also present in this assembly.
    keep = None
    omitted = None
    reverse = None
    nt, nr = number_of_test_shape_functions, number_of_trial_shape_functions
    symmetric = (domain.id == dual_to_range.id and nt == nr and
                 operator_descriptor.identifier in (
                     "laplace_hypersingular_boundary", "helmholtz_hypersingular_boundary",
                     "modified_helmholtz_hypersingular_boundary", "laplace_single_layer_boundary",
                     "helmholtz_single_layer_boundary", "modified_helmholtz_single_layer_boundary",
                 ))
    if symmetric and rule.index_count["vertex_adjacent"]:
        first = rule.index_count["coincident"] + rule.index_count["edge_adjacent"]
        vertex = _np.arange(first, len(test_elements))
        canonical = vertex[test_elements[vertex] < trial_elements[vertex]]
        candidates = vertex[test_elements[vertex] > trial_elements[vertex]]
        if len(canonical) and len(candidates):
            stride = _np.uint64(grid.number_of_elements)
            keys = test_elements[canonical].astype(_np.uint64)*stride + trial_elements[canonical]
            order = _np.argsort(keys)
            keys = keys[order]
            lookup = trial_elements[candidates].astype(_np.uint64)*stride + test_elements[candidates]
            positions = _np.searchsorted(keys, lookup)
            valid = positions < len(keys)
            valid[valid] &= keys[positions[valid]] == lookup[valid]
            omitted = candidates[valid]
            if len(omitted):
                reverse = canonical[order[positions[valid]]]
                keep = _np.ones(len(test_elements), dtype=bool)
                keep[omitted] = False

    if keep is None:
        assembly_args = (test_elements, trial_elements, test_offsets, trial_offsets,
                         weights_offsets, number_of_quad_points)
        count = len(test_elements)
    else:
        assembly_args = tuple(array[keep] for array in (test_elements, trial_elements, test_offsets,
                              trial_offsets, weights_offsets, number_of_quad_points))
        count = int(keep.sum())
    result = _np.zeros(nt * nr * count, dtype=result_type)

    with bempp_cl.api.Timer(message=(f"Singular assembler:{operator_descriptor.identifier}:{device_interface}")):
        singular_assembler_dispatcher(
            device_interface, operator_descriptor, grid, domain, dual_to_range,
            test_points, trial_points, quad_weights, *assembly_args, kernel_options, result,
        )

    if keep is not None:
        full = _np.empty((len(test_elements), nt, nr), dtype=result_type)
        full[keep] = result.reshape(-1, nt, nr)
        del result
        # Chunk the reconstruction to bound transient block-indexing storage.
        for first in range(0, len(omitted), 4096):
            sl = slice(first, first+4096)
            full[omitted[sl]] = full[reverse[sl]].transpose(0, 2, 1)
        result = full.ravel()

    if number_of_test_shape_functions == number_of_trial_shape_functions == 1:
        return test_elements, trial_elements, result

    # Broadcast directly into the two COO index arrays. The P4 case has
    # 225 entries per pair, so avoid any extra pair-sized repeats or tiles.
    nt, nr = number_of_test_shape_functions, number_of_trial_shape_functions
    limit = int(grid.number_of_elements) * max(nt, nr)
    dtype = _np.int32 if limit <= _np.iinfo(_np.int32).max else _np.int64
    shape = (len(test_elements), nt, nr)
    rows = test_elements.astype(dtype)[:, None] * nt + _np.arange(nt, dtype=dtype)
    cols = trial_elements.astype(dtype)[:, None] * nr + _np.arange(nr, dtype=dtype)
    i_ind = _np.broadcast_to(rows[:, :, None], shape).ravel()
    j_ind = _np.broadcast_to(cols[:, None, :], shape).ravel()

    return (i_ind, j_ind, result)


_SingularQuadratureRule = _collections.namedtuple("_QuadratureRule", "test_points trial_points weights")


@_lru_cache(maxsize=6)
def _reference_rule(order, adjacency):
    """Share immutable Duffy rules across operators, independent of grid or support."""
    rule = _SingularQuadratureRule(*_duffy_galerkin.rule(order, adjacency))
    for array in rule:
        array.flags.writeable = False
    return rule


class _SingularQuadratureRuleInterfaceGalerkin(object):
    """Interface for a singular quadrature rule."""

    def __init__(self, grid, order, test_support, trial_support):
        """Initialize singular quadrature rule."""
        self._grid = grid
        self._order = order
        self._test_indices = None
        self._trial_indices = None

        self._coincident_rule = _reference_rule(order, "coincident")

        self._edge_adjacent_rule = _reference_rule(order, "edge_adjacent")

        self._vertex_adjacent_rule = _reference_rule(order, "vertex_adjacent")

        # Iterate through the singular pairs and only add those that are
        # in the support of the space.

        self._index_count = {}

        self._coincident_indices = _np.flatnonzero(test_support * trial_support)
        self._index_count["coincident"] = len(self._coincident_indices)

        if test_support.all() and trial_support.all():
            # The offset construction only reads these arrays.
            self._edge_adjacency = grid.edge_adjacency
            self._vertex_adjacency = grid.vertex_adjacency
        else:
            def supported(pairs):
                return pairs[:, test_support[pairs[0]] & trial_support[pairs[1]]]

            self._edge_adjacency = supported(grid.edge_adjacency)
            self._vertex_adjacency = supported(grid.vertex_adjacency)

        self._index_count["edge_adjacent"] = self._edge_adjacency.shape[1]
        self._index_count["vertex_adjacent"] = self._vertex_adjacency.shape[1]

        self._index_count["all"] = (
            self._index_count["coincident"] + self._index_count["edge_adjacent"] + self._index_count["vertex_adjacent"]
        )

    @property
    def order(self):
        """Return the order."""
        return self._order

    @property
    def coincident_rule(self):
        """Return coincident rule."""
        return self._coincident_rule

    @property
    def edge_adjacent_rule(self):
        """Return edge adjacent rule."""
        return self._edge_adjacent_rule

    @property
    def vertex_adjacent_rule(self):
        """Return vertex adjacent rule."""
        return self._vertex_adjacent_rule

    @property
    def grid(self):
        """Return the grid."""
        return self._grid

    @property
    def edge_adjacency(self):
        """Return the grid edge adjacency information."""
        return self._edge_adjacency

    @property
    def vertex_adjacency(self):
        """Return vertex adjacency."""
        return self._vertex_adjacency

    @property
    def number_of_elements(self):
        """Return the number of elements of the underlying grid."""
        return self.grid.number_of_elements

    @property
    def index_count(self):
        """Return the index count."""
        return self._index_count

    @property
    def test_indices(self):
        """Return the test indicies of all singular contributions."""
        return self._test_indices

    @property
    def trial_indices(self):
        """Return the trial indicies of all singular contributions."""
        return self._trial_indices

    def number_of_points(self, adjacency):
        """Return the number of quadrature points for given adjacency."""
        return _duffy_galerkin.number_of_quadrature_points(self.order, adjacency)

    def get_arrays(self):
        """Return the arrays."""
        test_indices, trial_indices = self._vectorize_indices()
        test_points, trial_points = self._vectorize_points()
        weights = self._vectorize_weights()
        test_offsets, trial_offsets, weights_offsets = self._vectorize_offsets()
        number_of_quad_points = self._get_number_of_quad_points()

        self._test_indices = test_indices
        self._trial_indices = trial_indices

        arrays = [
            test_points,
            trial_points,
            weights,
            test_indices,
            trial_indices,
            test_offsets,
            trial_offsets,
            weights_offsets,
            number_of_quad_points,
        ]

        return arrays

    def _collect_remapped_quad_points_for_edge_adjacent_rule(self, quad_points):
        """
        Remap quad points for edge adjacent quadrature rules.

        Given a 2xN array of quadrature points, return all possible
        combinations of remapped rules, according to the following
        order
        0: edge (index 0, 1)
        1: edge (index 1, 0)
        2: edge (index 1, 2)
        3: edge (index 2, 1)
        4: edge (index 0, 2)
        5: edge (index 2, 0)
        """
        return _np.hstack(
            [
                _duffy_galerkin.remap_points_shared_edge(quad_points, 0, 1),
                _duffy_galerkin.remap_points_shared_edge(quad_points, 1, 0),
                _duffy_galerkin.remap_points_shared_edge(quad_points, 1, 2),
                _duffy_galerkin.remap_points_shared_edge(quad_points, 2, 1),
                _duffy_galerkin.remap_points_shared_edge(quad_points, 0, 2),
                _duffy_galerkin.remap_points_shared_edge(quad_points, 2, 0),
            ]
        )

    def _collect_remapped_quad_points_for_vertex_adjacent_rule(self, quad_points):
        """
        Remap quad points for vertex adjacent quadrature rules.

        Given a 2xN array of quadrature points, return all possible
        combinations of remapped rules, according to the following
        order
        0: vertex (index 0)
        1: vertex (index 1)
        2: vertex (index 2)
        """
        return _np.hstack(
            [
                _duffy_galerkin.remap_points_shared_vertex(quad_points, 0),
                _duffy_galerkin.remap_points_shared_vertex(quad_points, 1),
                _duffy_galerkin.remap_points_shared_vertex(quad_points, 2),
            ]
        )

    def _compute_edge_offsets(self):
        """Compute offsets for the edge based rule."""
        ncoincident = self.number_of_points("coincident")
        nedge_adjacent = self.number_of_points("edge_adjacent")

        # Offset values is a 3 x 3 matrix such that
        # the value (i, j) is the offset of the rule
        # associted with the (i, j) remap case,
        # where i and j are 0, 1, or 2. The diagonal
        # elements are not needed, so just set to -1.

        offset_values = _np.array([[-1, 0, 4], [1, -1, 2], [5, 3, -1]])

        edge_offsets = ncoincident + nedge_adjacent * offset_values

        return edge_offsets

    def _compute_vertex_offsets(self):
        """Compute offsets for the vertex based rules."""
        ncoincident = self.number_of_points("coincident")
        nedge_adjacent = self.number_of_points("edge_adjacent")
        nvertex_adjacent = self.number_of_points("vertex_adjacent")

        vertex_offsets = ncoincident + 6 * nedge_adjacent + nvertex_adjacent * _np.arange(3, dtype="uint32")

        return vertex_offsets

    def _vectorize_indices(self):
        """Return vector of test and trial indices for sing. integration."""
        test_indices = _np.empty(self.index_count["all"], dtype="uint32")
        trial_indices = _np.empty(self.index_count["all"], dtype="uint32")

        for array, index in zip([test_indices, trial_indices], [0, 1]):
            count = self._index_count["coincident"]
            array[:count] = self._coincident_indices

            array[count : (count + self.index_count["edge_adjacent"])] = self.edge_adjacency[index, :]

            count += self.index_count["edge_adjacent"]

            array[count:] = self.vertex_adjacency[index, :]

        return test_indices, trial_indices

    def _get_number_of_quad_points(self):
        """Compute an array of local numbers of integration points."""
        n = self.index_count["all"]
        number_of_quad_points = _np.empty(self.index_count["all"], dtype="uint32")

        number_of_quad_points[: self.index_count["coincident"]] = self.number_of_points("coincident")
        number_of_quad_points[
            self.index_count["coincident"] : (self.index_count["coincident"] + self.index_count["edge_adjacent"])
        ] = self.number_of_points("edge_adjacent")
        number_of_quad_points[n - self.index_count["vertex_adjacent"] :] = self.number_of_points("vertex_adjacent")

        return number_of_quad_points

    def _vectorize_points(self):
        """Return an array of all quadrature points for all different rules."""
        test_points = _np.hstack(
            [
                self.coincident_rule.test_points,
                self._collect_remapped_quad_points_for_edge_adjacent_rule(self.edge_adjacent_rule.test_points),
                self._collect_remapped_quad_points_for_vertex_adjacent_rule(self.vertex_adjacent_rule.test_points),
            ]
        )

        trial_points = _np.hstack(
            [
                self.coincident_rule.trial_points,
                self._collect_remapped_quad_points_for_edge_adjacent_rule(self.edge_adjacent_rule.trial_points),
                self._collect_remapped_quad_points_for_vertex_adjacent_rule(self.vertex_adjacent_rule.trial_points),
            ]
        )

        return test_points, trial_points

    def _vectorize_weights(self):
        """Vectorize the quadrature weights."""
        weights = _np.hstack(
            [
                self.coincident_rule.weights,
                self.edge_adjacent_rule.weights,
                self.vertex_adjacent_rule.weights,
            ]
        )

        return weights

    def _vectorize_offsets(self):
        """Vectorize the offsets."""
        edge_offsets = self._compute_edge_offsets()
        vertex_offsets = self._compute_vertex_offsets()

        test_offsets = _np.empty(self.index_count["all"], dtype="uint32")
        trial_offsets = _np.empty(self.index_count["all"], dtype="uint32")
        weights_offsets = _np.empty(self.index_count["all"], dtype="uint32")

        test_offsets[: self.index_count["coincident"]] = 0

        test_offsets[
            self.index_count["coincident"] : (self.index_count["coincident"] + self.index_count["edge_adjacent"])
        ] = edge_offsets[self.edge_adjacency[2, :], self.edge_adjacency[3, :]]

        test_offsets[(self.index_count["coincident"] + self.index_count["edge_adjacent"]) :] = vertex_offsets[
            self.vertex_adjacency[2, :]
        ]

        trial_offsets[: self.index_count["coincident"]] = _np.zeros(self.index_count["coincident"])

        trial_offsets[
            self.index_count["coincident"] : (self.index_count["coincident"] + self.index_count["edge_adjacent"])
        ] = edge_offsets[self.edge_adjacency[4, :], self.edge_adjacency[5, :]]

        trial_offsets[(self.index_count["coincident"] + self._index_count["edge_adjacent"]) :] = vertex_offsets[
            self.vertex_adjacency[3, :]
        ]

        weights_offsets[: self.index_count["coincident"]] = 0
        weights_offsets[
            self.index_count["coincident"] : (self.index_count["coincident"] + self.index_count["edge_adjacent"])
        ] = self.number_of_points("coincident")
        weights_offsets[(self.index_count["coincident"] + self.index_count["edge_adjacent"]) :] = self.number_of_points(
            "coincident"
        ) + self.number_of_points("edge_adjacent")

        return test_offsets, trial_offsets, weights_offsets
