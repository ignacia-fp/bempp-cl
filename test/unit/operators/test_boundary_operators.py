"""Unit tests for the dense assembler."""

import numpy as np
import pytest
import bempp_cl.api
import numpy as np
from bempp_cl.api import function_space
from bempp_cl.api.operators.boundary import (
    laplace,
    helmholtz,
    modified_helmholtz,
    maxwell,
    sparse,
)
from bempp_cl.api.assembly.boundary_operator import BoundaryOperatorWithAssembler
from bempp_cl.api.assembly.discrete_boundary_operator import DenseDiscreteBoundaryOperator
from bempp_cl.api.utils.parameters import DefaultParameters

scalar_spaces = [("DP", 0), ("DP", 1), ("DP", 2), ("DP", 3), ("DP", 4), ("P", 1), ("P", 2), ("P", 3), ("P", 4)]
div_spaces = [("RWG", 0)]
curl_spaces = [("SNC", 0)]


@pytest.mark.parametrize("operator", [sparse.identity])
@pytest.mark.parametrize("type0", scalar_spaces)
@pytest.mark.parametrize("type1", scalar_spaces)
def test_sparse_operators(operator, type0, type1):
    """Test dense assembler for the Laplace operators."""
    grid = bempp_cl.api.shapes.regular_sphere(0)
    space0 = function_space(grid, *type0)
    space1 = function_space(grid, *type1)

    op = operator(space0, space1, space1)
    op.weak_form()


def test_sparse_operator_single_precision_dtype():
    """Sparse operators should not upcast single precision through multipliers."""
    grid = bempp_cl.api.shapes.regular_sphere(0)
    space = function_space(grid, "DP", 0)

    op = sparse.identity(space, space, space, precision="single").weak_form()

    assert np.dtype(op.dtype) == np.dtype("float32")
    assert op.to_sparse().dtype == np.dtype("float32")


def test_boundary_operator_transpose_reuses_cached_weak_form():
    """Boundary-operator transpose views should reuse the forward weak form."""

    class DummyAssembler(object):
        def __init__(self):
            self.parameters = DefaultParameters()
            self.calls = 0

        def assemble(self, descriptor):
            self.calls += 1
            return DenseDiscreteBoundaryOperator(np.array([[1.0, 2.0], [3.0, 4.0]]))

    assembler = DummyAssembler()
    space = object()
    operator = BoundaryOperatorWithAssembler(space, space, space, assembler, object())

    weak_form = operator.weak_form()
    transpose = operator._transpose(space).weak_form()

    assert assembler.calls == 1
    np.testing.assert_allclose(weak_form.to_dense(), np.array([[1.0, 2.0], [3.0, 4.0]]))
    np.testing.assert_allclose(transpose.to_dense(), np.array([[1.0, 3.0], [2.0, 4.0]]))


@pytest.mark.parametrize("operator", [sparse.identity])
@pytest.mark.parametrize("type0", div_spaces)
@pytest.mark.parametrize("type1", curl_spaces)
def test_maxwell_sparse_operators(operator, type0, type1):
    """Test dense assembler for the Laplace operators."""
    grid = bempp_cl.api.shapes.regular_sphere(0)
    space0 = function_space(grid, *type0)
    space1 = function_space(grid, *type1)

    op = operator(space0, space0, space1)
    op.weak_form()


@pytest.mark.parametrize(
    "operator",
    [laplace.single_layer, laplace.double_layer, laplace.adjoint_double_layer],
)
@pytest.mark.parametrize("type0", scalar_spaces)
@pytest.mark.parametrize("type1", scalar_spaces)
def test_laplace_operators(operator, type0, type1):
    """Test dense assembler for the Laplace operators."""
    grid = bempp_cl.api.shapes.regular_sphere(0)
    space0 = function_space(grid, *type0)
    space1 = function_space(grid, *type1)

    op = operator(space0, space1, space1, assembler="dense")
    op.weak_form()


@pytest.mark.parametrize(
    ("operator", "args", "expected_dtype"),
    [
        (laplace.single_layer, (), np.dtype("float32")),
        (helmholtz.single_layer, (2.5,), np.dtype("complex64")),
    ],
)
def test_only_singular_part_single_precision_dtype(operator, args, expected_dtype):
    """Singular-only assembly should expose the requested precision."""
    grid = bempp_cl.api.shapes.regular_sphere(0)
    space = function_space(grid, "DP", 0)

    op = operator(
        space,
        space,
        space,
        *args,
        assembler="only_singular_part",
        device_interface="numba",
        precision="single",
    ).weak_form()

    assert np.dtype(op.dtype) == expected_dtype
    assert op.to_sparse().dtype == expected_dtype


@pytest.mark.parametrize(
    "operator",
    [helmholtz.single_layer, helmholtz.double_layer, helmholtz.adjoint_double_layer],
)
@pytest.mark.parametrize("wavenumber", [2.5, 2.5 + 1j])
@pytest.mark.parametrize("type0", scalar_spaces)
@pytest.mark.parametrize("type1", scalar_spaces)
def test_helmholtz_operators(operator, wavenumber, type0, type1):
    """Test dense assembler for the Helmholtz operators."""
    grid = bempp_cl.api.shapes.regular_sphere(0)
    space0 = function_space(grid, *type0)
    space1 = function_space(grid, *type1)

    op = operator(space0, space1, space1, wavenumber, assembler="dense")
    op.weak_form()


@pytest.mark.parametrize(
    "operator",
    [
        modified_helmholtz.single_layer,
        modified_helmholtz.double_layer,
        modified_helmholtz.adjoint_double_layer,
    ],
)
@pytest.mark.parametrize("wavenumber", [2.5])
@pytest.mark.parametrize("type0", scalar_spaces)
@pytest.mark.parametrize("type1", scalar_spaces)
def test_modified_helmholtz_operators(operator, wavenumber, type0, type1):
    """Test dense assembler for the modified Helmholtz operators."""
    grid = bempp_cl.api.shapes.regular_sphere(0)
    space0 = function_space(grid, *type0)
    space1 = function_space(grid, *type1)

    op = operator(space0, space1, space1, wavenumber, assembler="dense")
    op.weak_form()


def test_dense_operators_with_transformed_scalar_spaces():
    """Dense assembly should support transformed scalar spaces."""
    grid = bempp_cl.api.shapes.regular_sphere(0)
    dual0 = function_space(grid, "DUAL", 0)
    p1 = function_space(grid, "P", 1)

    laplace.single_layer(dual0, p1, dual0, assembler="dense").weak_form()
    laplace.adjoint_double_layer(dual0, dual0, p1, assembler="dense").weak_form()
    helmholtz.single_layer(dual0, p1, dual0, 1.5, assembler="dense").weak_form()
    helmholtz.adjoint_double_layer(dual0, dual0, p1, 1.5, assembler="dense").weak_form()


def test_hypersingular_operators():
    """Test the hypersingular operators."""

    grid = bempp_cl.api.shapes.regular_sphere(0)

    for degree in [1, 2, 3, 4]:
        space = function_space(grid, "P", degree)

        bempp_cl.api.operators.boundary.laplace.hypersingular(space, space, space, assembler="dense").weak_form()
        bempp_cl.api.operators.boundary.helmholtz.hypersingular(space, space, space, 1.5, assembler="dense").weak_form()
        bempp_cl.api.operators.boundary.modified_helmholtz.hypersingular(
            space, space, space, 1.5, assembler="dense"
        ).weak_form()


@pytest.mark.parametrize(
    ("operator", "args"),
    [
        (laplace.hypersingular, ()),
        (helmholtz.hypersingular, (1.5,)),
        (modified_helmholtz.hypersingular, (1.5,)),
    ],
)
@pytest.mark.parametrize("degree", [1, 2, 3, 4])
def test_hypersingular_transformed_barycentric_space_matches_manual_compression(operator, args, degree):
    """Transformed barycentric hypersingular should equal explicit compression."""
    grid = bempp_cl.api.shapes.regular_sphere(0)
    space = function_space(grid, "P", degree).barycentric_representation()
    raw_space = function_space(space.grid, "DP", degree, support_elements=space.support_elements)

    actual = operator(space, space, space, *args, assembler="dense").weak_form().to_dense()
    raw = operator(raw_space, raw_space, raw_space, *args, assembler="dense").weak_form().to_dense()

    transform = space.dof_transformation.toarray()
    expected = transform.transpose().conjugate() @ raw @ transform

    assert np.allclose(actual, expected)


@pytest.mark.parametrize(
    ("type0", "type1"),
    [[("DP", 0), ("P", 1)], [("P", 1), ("DP", 0)], [("DP", 0), ("DP", 0)]],
)
def test_hypersingular_fails_for_wrong_space(type0, type1):
    """Expected failure for wrong spaces."""
    grid = bempp_cl.api.shapes.regular_sphere(0)
    space0 = function_space(grid, *type0)
    space1 = function_space(grid, *type1)

    with pytest.raises(ValueError):
        laplace.hypersingular(space0, space1, space1, assembler="dense").weak_form()
    with pytest.raises(ValueError):
        helmholtz.hypersingular(space0, space1, space1, 1.5, assembler="dense").weak_form()
    with pytest.raises(ValueError):
        modified_helmholtz.hypersingular(space0, space1, space1, 1.5, assembler="dense").weak_form()


@pytest.mark.parametrize("operator", [maxwell.magnetic_field, maxwell.electric_field])
@pytest.mark.parametrize("wavenumber", [2.5, 2.5 + 1j])
@pytest.mark.parametrize("type0", div_spaces)
@pytest.mark.parametrize("type1", curl_spaces)
def test_maxwell_operators(operator, wavenumber, type0, type1):
    """Test dense assembler for the Maxwell operators."""
    grid = bempp_cl.api.shapes.regular_sphere(0)
    space0 = function_space(grid, *type0)
    space1 = function_space(grid, *type1)

    op = operator(space0, space0, space1, wavenumber, assembler="dense")
    op.weak_form()

    # Check that we cannot swap curl and div conforming spaces for Maxwell

    with pytest.raises(ValueError):
        op = operator(space1, space1, space0, wavenumber, assembler="dense")
