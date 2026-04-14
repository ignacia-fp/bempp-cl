"""Unit tests for the dense assembler."""

import pytest
import bempp_cl.api
import numpy as np
from bempp_cl.api import function_space
from bempp_cl.api.operators.potential import laplace, helmholtz, maxwell

scalar_spaces = [("DP", 0), ("DP", 1), ("DP", 2), ("P", 1), ("P", 2)]
div_spaces = [("RWG", 0)]
curl_spaces = [("SNC", 0)]


@pytest.fixture
def points():
    return np.array([[2.0, 3.0], [2.0, 1.0], [1.0, 1.0]])


@pytest.mark.parametrize("operator", [laplace.single_layer, laplace.double_layer])
@pytest.mark.parametrize("space_type", scalar_spaces)
def test_laplace_operators(points, operator, space_type):
    """Test dense assembler for the Laplace operators."""
    grid = bempp_cl.api.shapes.regular_sphere(0)
    space = function_space(grid, *space_type)
    fun = bempp_cl.api.GridFunction(space, coefficients=np.random.rand(space.global_dof_count))

    operator(space, points).evaluate(fun)


@pytest.mark.parametrize(
    ("operator", "args", "expected_dtype"),
    [
        (laplace.single_layer, (), np.dtype("float32")),
        (helmholtz.single_layer, (2.5,), np.dtype("complex64")),
    ],
)
def test_numba_potential_single_precision_dtype(points, operator, args, expected_dtype):
    """Numba potential outputs should follow the requested precision."""
    grid = bempp_cl.api.shapes.regular_sphere(0)
    space = function_space(grid, "DP", 0)
    fun = bempp_cl.api.GridFunction(
        space, coefficients=np.random.rand(space.global_dof_count).astype(np.float32)
    )

    result = operator(
        space,
        points,
        *args,
        device_interface="numba",
        precision="single",
    ).evaluate(fun)

    assert result.dtype == expected_dtype


@pytest.mark.parametrize("operator", [helmholtz.single_layer, helmholtz.double_layer])
@pytest.mark.parametrize("space_type", scalar_spaces)
@pytest.mark.parametrize("wavenumber", [2.5, 2.5 + 1j])
def test_helmholtz_operators(points, operator, wavenumber, space_type):
    """Test dense assembler for the Helmholtz operators."""
    grid = bempp_cl.api.shapes.regular_sphere(0)
    space = function_space(grid, *space_type)
    fun = bempp_cl.api.GridFunction(space, coefficients=np.random.rand(space.global_dof_count))

    operator(space, points, wavenumber).evaluate(fun)


@pytest.mark.parametrize("operator", [maxwell.electric_field, maxwell.magnetic_field])
@pytest.mark.parametrize("space_type", div_spaces)
@pytest.mark.parametrize("wavenumber", [2.5, 2.5 + 1j])
def test_maxwell_operators(points, operator, wavenumber, space_type):
    """Test dense assembler for the Helmholtz operators."""
    grid = bempp_cl.api.shapes.regular_sphere(0)
    space = function_space(grid, *space_type)
    fun = bempp_cl.api.GridFunction(space, coefficients=np.random.rand(space.global_dof_count))

    operator(space, points, wavenumber).evaluate(fun)
