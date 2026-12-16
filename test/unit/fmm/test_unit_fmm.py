"""Unit tests for the dense assembler."""

from types import SimpleNamespace

import numpy as np
import pytest
import bempp_cl.api
from bempp_cl.api import function_space, check_for_fmm
from bempp_cl.api.operators.boundary import laplace, helmholtz


def test_kifmm_coordinate_layout_is_interleaved():
    """KiFMM expects point coordinates in row-major interleaved order."""
    from bempp_cl.api.fmm.kifmm import _to_kifmm_coordinates

    points = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    np.testing.assert_array_equal(
        _to_kifmm_coordinates(points),
        np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    )
    np.testing.assert_array_equal(
        _to_kifmm_coordinates(points.T),
        np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    )


def test_select_fmm_backend_auto_prefers_exafmm(monkeypatch):
    """Auto backend selection should prefer ExaFMM when both are available."""
    monkeypatch.setattr(bempp_cl.api, "_check_for_exafmm", lambda: True)
    monkeypatch.setattr(bempp_cl.api, "_check_for_kifmm", lambda: True)

    assert bempp_cl.api.select_fmm_backend() == "exafmm"


def test_select_fmm_backend_auto_falls_back_to_kifmm(monkeypatch):
    """Auto backend selection should fall back to KiFMM."""
    monkeypatch.setattr(bempp_cl.api, "_check_for_exafmm", lambda: False)
    monkeypatch.setattr(bempp_cl.api, "_check_for_kifmm", lambda: True)

    assert bempp_cl.api.select_fmm_backend() == "kifmm"


def test_check_for_fmm_backend_unknown():
    """Unknown FMM backend names should be rejected."""
    with pytest.raises(ValueError):
        bempp_cl.api.select_fmm_backend("unknown")


def test_kifmm_interface_accepts_single_precision_requests(monkeypatch):
    """KiFMM should accept single-precision requests while evaluating in f64 internally."""
    import ctypes as ct
    from types import SimpleNamespace
    from bempp_cl.api.fmm import kifmm as kifmm_module

    fake_pointer = ct.pointer(kifmm_module._FmmEvaluator())

    monkeypatch.setattr(kifmm_module, "_load_kifmm_library", lambda: SimpleNamespace(
        laplace_fft_f64_alloc=lambda *args: fake_pointer,
        clear=lambda *_args: None,
        attach_charges_unordered=lambda *_args: None,
        evaluate=lambda *_args: None,
        all_potentials=lambda *_args: None,
        global_indices_target_tree=lambda *_args: None,
        free_fmm_evaluator=lambda *_args: None,
    ))
    monkeypatch.setattr(
        kifmm_module.KifmmInterface,
        "_build_inverse_target_permutation",
        lambda self: np.arange(self.number_of_target_points),
    )

    interface = kifmm_module.KifmmInterface(
        np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        "laplace",
        precision="single",
    )

    assert interface._precision == "single"
    assert interface._source_coordinates.dtype == np.float64
    assert interface._target_coordinates.dtype == np.float64


def test_kifmm_interface_accepts_modified_helmholtz(monkeypatch):
    """Modified Helmholtz should use the dedicated KiFMM constructor."""
    import ctypes as ct
    from bempp_cl.api.fmm import kifmm as kifmm_module

    fake_pointer = ct.pointer(kifmm_module._ModifiedHelmholtzEvaluator())
    called = {}

    def allocate(*args):
        called["omega"] = args[4].value
        return fake_pointer

    monkeypatch.setattr(
        kifmm_module,
        "_load_kifmm_library",
        lambda: SimpleNamespace(
            modified_helmholtz_fft_f64_alloc=allocate,
            modified_helmholtz_clear=lambda *_args: None,
            modified_helmholtz_attach_charges_unordered=lambda *_args: None,
            modified_helmholtz_evaluate=lambda *_args: None,
            modified_helmholtz_all_potentials=lambda *_args: None,
            modified_helmholtz_global_indices_target_tree=lambda *_args: None,
            modified_helmholtz_free_evaluator=lambda *_args: None,
        ),
    )
    monkeypatch.setattr(
        kifmm_module.KifmmInterface,
        "_build_inverse_target_permutation",
        lambda self: np.arange(self.number_of_target_points),
    )

    interface = kifmm_module.KifmmInterface(
        np.array([[0.0, 0.0, 0.0]]),
        np.array([[1.0, 0.0, 0.0]]),
        "modified_helmholtz",
        wavenumber=2.5,
    )

    assert called["omega"] == 2.5
    assert interface._charge_dtype == np.complex128
    assert interface._potential_dtype == np.complex128


def test_create_assembler_uses_parameter_backend(monkeypatch):
    """The generic FMM assembler should respect parameters.fmm.backend."""
    from bempp_cl.api.assembly import assembler as assembler_module
    from bempp_cl.api.fmm import fmm_assembler as fmm_module
    from bempp_cl.api.utils.parameters import DefaultParameters

    params = DefaultParameters()
    params.fmm.backend = "kifmm"

    called = {}

    class DummyFmmAssembler(object):
        def __init__(self, domain, dual_to_range, parameters, backend="auto"):
            called["backend"] = backend

    monkeypatch.setattr(bempp_cl.api, "check_for_fmm", lambda backend="auto": backend == "kifmm")
    monkeypatch.setattr(fmm_module, "FmmAssembler", DummyFmmAssembler)

    assembler_module._create_assembler(
        SimpleNamespace(),
        SimpleNamespace(),
        "fmm",
        params,
    )

    assert called["backend"] == "kifmm"


def test_fmm_assembler_passes_explicit_backend_to_interface(monkeypatch):
    """Explicit backend choices should be propagated into the FMM interface."""
    from bempp_cl.api.fmm import fmm_assembler as fmm_module
    from bempp_cl.api.space import space as space_module
    from bempp_cl.api.utils.parameters import DefaultParameters

    called = {}

    def fake_get_fmm_interface(
        domain,
        dual_to_range,
        mode,
        wavenumber,
        parameters=None,
        device_interface=None,
        backend="auto",
    ):
        called["backend"] = backend
        return object()

    monkeypatch.setattr(space_module, "return_compatible_representation", lambda *args: args)
    monkeypatch.setattr(fmm_module, "get_fmm_interface", fake_get_fmm_interface)
    monkeypatch.setattr(fmm_module, "create_evaluator", lambda *args: (lambda x: x))

    domain = SimpleNamespace(
        grid=SimpleNamespace(id="domain-grid"),
        global_dof_count=2,
        is_barycentric=False,
        order=0,
    )
    dual_to_range = SimpleNamespace(
        grid=SimpleNamespace(id="dual-grid"),
        global_dof_count=3,
        is_barycentric=False,
        order=0,
    )

    assembler = fmm_module.FmmAssembler(domain, dual_to_range, DefaultParameters(), backend="kifmm")
    assembler.assemble(
        SimpleNamespace(
            identifier="laplace_single_layer_boundary",
            options=(),
            is_complex=False,
            assembly_type="default_scalar",
            precision="double",
        ),
        "numba",
        "double",
    )

    assert called["backend"] == "kifmm"


@pytest.mark.parametrize(
    ("precision", "is_complex", "expected_dtype"),
    [
        ("single", False, np.dtype("float32")),
        ("single", True, np.dtype("complex64")),
        ("double", False, np.dtype("float64")),
        ("double", True, np.dtype("complex128")),
    ],
)
def test_fmm_assembler_result_dtype_follows_descriptor(monkeypatch, precision, is_complex, expected_dtype):
    """FMM operators should expose the precision requested by their descriptor."""
    from bempp_cl.api.fmm import fmm_assembler as fmm_module
    from bempp_cl.api.space import space as space_module
    from bempp_cl.api.utils.parameters import DefaultParameters

    def fake_evaluator(_x):
        result_dtype = np.dtype("complex128") if is_complex else np.dtype("float64")
        return np.arange(3, dtype=np.float64).astype(result_dtype)

    monkeypatch.setattr(space_module, "return_compatible_representation", lambda *args: args)
    monkeypatch.setattr(fmm_module, "get_fmm_interface", lambda *args, **kwargs: object())
    monkeypatch.setattr(fmm_module, "create_evaluator", lambda *args: fake_evaluator)

    domain = SimpleNamespace(
        grid=SimpleNamespace(id="domain-grid"),
        global_dof_count=2,
        is_barycentric=False,
        order=0,
    )
    dual_to_range = SimpleNamespace(
        grid=SimpleNamespace(id="dual-grid"),
        global_dof_count=3,
        is_barycentric=False,
        order=0,
    )

    assembler = fmm_module.FmmAssembler(domain, dual_to_range, DefaultParameters(), backend="kifmm")
    operator = assembler.assemble(
        SimpleNamespace(
            identifier="laplace_single_layer_boundary",
            options=(),
            is_complex=is_complex,
            assembly_type="default_scalar",
            precision=precision,
        ),
        "numba",
        precision,
    )

    assert np.dtype(operator.dtype) == expected_dtype
    assert (operator @ np.ones(2, dtype=expected_dtype)).dtype == expected_dtype


@pytest.mark.parametrize(
    ("precision", "is_complex", "expected_dtype"),
    [
        ("single", False, np.dtype("float32")),
        ("single", True, np.dtype("complex64")),
        ("double", False, np.dtype("float64")),
        ("double", True, np.dtype("complex128")),
    ],
)
def test_fmm_potential_result_dtype_follows_descriptor(monkeypatch, precision, is_complex, expected_dtype):
    """FMM potentials should cast backend double results to the requested precision."""
    from bempp_cl.api.fmm import fmm_assembler as fmm_module
    from bempp_cl.api.utils.parameters import DefaultParameters

    def fake_evaluator(_x):
        result_dtype = np.dtype("complex128") if is_complex else np.dtype("float64")
        return np.arange(3, dtype=np.float64).astype(result_dtype).reshape(1, -1)

    monkeypatch.setattr(fmm_module, "get_fmm_potential_interface", lambda *args, **kwargs: object())
    monkeypatch.setattr(fmm_module, "create_potential_evaluator", lambda *args: fake_evaluator)

    assembler = fmm_module.FmmPotentialAssembler(
        SimpleNamespace(grid=SimpleNamespace(id="grid")),
        SimpleNamespace(
            identifier="laplace_single_layer_potential",
            options=(),
            is_complex=is_complex,
            assembly_type="default_scalar",
            precision=precision,
        ),
        np.zeros((3, 3)),
        "numba",
        DefaultParameters(),
        backend="kifmm",
    )

    assert assembler.evaluate(np.ones(2, dtype=expected_dtype)).dtype == expected_dtype


def test_fmm_assembler_scalar_transpose_matvec_swaps_spaces(monkeypatch):
    """Scalar FMM transpose matvecs should use a swapped source/target evaluator."""
    from bempp_cl.api.fmm import fmm_assembler as fmm_module
    from bempp_cl.api.space import space as space_module
    from bempp_cl.api.utils.parameters import DefaultParameters

    interface_calls = []
    evaluator_calls = []

    def fake_get_fmm_interface(
        domain,
        dual_to_range,
        mode,
        wavenumber,
        parameters=None,
        device_interface=None,
        backend="auto",
    ):
        interface_calls.append((domain.grid.id, dual_to_range.grid.id, mode, wavenumber, backend))
        return object()

    def fake_create_evaluator(descriptor, _interface, domain, dual_to_range, parameters):
        evaluator_calls.append((descriptor.identifier, tuple(descriptor.options), domain.grid.id, dual_to_range.grid.id))
        if domain.grid.id == "domain-grid":
            return lambda _x: np.zeros(3, dtype=np.float64)
        return lambda _x: np.array([11.0, 13.0], dtype=np.float64)

    monkeypatch.setattr(space_module, "return_compatible_representation", lambda *args: args)
    monkeypatch.setattr(fmm_module, "get_fmm_interface", fake_get_fmm_interface)
    monkeypatch.setattr(fmm_module, "create_evaluator", fake_create_evaluator)

    domain = SimpleNamespace(
        grid=SimpleNamespace(id="domain-grid"),
        global_dof_count=2,
        is_barycentric=False,
        order=0,
    )
    dual_to_range = SimpleNamespace(
        grid=SimpleNamespace(id="dual-grid"),
        global_dof_count=3,
        is_barycentric=False,
        order=0,
    )

    operator = fmm_module.FmmAssembler(domain, dual_to_range, DefaultParameters(), backend="kifmm").assemble(
        SimpleNamespace(
            identifier="laplace_single_layer_boundary",
            options=(),
            is_complex=False,
            assembly_type="default_scalar",
            precision="double",
            singular_part=None,
        ),
        "numba",
        "double",
    )

    expected = np.array([11.0, 13.0])
    np.testing.assert_allclose(operator.H @ np.ones(3), expected)
    np.testing.assert_allclose(operator.T @ np.ones(3), expected)

    assert interface_calls == [
        ("domain-grid", "dual-grid", "laplace", None, "kifmm"),
        ("dual-grid", "domain-grid", "laplace", None, "kifmm"),
    ]
    assert evaluator_calls[1] == ("laplace_single_layer_boundary", (), "dual-grid", "domain-grid")


def test_fmm_assembler_complex_transpose_matvec_uses_transpose_descriptor(monkeypatch):
    """Complex FMM transpose matvecs should swap to the transpose kernel family."""
    from bempp_cl.api.fmm import fmm_assembler as fmm_module
    from bempp_cl.api.space import space as space_module
    from bempp_cl.api.utils.parameters import DefaultParameters

    evaluator_calls = []

    def fake_transpose_evaluator(x):
        return np.array(
            [
                x[0] + 2j * x[1],
                x[2] - 1j * x[0],
            ],
            dtype=np.complex128,
        )

    def fake_create_evaluator(descriptor, _interface, domain, dual_to_range, parameters):
        evaluator_calls.append((descriptor.identifier, tuple(descriptor.options), domain.grid.id, dual_to_range.grid.id))
        if domain.grid.id == "domain-grid":
            return lambda _x: np.zeros(3, dtype=np.complex128)
        return fake_transpose_evaluator

    monkeypatch.setattr(space_module, "return_compatible_representation", lambda *args: args)
    monkeypatch.setattr(fmm_module, "get_fmm_interface", lambda *args, **kwargs: object())
    monkeypatch.setattr(fmm_module, "create_evaluator", fake_create_evaluator)

    domain = SimpleNamespace(
        grid=SimpleNamespace(id="domain-grid"),
        global_dof_count=2,
        is_barycentric=False,
        order=0,
    )
    dual_to_range = SimpleNamespace(
        grid=SimpleNamespace(id="dual-grid"),
        global_dof_count=3,
        is_barycentric=False,
        order=0,
    )

    operator = fmm_module.FmmAssembler(domain, dual_to_range, DefaultParameters(), backend="kifmm").assemble(
        SimpleNamespace(
            identifier="helmholtz_double_layer_boundary",
            options=[2.5, 0.75],
            is_complex=True,
            assembly_type="default_scalar",
            precision="double",
            singular_part=None,
        ),
        "numba",
        "double",
    )

    vec = np.array([1.0 + 2.0j, -0.5 + 0.25j, 3.0 - 1.0j], dtype=np.complex128)

    np.testing.assert_allclose(operator.H @ vec, np.conjugate(fake_transpose_evaluator(np.conjugate(vec))))
    np.testing.assert_allclose(operator.T @ vec, fake_transpose_evaluator(vec))
    assert evaluator_calls[1] == (
        "helmholtz_adjoint_double_layer_boundary",
        (2.5, 0.75),
        "dual-grid",
        "domain-grid",
    )


@pytest.mark.parametrize(
    "identifier",
    [
        "maxwell_electric_field_boundary",
        "maxwell_magnetic_field_boundary",
    ],
)
def test_fmm_assembler_maxwell_transpose_matvec_reuses_operator_family(monkeypatch, identifier):
    """Maxwell transpose matvecs should use the same operator family on swapped spaces."""
    from bempp_cl.api.fmm import fmm_assembler as fmm_module
    from bempp_cl.api.space import space as space_module
    from bempp_cl.api.utils.parameters import DefaultParameters

    evaluator_calls = []

    def fake_transpose_evaluator(x):
        return np.array(
            [
                x[0] + 2j * x[1],
                x[2] - 1j * x[0],
            ],
            dtype=np.complex128,
        )

    def fake_create_evaluator(descriptor, _interface, domain, dual_to_range, parameters):
        evaluator_calls.append((descriptor.identifier, tuple(descriptor.options), domain.grid.id, dual_to_range.grid.id))
        if domain.grid.id == "domain-grid":
            return lambda _x: np.zeros(3, dtype=np.complex128)
        return fake_transpose_evaluator

    monkeypatch.setattr(space_module, "return_compatible_representation", lambda *args: args)
    monkeypatch.setattr(fmm_module, "get_fmm_interface", lambda *args, **kwargs: object())
    monkeypatch.setattr(fmm_module, "create_evaluator", fake_create_evaluator)

    domain = SimpleNamespace(
        grid=SimpleNamespace(id="domain-grid"),
        global_dof_count=2,
        is_barycentric=False,
        order=0,
    )
    dual_to_range = SimpleNamespace(
        grid=SimpleNamespace(id="dual-grid"),
        global_dof_count=3,
        is_barycentric=False,
        order=0,
    )

    operator = fmm_module.FmmAssembler(domain, dual_to_range, DefaultParameters(), backend="kifmm").assemble(
        SimpleNamespace(
            identifier=identifier,
            options=[2.5, 0.75],
            is_complex=True,
            assembly_type=identifier.replace("_boundary", ""),
            precision="double",
            singular_part=None,
        ),
        "numba",
        "double",
    )

    vec = np.array([1.0 + 2.0j, -0.5 + 0.25j, 3.0 - 1.0j], dtype=np.complex128)

    np.testing.assert_allclose(operator.H @ vec, np.conjugate(fake_transpose_evaluator(np.conjugate(vec))))
    np.testing.assert_allclose(operator.T @ vec, fake_transpose_evaluator(vec))
    assert evaluator_calls[1] == (
        identifier,
        (2.5, 0.75),
        "dual-grid",
        "domain-grid",
    )


def test_laplace_single_layer(has_exafmm):
    """Test dense assembler for the Laplace operators."""
    if not has_exafmm and not check_for_fmm():
        pytest.skip("An FMM backend must be installed to run this test.")

    grid = bempp_cl.api.shapes.regular_sphere(2)
    space = function_space(grid, "DP", 0)

    op1 = laplace.single_layer(space, space, space, assembler="dense")
    op2 = laplace.single_layer(space, space, space, assembler="fmm")

    fun = bempp_cl.api.GridFunction(space, coefficients=np.random.rand(space.global_dof_count))

    assert np.allclose((op1 * fun).coefficients, (op2 * fun).coefficients)

    bempp_cl.api.clear_fmm_cache()


@pytest.mark.parametrize("wavenumber", [2.5])  # , 2.5 + 1j])
def test_helmholtz_single_layer(has_exafmm, wavenumber):
    """Test dense assembler for the Laplace operators."""
    if not has_exafmm and not check_for_fmm():
        pytest.skip("An FMM backend must be installed to run this test.")

    grid = bempp_cl.api.shapes.regular_sphere(2)
    space = function_space(grid, "DP", 0)

    op1 = helmholtz.single_layer(space, space, space, wavenumber, assembler="dense")
    op2 = helmholtz.single_layer(space, space, space, wavenumber, assembler="fmm")

    fun = bempp_cl.api.GridFunction(space, coefficients=np.random.rand(space.global_dof_count))

    assert np.allclose((op1 * fun).coefficients, (op2 * fun).coefficients)

    bempp_cl.api.clear_fmm_cache()
