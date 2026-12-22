"""Implementation of an FMM Assembler."""

from bempp_cl.api.assembly import assembler as _assembler
import numba as _numba
import numpy as _np

_FMM_CACHE = {}
_FMM_POTENTIAL_CACHE = {}
_POINT_MAP_CACHE = {}
_NORMALS_CACHE = {}
_P1_CURL_CACHE = {}
_RWG_BASIS_CACHE = {}
_RWG_DIV_CACHE = {}


def get_mode_from_operator_identifier(identifier):
    """Get the Fmm mode from the operator identifier."""
    descriptor = identifier.split("_")[0]

    if descriptor == "laplace":
        return "laplace"
    elif descriptor == "helmholtz":
        return "helmholtz"
    elif descriptor == "modified":
        return "modified_helmholtz"
    elif descriptor == "maxwell":
        return "helmholtz"
    else:
        raise ValueError("Unknown identifier string.")


def _resolve_backend(parameters, backend="auto"):
    """Resolve the requested backend against the available FMM libraries."""
    import bempp_cl.api

    parameters = bempp_cl.api.assign_parameters(parameters)

    if backend in (None, "auto", "fmm"):
        backend = parameters.fmm.backend

    return bempp_cl.api.select_fmm_backend(backend)


def _operator_result_dtype(operator_descriptor):
    """Return the externally visible dtype for an operator descriptor."""
    from bempp_cl.api.utils.helpers import get_type

    types = get_type(operator_descriptor.precision)
    return types.complex if operator_descriptor.is_complex else types.real


def _get_wavenumber(mode, options):
    """Return the physical wavenumber for an FMM mode/options pair."""
    if mode == "laplace":
        return None
    if mode == "helmholtz":
        return options[0] + 1j * options[1]
    if mode == "modified_helmholtz":
        return options[0]
    raise ValueError(f"Unknown value {mode} for `mode`.")


def _transpose_identifier(identifier):
    """Return the identifier of the transposed boundary operator."""
    if "maxwell_electric_field" in identifier or "maxwell_magnetic_field" in identifier:
        return identifier
    if "adjoint_double_layer" in identifier:
        return identifier.replace("adjoint_double_layer", "double_layer", 1)
    if "double_layer" in identifier:
        return identifier.replace("double_layer", "adjoint_double_layer", 1)
    if "single_layer" in identifier or "hypersingular" in identifier:
        return identifier
    raise NotImplementedError(f"FMM transpose matvec is not implemented for '{identifier}'.")


class _WeakFormView(object):
    """Minimal boundary-operator wrapper exposing a fixed weak form."""

    def __init__(self, weak_form):
        """Store the weak form."""
        self._weak_form = weak_form

    def weak_form(self):
        """Return the stored weak form."""
        return self._weak_form


def _replace_descriptor(operator_descriptor, **kwargs):
    """Return a descriptor-like object with updated fields."""
    if hasattr(operator_descriptor, "_replace"):
        return operator_descriptor._replace(**kwargs)

    values = dict(operator_descriptor.__dict__)
    values.update(kwargs)
    return type(operator_descriptor)(**values)


def get_fmm_interface(domain, dual_to_range, mode, wavenumber, parameters=None, device_interface=None, backend="auto"):
    """Get an Fmm instance."""
    global _FMM_CACHE

    import bempp_cl.api

    parameters = bempp_cl.api.assign_parameters(parameters)
    backend = _resolve_backend(parameters, backend)

    from bempp_cl.api.fmm.tetraleaf import tetraleaf_cache_key

    key = (
        backend,
        tetraleaf_cache_key(parameters) if backend == "tetraleaf" else None,
        getattr(parameters.fmm, "kifmm_precision", "double"),
        domain.grid.id,
        dual_to_range.grid.id,
        mode,
        wavenumber,
        parameters.fmm.expansion_order,
        parameters.fmm.ncrit,
        parameters.quadrature.regular,
        getattr(parameters.fmm, "kifmm_prune_empty", False),
        device_interface,
        bempp_cl.api.GLOBAL_PARAMETERS.fmm.near_field_representation,
    )

    interface = _FMM_CACHE.get(key, None)

    if interface is None:
        if backend == "exafmm":
            from bempp_cl.api.fmm.exafmm import ExafmmInterface as InterfaceClass
        elif backend == "kifmm":
            from bempp_cl.api.fmm.kifmm import KifmmInterface as InterfaceClass
        elif backend == "tetraleaf":
            from bempp_cl.api.fmm.tetraleaf import TetraleafInterface as InterfaceClass
        else:
            raise ValueError(f"Unknown FMM backend '{backend}'.")

        interface = InterfaceClass.from_grid(
            domain.grid,
            mode,
            wavenumber=wavenumber,
            target_grid=dual_to_range.grid,
            parameters=parameters,
            device_interface=device_interface,
        )
        _FMM_CACHE[key] = interface
    else:
        bempp_cl.api.log("Using cached Fmm Interface.", level="debug")

    return interface


def get_fmm_potential_interface(space, points, mode, wavenumber, parameters=None, backend="auto"):
    """Get an Fmm potential instance."""
    global _FMM_POTENTIAL_CACHE

    import bempp_cl.api

    parameters = bempp_cl.api.assign_parameters(parameters)
    backend = _resolve_backend(parameters, backend)
    points_hash = hash(points.data.tobytes())

    from bempp_cl.api.fmm.tetraleaf import tetraleaf_cache_key

    key = (backend, tetraleaf_cache_key(parameters) if backend == "tetraleaf" else None,
           getattr(parameters.fmm, "kifmm_precision", "double"), space.grid.id, points_hash, mode, wavenumber, parameters.fmm.expansion_order,
           parameters.fmm.ncrit, parameters.quadrature.regular)

    interface = _FMM_POTENTIAL_CACHE.get(key, None)

    if interface is None:
        if backend == "exafmm":
            from bempp_cl.api.fmm.exafmm import ExafmmInterface as InterfaceClass
        elif backend == "kifmm":
            from bempp_cl.api.fmm.kifmm import KifmmInterface as InterfaceClass
        elif backend == "tetraleaf":
            from bempp_cl.api.fmm.tetraleaf import TetraleafInterface as InterfaceClass
        else:
            raise ValueError(f"Unknown FMM backend '{backend}'.")

        quadrature_order = parameters.quadrature.regular

        interface = InterfaceClass(
            space.grid.map_to_point_cloud(quadrature_order, precision="double"),
            points.T,
            mode,
            wavenumber,
            parameters.fmm.depth,
            parameters.fmm.expansion_order,
            parameters.fmm.ncrit,
            **({"native_precision": getattr(parameters.fmm, "kifmm_precision", "double")} if backend in ("kifmm", "tetraleaf") else {}),
            **(InterfaceClass._backend_options(parameters) if backend == "tetraleaf" else {}),
        )
        _FMM_POTENTIAL_CACHE[key] = interface
    else:
        bempp_cl.api.log("Using cached Fmm Interface.", level="debug")

    return interface


def get_space_map_to_points(space, quadrature_order, return_transpose=False):
    """Get a cached map from space coefficients to quadrature points."""
    global _POINT_MAP_CACHE

    key = (space.id, quadrature_order, return_transpose)
    result = _POINT_MAP_CACHE.get(key, None)

    if result is None:
        # These real quadrature maps are transposes of one another. Share
        # the underlying sparse data and the DOF transformations.
        other = _POINT_MAP_CACHE.get((space.id, quadrature_order, not return_transpose))
        if other is None:
            result = space.map_to_points(quadrature_order, return_transpose=return_transpose)
        else:
            result = other.T
        _POINT_MAP_CACHE[key] = result

    return result


def create_evaluator(operator_descriptor, fmm_interface, domain, dual_to_range, parameters):
    """Return an Fmm evaluator for the requested kernel."""
    if operator_descriptor.assembly_type == "default_scalar":
        return make_default_scalar(operator_descriptor, fmm_interface, domain, dual_to_range, parameters)
    if operator_descriptor.assembly_type.split("_")[-1] == "hypersingular":
        return make_scalar_hypersingular(operator_descriptor, fmm_interface, domain, dual_to_range, parameters)
    if operator_descriptor.assembly_type == "maxwell_electric_field":
        return make_maxwell_electric_field_boundary(
            operator_descriptor, fmm_interface, domain, dual_to_range, parameters
        )
    if operator_descriptor.assembly_type == "maxwell_magnetic_field":
        return make_maxwell_magnetic_field_boundary(
            operator_descriptor, fmm_interface, domain, dual_to_range, parameters
        )


def create_potential_evaluator(operator_descriptor, fmm_interface, space, parameters):
    """Select an Fmm Potential Evaluator."""
    if operator_descriptor.assembly_type == "default_scalar":
        return make_default_scalar_potential(operator_descriptor, fmm_interface, space, parameters)
    elif operator_descriptor.assembly_type == "maxwell_electric_field":
        return make_maxwell_electric_field_potential(operator_descriptor, fmm_interface, space, parameters)
    elif operator_descriptor.assembly_type == "maxwell_magnetic_field":
        return make_maxwell_magnetic_field_potential(operator_descriptor, fmm_interface, space, parameters)
    else:
        raise ValueError("Unknown descriptor.")


class FmmPotentialAssembler(object):
    """Potential assembler for FMM."""

    def __init__(self, space, operator_descriptor, points, device_interface, parameters, backend="auto"):
        """Initialise FMM Potential Assembler."""
        if "_far_field_" in operator_descriptor.identifier:
            # A direction on the unit sphere is not a physical target point.
            raise NotImplementedError("Far-field patterns require assembler='dense'.")
        mode = get_mode_from_operator_identifier(operator_descriptor.identifier)

        if mode == "laplace":
            wavenumber = None
        elif mode == "helmholtz":
            wavenumber = operator_descriptor.options[0] + 1j * operator_descriptor.options[1]
        elif mode == "modified_helmholtz":
            wavenumber = operator_descriptor.options[0]
        else:
            raise ValueError(f"Unknown value {mode} for `mode`.")

        fmm_potential_interface = get_fmm_potential_interface(
            space, points, mode, wavenumber, parameters=parameters, backend=backend
        )
        self._evaluator = create_potential_evaluator(operator_descriptor, fmm_potential_interface, space, parameters)
        self._dtype = _operator_result_dtype(operator_descriptor)

    def evaluate(self, x):
        """Actually evaluate the potential."""
        return self._evaluator(x).astype(self._dtype, copy=False)


class FmmAssembler(_assembler.AssemblerBase):
    """Assembler for Fmm."""

    # pylint: disable=useless-super-delegation
    def __init__(self, domain, dual_to_range, parameters, backend="auto"):
        """Create an Fmm assembler instance."""
        super().__init__(domain, dual_to_range, parameters)

        # self._source_map = domain.map_to_points(parameters.quadrature.regular)
        # self._target_map = dual_to_range.map_to_points(
        # parameters.quadrature.regular, return_transpose=True
        # )

        self.dtype = None
        self._evaluator = None
        self._transpose_evaluator = None
        self._actual_domain = None
        self._actual_dual_to_range = None
        self._operator_descriptor = None
        self._device_interface = None
        self.shape = (dual_to_range.global_dof_count, domain.global_dof_count)
        self._backend = backend

    def assemble(self, operator_descriptor, device_interface, precision, *args, **kwargs):
        """Actually assemble."""
        from bempp_cl.api.space.space import return_compatible_representation
        from bempp_cl.api.assembly.discrete_boundary_operator import (
            GenericDiscreteBoundaryOperator,
        )

        actual_domain, actual_dual_to_range = return_compatible_representation(self.domain, self.dual_to_range)
        self._actual_domain = actual_domain
        self._actual_dual_to_range = actual_dual_to_range
        self._operator_descriptor = operator_descriptor
        self._device_interface = device_interface
        self._transpose_evaluator = None

        mode = get_mode_from_operator_identifier(operator_descriptor.identifier)
        wavenumber = _get_wavenumber(mode, operator_descriptor.options)

        fmm_interface = get_fmm_interface(
            actual_domain,
            actual_dual_to_range,
            mode,
            wavenumber,
            self.parameters,
            device_interface,
            backend=self._backend,
        )

        self._evaluator = create_evaluator(
            operator_descriptor,
            fmm_interface,
            actual_domain,
            actual_dual_to_range,
            self.parameters,
        )

        self.dtype = _operator_result_dtype(operator_descriptor)
        # The modified Helmholtz matrix is real, but the native KiFMM
        # evaluator propagates both parts of a complex charge in one pass.
        self.supports_complex_charges = (
            mode == "modified_helmholtz" and _resolve_backend(self.parameters, self._backend) in ("kifmm", "tetraleaf")
        )

        self.apply_columns = self.apply_adjoint_columns = None
        batch = getattr(self._evaluator, "batch", None)
        if batch is not None:
            self.apply_columns = lambda x: batch(x).astype(self._action_dtype(x), copy=False)
            self.apply_adjoint_columns = self._apply_adjoint_columns
        return GenericDiscreteBoundaryOperator(self)

    def _action_dtype(self, x):
        if self.supports_complex_charges and _np.iscomplexobj(x):
            return _np.promote_types(self.dtype, _np.complex64)
        return self.dtype

    def matvec(self, x):
        """Perform a matvec."""
        ndim = len(x.shape)

        if ndim > 2:
            raise ValueError("x must have shape (N, ) or (N, 1), where N is number of elements.")

        result = self._evaluator(x.ravel()).astype(self._action_dtype(x), copy=False)

        if ndim == 1:
            return result
        else:
            return result.reshape([-1, 1])

    def _create_transpose_evaluator(self):
        """Create and cache an evaluator for transposed matvecs."""
        if self._operator_descriptor.assembly_type not in (
            "default_scalar",
            "maxwell_electric_field",
            "maxwell_magnetic_field",
        ) and (
            self._operator_descriptor.assembly_type.split("_")[-1] != "hypersingular"
        ):
            raise NotImplementedError(
                f"FMM transpose matvec is not implemented for assembly type '{self._operator_descriptor.assembly_type}'."
            )

        transpose_identifier = _transpose_identifier(self._operator_descriptor.identifier)
        transpose_options = self._operator_descriptor.options
        transpose_mode = get_mode_from_operator_identifier(transpose_identifier)
        transpose_wavenumber = _get_wavenumber(transpose_mode, transpose_options)
        transpose_singular_part = None
        if self._operator_descriptor.singular_part is not None:
            transpose_singular_part = _WeakFormView(self._operator_descriptor.singular_part.weak_form().transpose())

        transpose_descriptor = _replace_descriptor(
            self._operator_descriptor,
            identifier=transpose_identifier,
            options=transpose_options,
            singular_part=transpose_singular_part,
        )

        transpose_interface = get_fmm_interface(
            self._actual_dual_to_range,
            self._actual_domain,
            transpose_mode,
            transpose_wavenumber,
            self.parameters,
            self._device_interface,
            backend=self._backend,
        )

        return create_evaluator(
            transpose_descriptor,
            transpose_interface,
            self._actual_dual_to_range,
            self._actual_domain,
            self.parameters,
        )

    def _apply_adjoint_columns(self, x):
        if self._transpose_evaluator is None:
            self._transpose_evaluator = self._create_transpose_evaluator()
        batch = getattr(self._transpose_evaluator, "batch", None)
        if batch is None:
            return _np.column_stack([self.rmatvec(v) for v in x.T])
        return batch(x, adjoint=True).astype(self._action_dtype(x), copy=False)

    def rmatvec(self, x):
        """Perform a Hermitian-adjoint matvec."""
        ndim = len(x.shape)

        if ndim > 2:
            raise ValueError("x must have shape (N, ) or (N, 1), where N is number of elements.")

        if self._transpose_evaluator is None:
            self._transpose_evaluator = self._create_transpose_evaluator()

        result = _np.conjugate(self._transpose_evaluator(_np.conjugate(x.ravel()))).astype(
            self._action_dtype(x), copy=False
        )

        if ndim == 1:
            return result
        else:
            return result.reshape([-1, 1])


def _potential_values(interface, charges):
    """Use a value-only application when supported by the current backend."""
    evaluate = getattr(interface, "evaluate_values", None)
    if evaluate is not None:
        return evaluate(charges)
    return interface.evaluate(charges)[:, 0]


def make_scalar_hypersingular(operator_descriptor, fmm_interface, domain, dual_to_range, parameters):
    """Create an evaluator for scalar hypersingular operators."""
    import bempp_cl.api
    from bempp_cl.api.integration.triangle_gauss import get_number_of_quad_points

    order = parameters.quadrature.regular
    npoints = get_number_of_quad_points(order)

    source_map = get_space_map_to_points(domain, order)
    target_map = get_space_map_to_points(
        dual_to_range,
        order,
        return_transpose=True,
    )

    singular_part = operator_descriptor.singular_part.weak_form().to_sparse()

    source_normals = get_normals(domain, npoints)
    target_normals = get_normals(dual_to_range, npoints)

    source_curls, source_curls_trans = compute_surface_curl_transformation(domain, order)

    if dual_to_range == domain:
        target_curls, target_curls_trans = source_curls, source_curls_trans
    else:
        target_curls, target_curls_trans = compute_surface_curl_transformation(dual_to_range, order)

    def components(x, include_normals):
        charges = [curl @ x for curl in source_curls]
        if include_normals:
            transformed = source_map @ x
            charges.extend(source_normals[:, i] * transformed for i in range(3))
        batch = getattr(fmm_interface, "evaluate_batch", None)
        if batch is None:
            values = [_potential_values(fmm_interface, density) for density in charges]
        else:
            values = batch(charges)
        curls = sum(target_curls_trans[i] @ values[i] for i in range(3))
        if not include_normals:
            return curls, None
        normal_product = sum(target_normals[:, i] * values[i+3] for i in range(3))
        return curls, target_map @ normal_product

    def evaluate_laplace_hypersingular(x):
        curls, _ = components(x, False)
        return curls + singular_part @ x

    def evaluate_helmholtz_hypersingular(x):
        wavenumber = operator_descriptor.options[0] + 1j * operator_descriptor.options[1]
        curls, mass = components(x, True)
        return curls - wavenumber * wavenumber * mass + singular_part @ x

    def evaluate_modified_helmholtz_hypersingular(x):
        wavenumber = operator_descriptor.options[0]
        curls, mass = components(x, True)
        return curls + wavenumber * wavenumber * mass + singular_part @ x

    if operator_descriptor.identifier == "laplace_hypersingular_boundary":
        return evaluate_laplace_hypersingular

    if operator_descriptor.identifier == "helmholtz_hypersingular_boundary":
        return evaluate_helmholtz_hypersingular

    if operator_descriptor.identifier == "modified_helmholtz_hypersingular_boundary":
        return evaluate_modified_helmholtz_hypersingular


def make_default_scalar(operator_descriptor, fmm_interface, domain, dual_to_range, parameters):
    """Create an evaluator for scalar operators."""
    import bempp_cl.api
    from bempp_cl.api.integration.triangle_gauss import get_number_of_quad_points

    order = parameters.quadrature.regular
    npoints = get_number_of_quad_points(order)

    source_map = get_space_map_to_points(domain, order)
    target_map = get_space_map_to_points(
        dual_to_range,
        order,
        return_transpose=True,
    )

    singular_part = operator_descriptor.singular_part.weak_form().to_sparse()

    if "adjoint_double_layer" in operator_descriptor.identifier:
        target_normals = get_normals(dual_to_range, npoints)
    elif "double_layer" in operator_descriptor.identifier:
        source_normals = get_normals(domain, npoints)

    def evaluate_single_layer(x):
        """Actually evaluate single layer."""
        x_transformed = source_map @ x
        fmm_res = _potential_values(fmm_interface, x_transformed)
        return target_map @ fmm_res + singular_part @ x

    if (getattr(fmm_interface, "batch_size", 1) > 1
            and getattr(fmm_interface, "_batch_into", None) is not None):
        def apply_columns(x, adjoint=False):
            # Bound quadrature-sized work arrays even for a large block of probes.
            width = fmm_interface.batch_size
            out = _np.empty((target_map.shape[0], x.shape[1]),
                            dtype=_np.result_type(x.dtype, singular_part.dtype, _np.float64))
            for begin in range(0, x.shape[1], width):
                sl = slice(begin, begin+width)
                block = x[:, sl].conj() if adjoint else x[:, sl]
                projected = (source_map @ block).T
                values = fmm_interface.evaluate_batch(projected)
                result = target_map @ values.T + singular_part @ block
                out[:, sl] = result.conj() if adjoint else result
            return out

        evaluate_single_layer.batch = apply_columns

    def evaluate_adjoint_double_layer(x):
        """Actually evaluate adjoint double layer."""
        x_transformed = source_map @ x
        grad_values = fmm_interface.evaluate(x_transformed)
        fmm_res = (
            target_normals[:, 0] * grad_values[:, 1]
            + target_normals[:, 1] * grad_values[:, 2]
            + target_normals[:, 2] * grad_values[:, 3]
        )
        return target_map @ fmm_res + singular_part @ x

    def evaluate_double_layer(x):
        """Actually evaluate double layer."""
        x_transformed = source_map @ x

        dipoles = getattr(fmm_interface, "evaluate_dipoles", None)
        if dipoles is not None:
            return target_map @ dipoles(x_transformed, source_normals) + singular_part @ x

        fmm_res1 = fmm_interface.evaluate(source_normals[:, 0] * x_transformed)[:, 1]
        fmm_res2 = fmm_interface.evaluate(source_normals[:, 1] * x_transformed)[:, 2]
        fmm_res3 = fmm_interface.evaluate(source_normals[:, 2] * x_transformed)[:, 3]

        fmm_res = -(fmm_res1 + fmm_res2 + fmm_res3)

        return target_map @ fmm_res + singular_part @ x

    if "single" in operator_descriptor.identifier:
        return evaluate_single_layer
    elif "adjoint_double" in operator_descriptor.identifier:
        return evaluate_adjoint_double_layer
    elif "double" in operator_descriptor.identifier:
        return evaluate_double_layer
    else:
        raise ValueError("Could not recognise identifier string.")


def get_normals(space, npoints):
    """Get the normal vectors on the quadrature points."""
    import numpy as np

    global _NORMALS_CACHE

    key = (space.id, npoints)
    normals = _NORMALS_CACHE.get(key, None)
    if normals is not None:
        return normals

    grid = space.grid
    normals = np.repeat(grid.normals * space.normal_multipliers[:, None], npoints, axis=0)
    _NORMALS_CACHE[key] = normals
    return normals


def compute_surface_curl_transformation(space, quadrature_order):
    """
    Compute the transformation of scalar space coefficients to surface curl values.

    Returns two lists, curl_transforms and curl_transforms_transpose. The jth matrix
    in curl_transforms is the map from scalar function space coefficients to the jth
    component of the surface curl evaluated at the quadrature points, multiplied with the
    quadrature weights and integration element. The list curl_transforms_transpose contains
    the transpose of these matrices.
    """
    from bempp_cl.api.integration.triangle_gauss import rule
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import aslinearoperator

    global _P1_CURL_CACHE

    key = (space.id, quadrature_order)
    result = _P1_CURL_CACHE.get(key, None)
    if result is not None:
        return result

    grid_data = space.grid.data("double")
    number_of_elements = space.grid.number_of_elements
    quad_points, weights = rule(quadrature_order)
    npoints = len(weights)
    localised_space = space.localised_space
    dof_count = localised_space.grid_dof_count

    data, iind, jind = compute_surface_curl_transformation_impl(
        grid_data,
        localised_space.local2global,
        localised_space.local_multipliers,
        localised_space.normal_multipliers,
        space.support_elements,
        space.numba_surface_gradient,
        space.shapeset.gradient,
        quad_points,
        weights,
        space.number_of_shape_functions,
    )

    curl_transforms = []
    curl_transforms_transpose = []

    for index in range(3):
        curl_transforms.append(
            aslinearoperator(
                coo_matrix(
                    (data[index, :], (iind, jind)),
                    shape=(npoints * number_of_elements, dof_count),
                ).tocsr()
            )
            @ aslinearoperator(space.map_to_localised_space)
            @ aslinearoperator(space.dof_transformation)
        )
        curl_transforms_transpose.append(
            aslinearoperator(space.dof_transformation.T)
            @ aslinearoperator(space.map_to_localised_space.T)
            @ aslinearoperator(
                coo_matrix(
                    (data[index, :], (jind, iind)),
                    shape=(dof_count, npoints * number_of_elements),
                ).tocsr()
            )
        )

    result = (curl_transforms, curl_transforms_transpose)
    _P1_CURL_CACHE[key] = result
    return result


@_numba.njit
def compute_surface_curl_transformation_impl(
    grid_data,
    local2global,
    local_multipliers,
    normal_multipliers,
    support_elements,
    numba_surface_gradient,
    shape_gradient,
    quad_points,
    weights,
    number_of_shape_functions,
):
    """Implement the curl transformation."""
    number_of_quad_points = quad_points.shape[1]
    number_of_support_elements = len(support_elements)

    nlocal = number_of_shape_functions * number_of_quad_points

    data = _np.empty((3, nlocal * number_of_support_elements), dtype=_np.float64)
    jind = _np.empty(nlocal * number_of_support_elements, dtype=_np.int64)
    iind = _np.empty(nlocal * number_of_support_elements, dtype=_np.int64)

    count = 0

    for element in support_elements:
        surface_gradients = numba_surface_gradient(
            element,
            shape_gradient,
            quad_points,
            grid_data,
            local_multipliers,
            normal_multipliers,
        )
        normal = grid_data.normals[element] * normal_multipliers[element]

        for function_index in range(number_of_shape_functions):
            for point_index in range(number_of_quad_points):
                grad0 = surface_gradients[0, 0, function_index, point_index]
                grad1 = surface_gradients[0, 1, function_index, point_index]
                grad2 = surface_gradients[0, 2, function_index, point_index]

                data[0, count] = (
                    (normal[1] * grad2 - normal[2] * grad1)
                    * weights[point_index]
                    * grid_data.integration_elements[element]
                )
                data[1, count] = (
                    (normal[2] * grad0 - normal[0] * grad2)
                    * weights[point_index]
                    * grid_data.integration_elements[element]
                )
                data[2, count] = (
                    (normal[0] * grad1 - normal[1] * grad0)
                    * weights[point_index]
                    * grid_data.integration_elements[element]
                )
                iind[count] = number_of_quad_points * element + point_index
                jind[count] = local2global[element, function_index]
                count += 1

    return (data, iind, jind)


def compute_p1_curl_transformation(space, quadrature_order):
    """Backward-compatible wrapper for the generic scalar curl transformation."""
    return compute_surface_curl_transformation(space, quadrature_order)


def compute_rwg_basis_transform(space, quadrature_order):
    """Compute the transformation matrices for RWG basis functions."""
    from bempp_cl.api.integration.triangle_gauss import rule
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import aslinearoperator
    from bempp_cl.api.space.shapesets import _rwg0_shapeset_evaluate
    from bempp_cl.api.space.maxwell_spaces import _numba_rwg0_evaluate

    global _RWG_BASIS_CACHE

    key = (space.id, quadrature_order)
    result = _RWG_BASIS_CACHE.get(key, None)
    if result is not None:
        return result

    grid_data = space.grid.data("double")
    number_of_elements = space.grid.number_of_elements
    quad_points, weights = rule(quadrature_order)
    npoints = len(weights)
    dof_count = space.localised_space.grid_dof_count

    shapeset_evaluate = _rwg0_shapeset_evaluate
    basis_eval = _numba_rwg0_evaluate

    data, iind, jind = compute_rwg_basis_transform_impl(
        grid_data,
        shapeset_evaluate,
        basis_eval,
        space.support_elements,
        space.localised_space.local_multipliers,
        space.normal_multipliers,
        quad_points,
        weights,
    )

    basis_transforms = []
    basis_transforms_transpose = []

    for index in range(3):
        basis_transforms.append(
            aslinearoperator(
                coo_matrix(
                    (data[index, :], (iind, jind)),
                    shape=(npoints * number_of_elements, dof_count),
                ).tocsr()
            )
            @ aslinearoperator(space.map_to_localised_space)
            @ aslinearoperator(space.dof_transformation)
        )
        basis_transforms_transpose.append(
            aslinearoperator(space.dof_transformation.T)
            @ aslinearoperator(space.map_to_localised_space.T)
            @ aslinearoperator(
                coo_matrix(
                    (data[index, :], (jind, iind)),
                    shape=(dof_count, npoints * number_of_elements),
                ).tocsr()
            )
        )

    result = (basis_transforms, basis_transforms_transpose)
    _RWG_BASIS_CACHE[key] = result
    return result


@_numba.njit
def compute_rwg_basis_transform_impl(
    grid_data,
    shapeset_evaluate,
    basis_evaluate,
    support_elements,
    local_multipliers,
    normal_multipliers,
    quad_points,
    weights,
):
    """Implement the RWG basis transformation."""
    number_of_quad_points = quad_points.shape[1]
    number_of_support_elements = len(support_elements)

    nlocal = 3 * number_of_quad_points

    data = _np.empty((3, nlocal * number_of_support_elements), dtype=_np.float64)
    jind = _np.empty(nlocal * number_of_support_elements, dtype=_np.int64)
    iind = _np.empty(nlocal * number_of_support_elements, dtype=_np.int64)
    basis_values = _np.empty((3, 3, number_of_quad_points), dtype=_np.float64)

    for element_index, element in enumerate(support_elements):
        basis_values = basis_evaluate(
            element,
            shapeset_evaluate,
            quad_points,
            grid_data,
            local_multipliers,
            normal_multipliers,
        )
        for function_index in range(3):
            for point_index in range(number_of_quad_points):
                index = nlocal * element_index + function_index * number_of_quad_points + point_index
                data[:, index] = basis_values[:, function_index, point_index] * (
                    weights[point_index] * grid_data.integration_elements[element]
                )
                iind[index] = number_of_quad_points * element_index + point_index
                jind[index] = 3 * element_index + function_index

    return (data, iind, jind)


def compute_rwg_div_transform(space, quadrature_order):
    """Compute the div transformation matrices for RWG basis functions."""
    from bempp_cl.api.integration.triangle_gauss import rule
    from bempp_cl.api.space.shapesets import _rwg0_shapeset_evaluate
    from bempp_cl.api.space.maxwell_spaces import _numba_rwg0_evaluate
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import aslinearoperator

    global _RWG_DIV_CACHE

    key = (space.id, quadrature_order)
    result = _RWG_DIV_CACHE.get(key, None)
    if result is not None:
        return result

    grid_data = space.grid.data("double")
    number_of_elements = space.grid.number_of_elements
    quad_points, weights = rule(quadrature_order)
    npoints = len(weights)
    dof_count = space.localised_space.grid_dof_count

    shapeset_evaluate = _rwg0_shapeset_evaluate
    basis_eval = _numba_rwg0_evaluate

    data, iind, jind = compute_rwg_div_transform_impl(
        grid_data,
        shapeset_evaluate,
        basis_eval,
        space.support_elements,
        space.localised_space.local_multipliers,
        space.normal_multipliers,
        quad_points,
        weights,
    )

    result = (
        aslinearoperator(
            coo_matrix(
                (data, (iind, jind)),
                shape=(npoints * number_of_elements, dof_count),
            ).tocsr()
        )
        @ aslinearoperator(space.map_to_localised_space)
        @ aslinearoperator(space.dof_transformation),
        aslinearoperator(space.dof_transformation.T)
        @ aslinearoperator(space.map_to_localised_space.T)
        @ aslinearoperator(
            coo_matrix(
                (data, (jind, iind)),
                shape=(dof_count, npoints * number_of_elements),
            ).tocsr()
        ),
    )
    _RWG_DIV_CACHE[key] = result
    return result


@_numba.njit
def compute_rwg_div_transform_impl(
    grid_data,
    shapeset_evaluate,
    basis_evaluate,
    support_elements,
    local_multipliers,
    normal_multipliers,
    quad_points,
    weights,
):
    """Implement the RWG basis div transformation."""
    number_of_quad_points = quad_points.shape[1]
    number_of_support_elements = len(support_elements)

    nlocal = 3 * number_of_quad_points

    data = _np.empty(nlocal * number_of_support_elements, dtype=_np.float64)
    jind = _np.empty(nlocal * number_of_support_elements, dtype=_np.int64)
    iind = _np.empty(nlocal * number_of_support_elements, dtype=_np.int64)

    for element_index, element in enumerate(support_elements):
        edge_lengths = _np.empty(3, dtype=_np.float64)
        edge_lengths[0] = _np.linalg.norm(
            grid_data.vertices[:, grid_data.elements[0, element]]
            - grid_data.vertices[:, grid_data.elements[1, element]]
        )
        edge_lengths[1] = _np.linalg.norm(
            grid_data.vertices[:, grid_data.elements[2, element]]
            - grid_data.vertices[:, grid_data.elements[0, element]]
        )
        edge_lengths[2] = _np.linalg.norm(
            grid_data.vertices[:, grid_data.elements[1, element]]
            - grid_data.vertices[:, grid_data.elements[2, element]]
        )

        for function_index in range(3):
            for point_index in range(number_of_quad_points):
                index = nlocal * element_index + function_index * number_of_quad_points + point_index
                data[index] = 2.0 * edge_lengths[function_index] * (weights[point_index])
                iind[index] = number_of_quad_points * element_index + point_index
                jind[index] = 3 * element_index + function_index

    return (data, iind, jind)


def make_default_scalar_potential(operator_descriptor, fmm_interface, space, parameters):
    """Make a scalar potential operator."""
    import bempp_cl.api
    from bempp_cl.api.integration.triangle_gauss import get_number_of_quad_points

    order = parameters.quadrature.regular
    npoints = get_number_of_quad_points(order)
    source_map = get_space_map_to_points(space, order)
    source_normals = get_normals(space, npoints)

    def evaluate_single_layer(x):
        """Evaluate the single-layer operator."""
        return _potential_values(fmm_interface, source_map @ x)[None, :]

    def evaluate_double_layer(x):
        """Evaluate the double-layer operator."""
        x_transformed = source_map @ x

        dipoles = getattr(fmm_interface, "evaluate_dipoles", None)
        if dipoles is not None:
            return dipoles(x_transformed, source_normals).reshape(1, -1)

        fmm0 = fmm_interface.evaluate(source_normals[:, 0] * x_transformed)[:, 1]
        fmm1 = fmm_interface.evaluate(source_normals[:, 1] * x_transformed)[:, 2]
        fmm2 = fmm_interface.evaluate(source_normals[:, 2] * x_transformed)[:, 3]

        return -(fmm0 + fmm1 + fmm2)[None, :]

    if "single" in operator_descriptor.identifier:
        return evaluate_single_layer
    elif "double" in operator_descriptor.identifier:
        return evaluate_double_layer


def make_maxwell_electric_field_boundary(operator_descriptor, fmm_interface, domain, dual_to_range, parameters):
    """Make a Maxwell electric field boundary operator."""
    import bempp_cl.api

    # from bempp_cl.api.integration.triangle_gauss import get_number_of_quad_points

    wavenumber = operator_descriptor.options[0] + 1j * operator_descriptor.options[1]
    order = parameters.quadrature.regular
    domain_rwg_map, dual_rwg_map = compute_rwg_basis_transform(domain, order)
    domain_div_map, dual_div_map = compute_rwg_div_transform(domain, order)
    if domain != dual_to_range:
        _, dual_rwg_map = compute_rwg_basis_transform(dual_to_range, order)
        _, dual_div_map = compute_rwg_div_transform(dual_to_range, order)
    singular_part = operator_descriptor.singular_part.weak_form().to_sparse()

    def evaluate(x):
        """Evaluate the electric field operator."""
        result = _np.zeros(dual_to_range.global_dof_count, dtype=_np.complex128)

        for index in range(3):
            result += dual_rwg_map[index] @ fmm_interface.evaluate(domain_rwg_map[index] @ x)[:, 0]

        result *= -1j * wavenumber
        result -= 1 / (1j * wavenumber) * (dual_div_map @ fmm_interface.evaluate(domain_div_map @ x)[:, 0])
        return result + singular_part @ x

    return evaluate


def make_maxwell_magnetic_field_boundary(operator_descriptor, fmm_interface, domain, dual_to_range, parameters):
    """Make a Maxwell magnetic field boundary operator."""
    import bempp_cl.api

    # from bempp_cl.api.integration.triangle_gauss import get_number_of_quad_points

    # wavenumber = operator_descriptor.options[0]
    order = parameters.quadrature.regular
    domain_rwg_map, dual_rwg_map = compute_rwg_basis_transform(domain, order)
    domain_div_map, dual_div_map = compute_rwg_div_transform(domain, order)
    if domain != dual_to_range:
        _, dual_rwg_map = compute_rwg_basis_transform(dual_to_range, order)
        _, dual_div_map = compute_rwg_div_transform(dual_to_range, order)

    singular_part = operator_descriptor.singular_part.weak_form().to_sparse()

    def evaluate(x):
        """Evaluate the magnetic field operator."""
        vals = [
            fmm_interface.evaluate(domain_rwg_map[0] @ x)[:, 1:],
            fmm_interface.evaluate(domain_rwg_map[1] @ x)[:, 1:],
            fmm_interface.evaluate(domain_rwg_map[2] @ x)[:, 1:],
        ]

        curl_x = vals[2][:, 1] - vals[1][:, 2]
        curl_y = vals[0][:, 2] - vals[2][:, 0]
        curl_z = vals[1][:, 0] - vals[0][:, 1]

        result = -(
            dual_rwg_map[0] @ curl_x + dual_rwg_map[1] @ curl_y + dual_rwg_map[2] @ curl_z
        )

        return result + singular_part @ x

    return evaluate


def make_maxwell_electric_field_potential(operator_descriptor, fmm_interface, space, parameters):
    """Make a Maxwell electric field potential operator."""
    import bempp_cl.api

    # from bempp_cl.api.integration.triangle_gauss import get_number_of_quad_points

    wavenumber = operator_descriptor.options[0] + 1j * operator_descriptor.options[1]
    order = parameters.quadrature.regular
    rwg_map, rwg_map_trans = compute_rwg_basis_transform(space, order)
    div_map, div_map_trans = compute_rwg_div_transform(space, order)

    def evaluate(x):
        """Evaluate the potential operator."""
        res = (
            1j
            * wavenumber
            * _np.vstack(
                [
                    fmm_interface.evaluate(rwg_map[0] @ x)[:, 0],
                    fmm_interface.evaluate(rwg_map[1] @ x)[:, 0],
                    fmm_interface.evaluate(rwg_map[2] @ x)[:, 0],
                ]
            )
            - 1.0 / (1j * wavenumber) * fmm_interface.evaluate(div_map @ x)[:, 1:].T
        )

        return res

    return evaluate


def make_maxwell_magnetic_field_potential(operator_descriptor, fmm_interface, space, parameters):
    """Make a Maxwell magnetic field potential operator."""
    import bempp_cl.api

    # from bempp_cl.api.integration.triangle_gauss import get_number_of_quad_points

    # wavenumber = operator_descriptor.options[0]
    order = parameters.quadrature.regular
    rwg_map, rwg_map_trans = compute_rwg_basis_transform(space, order)
    div_map, div_map_trans = compute_rwg_div_transform(space, order)

    def evaluate(x):
        """Evaluate the potential operator."""
        vals = [
            fmm_interface.evaluate(rwg_map[0] @ x)[:, 1:],
            fmm_interface.evaluate(rwg_map[1] @ x)[:, 1:],
            fmm_interface.evaluate(rwg_map[2] @ x)[:, 1:],
        ]

        return _np.array(
            [
                vals[2][:, 1] - vals[1][:, 2],
                vals[0][:, 2] - vals[2][:, 0],
                vals[1][:, 0] - vals[0][:, 1],
            ]
        )

    return evaluate


def clear_fmm_cache():
    """Clean the FMM cache."""
    global _FMM_CACHE
    global _FMM_POTENTIAL_CACHE
    global _POINT_MAP_CACHE
    global _NORMALS_CACHE
    global _P1_CURL_CACHE
    global _RWG_BASIS_CACHE
    global _RWG_DIV_CACHE

    _FMM_CACHE = {}
    _FMM_POTENTIAL_CACHE = {}
    _POINT_MAP_CACHE = {}
    _NORMALS_CACHE = {}
    _P1_CURL_CACHE = {}
    _RWG_BASIS_CACHE = {}
    _RWG_DIV_CACHE = {}
