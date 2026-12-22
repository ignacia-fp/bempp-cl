"""Check the point evaluator and boundary operator algebra against dense sums."""
import argparse
import json
import time

import numpy as np
import bempp_cl.api as api
from bempp_cl.api.fmm.tetraleaf import TetraleafInterface

def rel(a, b):
    return float(np.linalg.norm(a-b) / max(np.linalg.norm(b), 1e-30))

def emit(**row):
    print(json.dumps(row), flush=True)

def check_points():
    rng = np.random.default_rng(4)
    sources = rng.random((250, 3))
    targets = rng.random((170, 3))
    d = targets[:, None, :] - sources[None, :, :]
    r = np.linalg.norm(d, axis=2)
    for mode, k in [('laplace', None), ('helmholtz', 9.9),
                    ('modified_helmholtz', 9.9), ('helmholtz', -9.9),
                    ('helmholtz', 0.), ('modified_helmholtz', 0.), ('helmholtz', 9.9+0.4j), ('helmholtz', -9.9+0.4j)]:
        lam = 0. if mode == 'laplace' else 1j*k if mode == 'helmholtz' else -k
        g = np.exp(lam*r)/(4*np.pi*r)
        grad = g[:, :, None]*(lam-1/r)[:, :, None]*d/r[:, :, None]
        for precision in ('single', 'double'):
            fmm = TetraleafInterface(sources, targets, mode, k,
                                     native_precision=precision, batch_size=6)
            q = rng.normal(size=(7, len(sources))) + 1j*rng.normal(size=(7, len(sources)))
            expected = np.column_stack((g@q[0], np.einsum('tsd,s->td', grad, q[0])))
            errors = dict(gradient=rel(fmm.evaluate(q[0], False), expected),
                          potential=rel(fmm.evaluate_values(q[0], False), expected[:, 0]),
                          batch=rel(fmm.evaluate_batch(q, False), q@g.T),
                          tail=rel(fmm.evaluate_batch(q[:3], False), q[:3]@g.T))
            normals = rng.normal(size=(len(sources),3))
            expected_dipoles = -np.einsum('tsd,sd,s->t', grad, normals, q[0])
            errors["dipoles"] = rel(fmm.evaluate_dipoles(q[0], normals, False), expected_dipoles)
            emit(mode=mode, k=str(k), precision=precision, **errors)
            assert max(errors.values()) < (8e-4 if precision == 'single' else 2e-7)
            del fmm

def check_corrections():
    from bempp_cl.api.fmm.helpers import get_local_interaction_operator
    from bempp_cl.api.integration.triangle_gauss import rule

    grid = api.shapes.regular_sphere(1)
    points, _ = rule(8)
    rng = np.random.default_rng(120)
    n = grid.number_of_elements * points.shape[1]
    moments = rng.normal(size=(n,3))+1j*rng.normal(size=(n,3))
    previous = api.GLOBAL_PARAMETERS.fmm.near_field_representation
    try:
        for representation in ("evaluate","cached"):
            api.GLOBAL_PARAMETERS.fmm.near_field_representation = representation
            for mode, options in (("laplace",[]), ("helmholtz",[4.,0.]), ("modified_helmholtz",[4.])):
                correction = get_local_interaction_operator(grid, points, mode,
                    np.array(options, dtype=np.float64), "double", mode=="helmholtz", "numba")
                def derivative(q):
                    if mode == "helmholtz":
                        return (correction @ q).reshape(-1,4)
                    return ((correction @ q.real)+1j*(correction @ q.imag)).reshape(-1,4)
                expected = -sum(derivative(moments[:,d])[:,d+1] for d in range(3))
                actual = correction.evaluate_dipoles(moments)
                error = rel(actual,expected)
                emit(representation=representation,mode=mode,dipole_correction=error)
                assert error < 1e-12
    finally:
        api.GLOBAL_PARAMETERS.fmm.near_field_representation = previous

def check_boundary(degrees, precisions, operators):
    grid = api.shapes.regular_sphere(1)
    rng = np.random.default_rng(301)
    params = api.DefaultParameters()
    params.quadrature.regular = params.quadrature.singular = 8
    params.fmm.backend = 'tetraleaf'
    params.fmm.tetraleaf_batch_size = 6
    for precision in precisions:
        params.fmm.tetraleaf_precision = precision
        for degree in degrees:
            space = api.function_space(grid, 'DP' if degree == 0 else 'P', degree, scatter=False)
            companion = api.function_space(grid, 'P', max(1, degree), scatter=False)
            x = rng.normal(size=(space.global_dof_count, 7))+1j*rng.normal(size=(space.global_dof_count, 7))
            y = rng.normal(size=(companion.global_dof_count, 7))+1j*rng.normal(size=(companion.global_dof_count, 7))
            for mode in ('laplace', 'helmholtz', 'modified_helmholtz'):
                ops = getattr(api.operators.boundary, mode)
                k = () if mode == 'laplace' else (4.,)
                for op in operators:
                    if degree == 0 and op == 'hypersingular':
                        continue
                    fn = getattr(ops, op)
                    start = time.perf_counter()
                    dense = fn(space, companion, companion, *k, assembler='dense',
                               parameters=params, precision=precision, device_interface='numba').weak_form().to_dense()
                    dense_setup = time.perf_counter()-start
                    start = time.perf_counter()
                    fmm = fn(space, companion, companion, *k, assembler='tetraleaf',
                             parameters=params, precision=precision, device_interface='numba').weak_form()
                    fmm_setup = time.perf_counter()-start
                    xx, yy = x[:, 0], y[:, 0]
                    a, b, c = fmm @ xx, fmm.T @ yy, fmm.H @ yy
                    d = fmm @ x
                    e = fmm.H @ y
                    errors = dict(forward=rel(a, dense@xx), transpose=rel(b, dense.T@yy),
                                  adjoint=rel(c, dense.conj().T@yy), batch=rel(d, dense@x),
                                  adjoint_batch=rel(e, dense.conj().T@y))
                    emit(mode=mode, degree=degree, operator=op, precision=precision,
                         dense_setup=dense_setup, fmm_setup=fmm_setup, **errors)
                    assert max(errors.values()) < (2e-3 if precision == 'single' else 2e-5)
            api.clear_fmm_cache()

def check_potential_and_maxwell():
    grid = api.shapes.regular_sphere(1)
    rng = np.random.default_rng(771)
    params = api.DefaultParameters()
    params.fmm.backend = "tetraleaf"
    params.quadrature.regular = params.quadrature.singular = 8
    points = np.array([[2., 1., 0.], [0., -2., 1.], [-2., 0., 1.]]).T
    for precision in ("single", "double"):
        params.fmm.tetraleaf_precision = precision
        p4 = api.function_space(grid,"P",4,scatter=False)
        rwg = api.function_space(grid,"RWG",0)
        snc = api.function_space(grid,"SNC",0)
        k = 2.+0.3j
        for mode in ("laplace","helmholtz","modified_helmholtz","maxwell"):
            space = rwg if mode == "maxwell" else p4
            opts = () if mode == "laplace" else (2.,) if mode == "modified_helmholtz" else (k,)
            names = ("electric_field","magnetic_field") if mode == "maxwell" else ("single_layer","double_layer")
            q = rng.normal(size=space.global_dof_count)+1j*rng.normal(size=space.global_dof_count)
            grid_fun = api.GridFunction(space,coefficients=q)
            for name in names:
                op = getattr(getattr(api.operators.potential, mode),name)
                dense = op(space, points, *opts, assembler="dense", parameters=params,
                           precision=precision, device_interface="numba").evaluate(grid_fun)
                fmm = op(space, points, *opts, assembler="fmm", parameters=params,
                         precision=precision, device_interface="numba").evaluate(grid_fun)
                error=rel(fmm,dense)
                emit(mode=mode,operator=name,precision=precision,potential=error)
                assert error < (2e-3 if precision=="single" else 2e-5)
            if mode == "maxwell":
                for name in names:
                    op = getattr(api.operators.boundary.maxwell,name)
                    dense = op(rwg,rwg,snc,k,assembler="dense",parameters=params,
                               precision=precision,device_interface="numba").weak_form().to_dense()
                    fmm = op(rwg,rwg,snc,k,assembler="tetraleaf",parameters=params,
                             precision=precision,device_interface="numba").weak_form()
                    z = rng.normal(size=snc.global_dof_count)+1j*rng.normal(size=snc.global_dof_count)
                    errors = dict(forward=rel(fmm@q,dense@q),transpose=rel(fmm.T@z,dense.T@z),
                                  adjoint=rel(fmm.H@z,dense.conj().T@z))
                    emit(mode=mode,operator=name,precision=precision,**errors)
                    assert max(errors.values()) < (2e-3 if precision=="single" else 2e-5)
        api.clear_fmm_cache()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--point-only', action='store_true')
    parser.add_argument('--corrections-only', action='store_true')
    parser.add_argument('--potential-maxwell-only', action='store_true')
    parser.add_argument('--boundary-only', action='store_true')
    parser.add_argument('--degrees', nargs='+', type=int, choices=range(5), default=list(range(5)))
    parser.add_argument('--precisions', nargs='+', choices=('single','double'), default=['single','double'])
    parser.add_argument('--operators', nargs='+', choices=('single_layer','double_layer','adjoint_double_layer','hypersingular'), default=['single_layer','double_layer','adjoint_double_layer','hypersingular'])
    args = parser.parse_args()
    if args.potential_maxwell_only:
        check_potential_and_maxwell()
    elif args.corrections_only:
        check_corrections()
    elif not args.boundary_only:
        check_points()
    if not args.point_only and not args.corrections_only and not args.potential_maxwell_only:
        check_boundary(args.degrees, args.precisions, args.operators)
