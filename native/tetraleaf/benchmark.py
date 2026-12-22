"""Matched Bempp boundary operator benchmarks for KiFMM and Tetraleaf."""
import argparse
import gc
import json
import resource
from statistics import median
from time import perf_counter

import numpy as np
import bempp_cl.api as api


def rel(a, b):
    return float(np.linalg.norm(a-b) / max(np.linalg.norm(b), 1e-30))

def timed(fn, repeats):
    start = perf_counter()
    warm = fn()
    first = perf_counter()-start
    times = []
    for _ in range(repeats):
        start = perf_counter()
        result = fn()
        times.append(perf_counter()-start)
    return result, first, median(times)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("kifmm","tetraleaf","dense"), required=True)
    parser.add_argument("--mesh", help="NPZ with vertices, elements and domains")
    parser.add_argument("--sphere-level", type=int, default=2)
    parser.add_argument("--degree", type=int, default=4)
    parser.add_argument("--k", type=float, default=9.9)
    parser.add_argument("--quadrature", type=int, default=8)
    parser.add_argument("--singular", type=int, default=8)
    parser.add_argument("--order", type=int, default=10)
    parser.add_argument("--ncrit", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--kernels", nargs="+", default=["laplace","helmholtz","modified_helmholtz"])
    parser.add_argument("--operators", nargs="+", default=["single_layer","double_layer","adjoint_double_layer","hypersingular"])
    parser.add_argument("--precision", choices=("single","double"), default="double")
    parser.add_argument("--output", required=True)
    parser.add_argument("--reference")
    args = parser.parse_args()

    if args.mesh:
        with np.load(args.mesh) as m:
            grid = api.Grid(m["vertices"],m["elements"],domain_indices=m["domains"])
    else:
        grid = api.shapes.regular_sphere(args.sphere_level)
    space = api.function_space(grid, "DP" if args.degree==0 else "P", args.degree, scatter=False)
    n = space.global_dof_count
    params = api.DefaultParameters()
    params.fmm.backend = args.backend
    params.fmm.expansion_order = args.order
    params.fmm.ncrit = args.ncrit
    params.fmm.kifmm_prune_empty = True
    params.fmm.kifmm_precision = args.precision
    params.fmm.tetraleaf_precision = args.precision
    params.fmm.tetraleaf_batch_size = 6
    params.quadrature.regular = args.quadrature
    params.quadrature.singular = args.singular
    rng = np.random.default_rng(20261222)
    probes = rng.normal(size=(n,6))+1j*rng.normal(size=(n,6))
    reference = np.load(args.reference) if args.reference else None
    results = {}
    for kernel in args.kernels:
        ops = getattr(api.operators.boundary, kernel)
        k = () if kernel == "laplace" else (args.k,)
        for operator in args.operators:
            if args.degree == 0 and operator == "hypersingular":
                continue
            constructor = getattr(ops, operator)
            print(json.dumps(dict(stage="assembly_begin", kernel=kernel, operator=operator)), flush=True)
            start = perf_counter()
            form = constructor(
                space,space,space,*k,assembler=args.backend,parameters=params,
                device_interface="numba",precision=args.precision).weak_form()
            setup = perf_counter()-start
            for action, fn in (
                ("forward",lambda: form@probes[:,0]),
                ("adjoint",lambda: form.H@probes[:,0]),
                ("six_rhs",lambda: form@probes),
            ):
                result, first, seconds = timed(fn,args.repeats)
                key = f"{kernel}_{operator}_{action}"
                results[key] = result
                error = None if reference is None else rel(result,reference[key])
                print(json.dumps(dict(stage="result",backend=args.backend,kernel=kernel,
                    operator=operator,action=action,dofs=n,triangles=grid.number_of_elements,
                    setup_s=setup,first_s=first,warmed_s=seconds,
                    relative_error=error,rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)),
                    flush=True)
                if error is not None:
                    assert error < (2e-3 if args.precision=="single" else 2e-5)
            del form
        api.clear_fmm_cache()
        gc.collect()
    np.savez(args.output, **results)

if __name__ == "__main__":
    main()
