# Bempp-cl
[![Documentation Status](https://readthedocs.org/projects/bempp-cl/badge/?version=latest)](https://bempp-cl.readthedocs.io/en/latest/?badge=latest)
[![DOI](https://joss.theoj.org/papers/10.21105/joss.02879/status.svg)](https://doi.org/10.21105/joss.02879)

Bempp-cl is an open-source boundary element method library that can be used to assemble all the standard integral kernels for
Laplace, Helmholtz, modified Helmholtz, and Maxwell problems. The library has a user-friendly Python interface that allows the
user to use BEM to solve a variety of problems, including problems in electrostatics, acoustics and electromagnetics.

Bempp-cl began life as BEM++, and was a Python library with a C++ computational core. The ++ slowly changed into pp as
functionality gradually moved from C++ to Python with only a few core routines remaining in C++. Bempp-cl is the culmination
of efforts to fully move to Python. It is an almost complete rewrite of Bempp: the C++ core has been replaced by highly SIMD
optimised just-in-time compiled OpenCL kernels, or alternatively, by just-in-time compiled Numba routines, which are
automatically used on systems that do not provide OpenCL drivers. User visible functionality is strictly separated from the
implementation of computational routines, making it easy to add other discretisation technologies in the future (e.g. future
support for SYCL-based heterogeneous compute devices).

## About this fork

This repository extends [the original Bempp-cl](https://github.com/bempp/bempp-cl) for large-scale acoustic and electromagnetic boundary element computations, high-order discretisations, and randomized strong recursive skeletonization (RSRS). It integrates the [optimized KiFMM library](https://github.com/ignacia-fp/kifmm/tree/optimized-kifmm) while retaining ExaFMM and the standard dense assembly paths.

### Main changes

- **Higher-order spaces.** Adds P2, P3 and P4 scalar spaces, barycentric representations and nested-grid L2 projection. Extends transformed-space boundary, hypersingular and sparse assembly, including DUAL1 construction and high-order quadrature. High-order basis evaluations reuse reference data.
- **Faster, lighter assembly.** Lazily constructs space connectivity and degree-of-freedom maps, directly builds CSR structures where possible, and tiles large quadrature and sparse assembly operations. Scalar mass assembly reuses reference-triangle Gram matrices. DP0 self-mass is constructed as a diagonal sparse matrix and its inverse uses diagonal scaling. The Numba singular quadrature path handles DP0 single, double and adjoint double layers for Laplace, Helmholtz and modified Helmholtz, with tiled accumulation and balanced work scheduling.
- **KiFMM integration.** Provides a native C interface for the optimized KiFMM library, including compact pruned trees, potential-only evaluation, batched right-hand sides, and projected and combined-field Helmholtz evaluation. The optimized backend also accepts complex densities for modified Helmholtz. The wrapper limits batch sizes to balance throughput and temporary memory.
- **Precision and operator coverage.** Standard scalar boundary operators for Laplace, Helmholtz and modified Helmholtz, plus Maxwell electric and magnetic field operators, have been audited in single and double precision with Numba dense and serial FMM assembly. Operator output precision and native FMM precision are independently configurable. Double native precision is the default. Single precision can reduce time and memory but needs accuracy checks on the intended geometry and expansion order.
- **Transpose and adjoint actions.** FMM weak forms expose algebraic transpose (`A.T`) and Hermitian adjoint (`A.H`, or `A.rmatvec`). Reverse evaluators are constructed on demand, exchanging trial and test spaces and double-layer directions as appropriate. Sums, products, complex scalings, blocked operators and sparse inverse solves propagate these actions. Forward and reverse applications support vector and matrix inputs. This enables complex-valued RSRS sampling without dense assembly.
- **Distributed operators.** Includes MPI Helmholtz and modified Helmholtz boundary actions with local singular corrections and ownership-aware quadrature. The single-node performance results below are separate from distributed scalability tests.

### Measured performance

The development measurements below were obtained on an Intel i5-10400F workstation with six physical cores and twelve logical CPUs. These component benchmarks compared the earlier optimized batch implementation with the newer assembly implementation, using six workers and one BLAS thread. They exclude FMM evaluation.

| Component | Earlier build | New build |
|---|---:|---:|
| DP0 space construction, 495,380 elements | 113.73 ms | 18.11 ms |
| Warm DP0 mass assembly | 39.31 ms | 1.17 ms |
| DP0 quadrature map construction | 147.45 ms | 0.042 ms |
| DP0 forward projection | 13.84 ms | 7.27 ms |
| DP0 transpose projection | 17.09 ms | 4.05 ms |
| DP0 component benchmark peak RSS | 996 MiB | 846 MiB |
| Sphere warm mass, DP0 and P1–P4 total | 31.25 ms | 16.35 ms |
| Sphere component benchmark peak RSS | 630 MiB | 346 MiB |

A separate combined Dirichlet F-16 case with 495,380 P0 unknowns used 1,486,140 quadrature points, wavenumber 4, order-8 KiFMM, ncrit 4, regular/singular quadrature orders 2/4, and twelve workers with one BLAS thread.

| Native precision | Forward action | Transpose action | Peak RSS | Worst sampled relative error |
|---|---:|---:|---:|---:|
| Double | 6.05 s | 6.38 s | 2.89 GiB | 2.03e-6 |
| Single | 3.67 s | 4.51 s | 1.77 GiB | 5.75e-6 |

The F-16 errors compare independent direct evaluations on 64 selected rows at fixed quadrature. The results depend on mesh, frequency, expansion order, precision and cache state. The original high-order and operator tests and additional native regression checks were used during development; MPI and OpenCL performance are separate from these measurements.

### Using the optimized KiFMM backend

Install this branch and build the [optimized KiFMM branch with SLEEF](https://github.com/ignacia-fp/kifmm/tree/optimized-kifmm) according to its README. Set the shared library location before importing Bempp-cl.

```bash
export BEMPP_KIFMM_LIBRARY=/path/to/kifmm/target/release/libkifmm.so
export OPENBLAS_NUM_THREADS=1
export RAYON_NUM_THREADS=6
export NUMBA_NUM_THREADS=6
python -m pip install .
```

For a grid and a scalar space, assemble a Helmholtz single layer with the native backend.

```python
import bempp_cl.api as api

parameters = api.DefaultParameters()
parameters.fmm.backend = "kifmm"
parameters.fmm.expansion_order = 8
parameters.fmm.ncrit = 100
parameters.fmm.kifmm_prune_empty = True
parameters.fmm.kifmm_precision = "double"

S = api.operators.boundary.helmholtz.single_layer(
    space, space, space, 4.0,
    assembler="kifmm", precision="double", parameters=parameters,
)
A = S.weak_form()
forward = A @ x
transpose = A.T @ y
adjoint = A.H @ y
```

Set `BEMPP_KIFMM_BATCH` from 1 to 6 to tune the memory-throughput tradeoff. Automatic batching uses up to six vectors for clouds of at most 50,000 points per side and independent evaluations on larger clouds. Choosing `parameters.fmm.kifmm_precision = "single"` enables the native single-precision path when available. The dense operator precision is selected independently using the operator's `precision` argument. ExaFMM remains selectable through the FMM backend option.

## Installation
Bempp-cl can be installed from this repository by running:
```bash
python -m pip install .
```

Full installation instuctions, including installation of dependencies, can be found at
[bempp.com/installation.html](https://bempp.com/installation.html).

## Documentation
Full documentation of Bempp can be found at [bempp.com/documentation](https://bempp.com/documentation/index.html)
and in [the Bempp Handbook](https://bempp.com/handbook). Automatically generated documentation of the Python API
can be found on [Read the Docs](https://bempp-cl.readthedocs.io/en/latest/).

## Testing
The functionality of the library can be tested by running:
```bash
python -m pytest test/unit
```
Larger validation tests that compare the output with the previous version of Bempp can be run with:
```bash
python -m pytest test/validation
```

## Getting help
Errors in the library should be added to the [GitHub issue tracker](https://github.com/bempp/bempp-cl/issues).

Questions about the library and its use can be asked on the [Bempp Discourse](https://bempp.discourse.group).

## Licence
Bempp-cl is licensed under an MIT licence. Full text of the licence can be found [here](LICENSE.md).
