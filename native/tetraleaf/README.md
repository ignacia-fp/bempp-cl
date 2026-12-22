# Experimental Tetraleaf CPU backend for Bempp-cl

Tetraleaf is a separate FMM backend for the existing Bempp quadrature maps, singular corrections and boundary formulations. The pinned upstream implementation supplies the Laplace, Helmholtz and Yukawa point evaluators. The native bridge supports real and complex charges, both precisions, potential and gradient evaluation, multi-vector charge evaluation and source dipoles. Bempp's existing transpose evaluator swaps source and target spaces, interchanges the double layer and its adjoint double layer, and transposes the singular form. The Hermitian-adjoint operation conjugates the input and result of that transpose.

## Build on Linux

Use a Rust toolchain compatible with the locked dependencies (Rust 1.89 was used for local validation), an MPI C compiler and development headers, a system OpenBLAS development library, libclang, pkg-config, curl and patch. Install mpi4py in the same Python environment used by Bempp, linking it to the same MPI implementation as the Rust bridge. For optional FFTW support install both FFTW precisions and pkg-config metadata.

From the Bempp checkout:

```bash
cd native/tetraleaf
bash build.sh --locked
# For a build with the optional FFTW feature:
# bash build.sh --locked --features fftw
export BEMPP_TETRALEAF_LIBRARY="$PWD/target/release/libbempp_tetraleaf.so"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export RAYON_NUM_THREADS=12
```

The build uses the exact Tetraleaf revision and RLST fork revision in Cargo.lock. The build script applies a small patch to the pinned mpi 0.8.2 crate. Its derived MPI datatype check otherwise assumes that MPI was initialized by Rust, and panics if mpi4py initialized it first. The patch queries the actual MPI main thread in the foreign-initialization case. Both original MPI thread restrictions and MPI lifecycle checks are retained. The bridge uses MPI_COMM_SELF and serializes its native calls. MPI must be initialized by mpi4py, and the backend's native sessions must be released before MPI finalization.

## Use

```python
import bempp_cl.api as api

parameters = api.DefaultParameters()
parameters.fmm.backend = "tetraleaf"
parameters.fmm.tetraleaf_precision = "double"
parameters.fmm.tetraleaf_tolerance = 1e-7
parameters.fmm.tetraleaf_laplace_degree = 20
parameters.fmm.tetraleaf_threads = 12
parameters.fmm.tetraleaf_leaf_size = 0
parameters.fmm.tetraleaf_batch_size = 6
parameters.quadrature.regular = 8
parameters.quadrature.singular = 8
```

Use the existing `assembler="fmm"` or explicitly select `assembler="tetraleaf"`. Available scalar precision is single or double. The default Helmholtz/Yukawa target tolerances are 1e-4 and 1e-7 for single and double. Default Laplace degrees are 8 and 20 respectively. Degree 20 is the highest degree supported by the pinned Tetraleaf Laplace implementation. Tetraleaf chooses its leaf size automatically with a zero leaf size. Its tolerance and Laplace degree are independent of KiFMM's expansion order. Verify the chosen tolerance against a higher-accuracy configuration for each new application. The batch size can be between one and six. By default, it is six for point clouds up to 50,000 points and one for larger point clouds. Set it explicitly for the intended memory budget and sampling workload.

A scalar potential-only session is constructed during assembly. Gradient, dipole and batched charge sessions are built on first use and retained while the shared Bempp FMM session is cached. The batch plan is reused for shorter final panels. This is why first application and warmed timings should both be reported. An explicit call to `api.clear_fmm_cache()` can release cached sessions after the corresponding operators have been released.

Native distributed Tetraleaf is available upstream. This Bempp bridge is currently an independent single-rank evaluator and can be used concurrently in independent processes. Distributed Bempp boundary operators still require a collective interface and validation. GPU integration also requires a separate build and validation.

## Validation

With the environment configured as above, run:

```bash
python native/tetraleaf/validate.py --point-only
python native/tetraleaf/validate.py --boundary-only
```

The point test exercises distinct source and target clouds, both precisions, real and complex charges, zero and nonzero wavenumbers, gradients, dipoles, six-vector batching and a shorter final panel. The boundary test compares against dense assembly and checks forward, transpose and conjugate-transpose actions, including batches and mixed polynomial spaces.

For the direct versus cached dipole corrections and the additional potential/Maxwell checks:

```bash
python native/tetraleaf/validate.py --corrections-only
python native/tetraleaf/validate.py --potential-maxwell-only
```

## Matched operator benchmark

With both native libraries installed and the same thread budgets, compare the two backends on an identical mesh. The script records construction, first application, median warmed application, six-right-hand-side application, adjoint application, peak process RSS and relative errors. A default sphere mesh is available, or pass an NPZ containing `vertices`, `elements` and `domains`.

```bash
export BEMPP_KIFMM_BATCH=6
python native/tetraleaf/benchmark.py --backend kifmm --degree 4 --order 10 --ncrit 100 --output kifmm-reference.npz
python native/tetraleaf/benchmark.py --backend tetraleaf --degree 4 --reference kifmm-reference.npz --output tetraleaf-results.npz
```

Choose the same quadrature, wavenumber, space and FMM precision in each invocation. Thread budgets should fit the hardware. Tetraleaf's tolerance is an independent parameter, so accuracy should be checked against the requested tolerance and reference when choosing settings for production.

## Local benchmark results

The isolated workstation test used 12 logical CPU threads, one BLAS thread, the pinned RLST fork, and double precision. The comparison uses the same quadrature points and densities for each backend.

On a 104,016-point Helmholtz inlet example at k=27.692, KiFMM p12/ncrit400 with faer SVD took 4.487 s to construct and 1.224 s per warmed potential-and-gradient evaluation. Tetraleaf tolerance 1e-7 with automatic leaf size took 0.355 s and 0.707 s, respectively. Peak native process RSS was 1,089 MiB and 269 MiB. Sampled relative errors against direct sums were 3.44e-9/9.10e-10 (KiFMM potential/gradient) and 4.00e-10/1.58e-10 (Tetraleaf). A six-density potential evaluation took 4.089 s and 1.937 s, respectively.

On the 440-triangle k=9.9 inlet mesh, quadrature order 8, DP0 and P4 solutions with P3 intermediate space, the complete regularised Neumann operator (including mass solves and singular corrections) produced the following warmed median times.

| Space | KiFMM forward | Tetraleaf forward | KiFMM adjoint | Tetraleaf adjoint |
|---|---:|---:|---:|---:|
| DP0 (440 DOFs) | 1.044 s | 0.247 s | 1.512 s | 0.264 s |
| P4 (3,520 DOFs) | 1.085 s | 0.261 s | 1.505 s | 0.273 s |

Relative mass-weighted differences were at most 8.90e-9. Peak process RSS across both spaces was 2.093 GiB for KiFMM and 0.943 GiB for Tetraleaf. These measurements preceded the additional fused near-field dipole correction.

All twelve individual P4 scalar boundary operators on the same mesh were initially benchmarked, with the fused dipole correction enabled and Laplace degree 12. Across forward, adjoint and six-RHS applications, the median warmed speedup was 5.62x (range 3.61–16.72x). Maximum relative differences against KiFMM were 2.68e-6 for Laplace and 2.52e-8 for the Helmholtz family. Peak RSS across the individual-operator run was 1,279 MiB for KiFMM and 992 MiB for Tetraleaf. These are local measurements, with accuracy and performance to be calibrated on new meshes and wavenumbers.

The subsequent Laplace calibration selected degree 20 as the double-precision default. On the 104,016-point cloud, degree 12 had sampled potential/gradient errors of 5.32e-7/3.32e-7, and degree 20 reduced these to 3.14e-9/3.76e-9. KiFMM p12 on that cloud achieved 3.10e-11/2.31e-11. For stricter Laplace accuracy requirements, select the existing KiFMM backend. On the 22,880-point cloud, degree-20 Tetraleaf errors were 9.56e-10/2.38e-10, comparable to KiFMM p10's 7.30e-10/3.40e-10. The Helmholtz-family double-precision accuracy was better than KiFMM on both matched clouds.

With degree 20, the four Laplace operators were benchmarked again. Tetraleaf is faster for the single-layer scalar and double-layer actions. KiFMM is faster for the six-RHS single-layer action and high-degree hypersingular actions on this mesh. Using degree 20 for Laplace, the median speedup across the 36 matched operator actions is 4.98x. The Helmholtz-family results above are independent of the Laplace degree.

On clusters using a preloaded MPI profiling interposer, initialize MPI after loading the MPI-linked native bridge. The bridge is loaded with global dynamic-linker visibility so the interposer can resolve the real MPI functions. This initialization order was validated on Irene (AMD Rome, Open MPI 4.1.4, Rust 1.93, Python 3.12) using all sixteen point-test cases in the compute-node environment.
