# Mixed Mass-Pairing Diagnostics

This note records a small numerical check used while developing the pollution
experiments. It is a diagnostic for the assembled mixed L2 mass matrices, not
a proof of discrete inf-sup stability for an entire BEM formulation.

## Test setup

* Unit sphere from a regular level-1 mesh: 32 primal triangles.
* Barycentric refinement: 192 triangles.
* Quadrature order: 16.
* `P0` denotes the discontinuous piecewise-constant primal space.
* `DUAL0` denotes the compressed dual-constant space.
* Reported condition numbers are 2-norm condition numbers of the assembled
  rectangular matrix restricted to its numerical rank.

## Results

| Domain | Test space | Shape | Numerical rank | Condition number |
| --- | --- | ---: | ---: | ---: |
| P0 | P1 | 18 x 32 | 16 | 6.83e15 (rank deficient) |
| P0 | DP1 | 96 x 32 | 32 | 1.49 |
| P0 | P2 | 66 x 32 | 31 | 4.26e15 (rank deficient) |
| P0 | P3 | 146 x 32 | 32 | 1.61 |
| P0 | P4 | 258 x 32 | 32 | 1.80 |
| DUAL0 | P1 | 18 x 18 | 18 | 3.03 |
| DUAL0 | DP1 | unavailable | - | - |
| DUAL0 | P2 | 66 x 18 | 18 | 2.25 |
| DUAL0 | P3 | 146 x 18 | 18 | 1.49 |
| DUAL0 | P4 | 258 x 18 | 18 | 1.46 |

`DUAL0` against `DP1` was unavailable through the standard sparse identity
assembler because the requested representations did not share a compatible
grid representation.

## Assembly timing

The following warm timings are for sparse Gram/mass assembly only, on the
same mesh. They exclude space construction, dense conversion, factorisation,
and BIE operator assembly.

| Domain | Test space | Assembly time (ms) |
| --- | --- | ---: |
| P0 | P1 | 0.279 |
| P0 | DP1 | 0.211 |
| P0 | P2 | 0.227 |
| P0 | P3 | 0.291 |
| P0 | P4 | 0.304 |
| DUAL0 | P1 | 0.413 |
| DUAL0 | P2 | 0.435 |
| DUAL0 | P3 | 0.554 |
| DUAL0 | P4 | 0.659 |

The transformed `DUAL0` rows introduce a small one-off representation cost,
but the matrices in this test remain compact and well conditioned against the
continuous P1--P4 primal spaces.
