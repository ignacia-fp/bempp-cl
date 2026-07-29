# Local P2 Development Helpers for `bempp-cl-wp2`

These helper files are meant to live inside the editable Bempp checkout, under:

```text
tools/p2_dev/
```

They provide a lightweight Docker-based path for checking the local `DP2/P2`
work without relying on the much heavier upstream `numba-lab` image.

## Files

- `Dockerfile`: small image with `numpy`, `scipy`, `numba`, `meshio`, `gmsh`,
  and `pytest`.
- `p2_space_smoke.py`: quick or extended smoke checks for the local `DP2/P2`
  implementation.
- `p2_helmholtz_modal_eigs.py`: spherical-harmonic eigenvalue checks for the
  Helmholtz boundary operators assembled with `P2` basis functions.
- `run_wp2_p2_smoke_docker.sh`: convenience wrapper for the smoke checks.
- `run_wp2_p2_pytest_docker.sh`: convenience wrapper for the targeted pytest
  batch.
- `run_wp2_p2_modal_eigs_docker.sh`: convenience wrapper for the `P2`
  Helmholtz modal eigenvalue checks.

## How to run

From anywhere on the host:

```bash
/Users/mibfp20/resources/bempp-cl-wp2/tools/p2_dev/run_wp2_p2_smoke_docker.sh
```

Extended smoke:

```bash
/Users/mibfp20/resources/bempp-cl-wp2/tools/p2_dev/run_wp2_p2_smoke_docker.sh --mode extended
```

Targeted pytest batch:

```bash
/Users/mibfp20/resources/bempp-cl-wp2/tools/p2_dev/run_wp2_p2_pytest_docker.sh
```

Modal eigenvalue check:

```bash
/Users/mibfp20/resources/bempp-cl-wp2/tools/p2_dev/run_wp2_p2_modal_eigs_docker.sh \
  --kappas 4 \
  --ells 0,1,2 \
  --ms 0 \
  --ppwl-target 8
```

The wrappers infer the repository root from their own location, build the local
image from `tools/p2_dev/Dockerfile`, and mount the checkout as
`/workspace/bempp-cl-wp2` inside Docker.
