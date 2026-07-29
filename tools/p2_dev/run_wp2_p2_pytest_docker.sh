#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
IMAGE_NAME="${IMAGE_NAME:-bempp-cl-wp2-p2-dev}"
PLATFORM="${PLATFORM:-linux/amd64}"

docker build \
  --platform "${PLATFORM}" \
  -t "${IMAGE_NAME}" \
  -f "${SCRIPT_DIR}/Dockerfile" \
  "${ROOT}"

docker run \
  --platform "${PLATFORM}" \
  --rm \
  --entrypoint python3 \
  -e PYTHONPATH=/workspace/bempp-cl-wp2 \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e NUMBA_CACHE_DIR=/tmp/numba-cache \
  -v "${ROOT}:/workspace/bempp-cl-wp2" \
  "${IMAGE_NAME}" \
  -m pytest -q -p no:cacheprovider \
  /workspace/bempp-cl-wp2/test/unit/space/test_continuity.py \
  /workspace/bempp-cl-wp2/test/unit/space/test_local2global.py \
  /workspace/bempp-cl-wp2/test/unit/space/test_space.py \
  /workspace/bempp-cl-wp2/test/unit/operators/test_boundary_operators.py \
  /workspace/bempp-cl-wp2/test/unit/operators/test_potential_operators.py \
  /workspace/bempp-cl-wp2/test/unit/operators/test_far_field_operators.py \
  "$@"
