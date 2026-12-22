#!/usr/bin/env bash
# Build from the pinned public Tetraleaf revision and MPI source.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p target
if [ ! -f target/mpi-0.8.2/.bempp-external-init ]; then
    archive=target/mpi-0.8.2.crate
    curl --fail --location --silent --show-error https://static.crates.io/crates/mpi/mpi-0.8.2.crate -o "$archive"
    echo "302522157fd9f0ae43eb9792db89932045a29ae57b15a525724c2b3d0981c338  $archive" | sha256sum -c -
    tar -xf "$archive" -C target
    patch -d target/mpi-0.8.2 -p1 < mpi-external-init.patch
    touch target/mpi-0.8.2/.bempp-external-init
fi
export RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native -C link-arg=-lopenblas}"
cargo build --release "$@"
