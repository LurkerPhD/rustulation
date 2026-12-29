#!/usr/bin/env bash
# Persistent MPICH verification harness for Rustulation distributed MPI solvers.
# Uses persistent `/home/lurker/.local/mpi` (survives `/tmp` cleanup/reboots).
#
# Usage:
#   bash scripts/run_mpi_verify.sh
#   MPI_RANKS=4 MPI_GRID_M=32 MPI_PROFILE=release bash scripts/run_mpi_verify.sh

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

MPI_PREFIX="${MPI_PREFIX:-/home/lurker/.local/mpi}"
FALLBACK_MPI_PREFIX="/tmp/rustulation-next-1227/mpi-prefix"

if [[ ! -x "$MPI_PREFIX/bin/mpicc" || ! -x "$MPI_PREFIX/bin/mpiexec" ]]; then
    if [[ -x "$FALLBACK_MPI_PREFIX/bin/mpicc" ]]; then
        echo "[mpi-verify] Copying persistent MPI toolchain to $MPI_PREFIX ..."
        mkdir -p "$(dirname -- "$MPI_PREFIX")"
        cp -a "$FALLBACK_MPI_PREFIX" "$MPI_PREFIX"
    else
        echo "[mpi-verify] ERROR: MPI toolchain not found at $MPI_PREFIX (nor $FALLBACK_MPI_PREFIX)" >&2
        exit 1
    fi
fi

export MPI_PREFIX
export MPICC="$MPI_PREFIX/bin/mpicc"
export MPICXX="$MPI_PREFIX/bin/mpicxx"
export MPIEXEC="$MPI_PREFIX/bin/mpiexec"
export PATH="$MPI_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$MPI_PREFIX/lib:$MPI_PREFIX/lib/mpich${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PKG_CONFIG_PATH="$MPI_PREFIX/lib/pkgconfig:$MPI_PREFIX/lib/mpich/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
export RUSTFLAGS="${RUSTFLAGS:--D warnings}"

RANKS="${MPI_RANKS:-4}"
GRID_M="${MPI_GRID_M:-24}"
PROFILE="${MPI_PROFILE:-debug}"

CARGO_PROFILE_ARGS=()
if [[ "$PROFILE" == "release" ]]; then
    CARGO_PROFILE_ARGS+=(--release)
    BIN_DIR="$REPO_ROOT/target/release/examples"
else
    BIN_DIR="$REPO_ROOT/target/debug/examples"
fi

echo "[mpi-verify] MPI_PREFIX=$MPI_PREFIX"
echo "[mpi-verify] MPICC=$("$MPICC" -show)"
echo "[mpi-verify] Building mpi_pcg and mpi_distributed_3d ($PROFILE)..."

cd "$REPO_ROOT"
cargo build --locked -p plugin-solvers --features mpi \
    --example mpi_pcg --example mpi_distributed_3d \
    "${CARGO_PROFILE_ARGS[@]}"

echo "[mpi-verify] Running ${RANKS}-rank mpi_pcg..."
"$MPIEXEC" -n "$RANKS" "$BIN_DIR/mpi_pcg"

echo "[mpi-verify] Running ${RANKS}-rank mpi_distributed_3d (grid=${GRID_M}^3)..."
"$MPIEXEC" -n "$RANKS" "$BIN_DIR/mpi_distributed_3d" "$GRID_M"

echo "[mpi-verify] PASS: ${RANKS}-rank mpi_pcg + mpi_distributed_3d verified via $MPI_PREFIX"
