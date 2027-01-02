#!/usr/bin/env bash
# Portable MPI verification harness for Rustulation distributed MPI solvers.
# Checks system PATH (MPICH/OpenMPI) first, then falls back to `$HOME/.local/mpi`
# and `/tmp/rustulation-next-1227/mpi-prefix`.
#
# Usage:
#   bash scripts/run_mpi_verify.sh
#   MPI_RANKS=4 MPI_GRID_M=32 MPI_PROFILE=release bash scripts/run_mpi_verify.sh
#   MPI_PREFIX=/opt/mpich bash scripts/run_mpi_verify.sh

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

USER_MPI_PREFIX="${MPI_PREFIX:-}"
LOCAL_MPI_PREFIX="$HOME/.local/mpi"
FALLBACK_MPI_PREFIX="/tmp/rustulation-next-1227/mpi-prefix"

use_prefix() {
    local pref="$1"
    export MPI_PREFIX="$pref"
    export MPICC="$pref/bin/mpicc"
    export MPICXX="$pref/bin/mpicxx"
    export MPIEXEC="$pref/bin/mpiexec"
    export PATH="$pref/bin:$PATH"
    if [[ -d "$pref/lib" ]]; then
        export LD_LIBRARY_PATH="$pref/lib${pref:+:$pref/lib/mpich}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
    if [[ -d "$pref/lib/pkgconfig" ]]; then
        export PKG_CONFIG_PATH="$pref/lib/pkgconfig:$pref/lib/mpich/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
    fi
}

if [[ -n "$USER_MPI_PREFIX" && -x "$USER_MPI_PREFIX/bin/mpicc" && -x "$USER_MPI_PREFIX/bin/mpiexec" ]]; then
    use_prefix "$USER_MPI_PREFIX"
elif command -v mpicc >/dev/null 2>&1 && command -v mpiexec >/dev/null 2>&1; then
    export MPICC="$(command -v mpicc)"
    if command -v mpicxx >/dev/null 2>&1; then
        export MPICXX="$(command -v mpicxx)"
    fi
    export MPIEXEC="$(command -v mpiexec)"
    export MPI_PREFIX="$(cd -- "$(dirname -- "$MPICC")/.." && pwd)"
elif [[ -x "$LOCAL_MPI_PREFIX/bin/mpicc" && -x "$LOCAL_MPI_PREFIX/bin/mpiexec" ]]; then
    use_prefix "$LOCAL_MPI_PREFIX"
elif [[ -x "$FALLBACK_MPI_PREFIX/bin/mpicc" && -x "$FALLBACK_MPI_PREFIX/bin/mpiexec" ]]; then
    echo "[mpi-verify] Copying persistent MPI toolchain to $LOCAL_MPI_PREFIX ..."
    mkdir -p "$(dirname -- "$LOCAL_MPI_PREFIX")"
    cp -a "$FALLBACK_MPI_PREFIX" "$LOCAL_MPI_PREFIX"
    use_prefix "$LOCAL_MPI_PREFIX"
else
    echo "[mpi-verify] ERROR: MPI toolchain (mpicc/mpiexec) not found on PATH, $LOCAL_MPI_PREFIX, or $FALLBACK_MPI_PREFIX." >&2
    echo "[mpi-verify] Install MPICH/OpenMPI or set MPI_PREFIX=/path/to/mpi." >&2
    exit 1
fi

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
