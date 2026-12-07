#!/bin/bash
# One-shot stage-C study on s73: build with Makefile.gpu, then run
# benchmarks/gpu/run_sweep.py (baseline, team sizes, CPU threads, ncu).
# All arguments are passed to run_sweep.py.
#
#   bash benchmarks/gpu/run_all_s73.sh --quick                    # smoke test
#   nohup bash benchmarks/gpu/run_all_s73.sh > sweep.log 2>&1 &   # full study
#
# Paths default to the validated s73 environment of 2026-11-24.
# Export any of them before calling to override. SKIP_BUILD=1 skips make.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export MPI_ROOT="${MPI_ROOT:-/opt/openmpi/4.1.1/gcc-11.4.0}"
export KOKKOS_ROOT="${KOKKOS_ROOT:-/data1/kobayashi/tools/kokkos-4.2.01-cuda12.0-cxx17-shared}"
export DEAL_II_DIR="${DEAL_II_DIR:-/data1/kobayashi/tools/dealii-9.6.0-cuda12.0-kokkos4201-shared-release/lib/cmake/deal.II}"
CMAKE_BIN="${CMAKE_BIN:-/data1/kobayashi/tools/cmake-3.31.12-linux-x86_64/bin}"
export PATH="$CMAKE_BIN:$MPI_ROOT/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$MPI_ROOT/lib:$KOKKOS_ROOT/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

BUILD_DIR="${BUILD_DIR:-$ROOT/build/gpu}"
JOBS="${JOBS:-4}"

echo "[run_all_s73] repository: $ROOT ($(git rev-parse --short HEAD 2>/dev/null || echo unknown))"

if [ "${SKIP_BUILD:-0}" != "1" ]; then
  mkdir -p "$BUILD_DIR"
  echo "[run_all_s73] make -f Makefile.gpu JOBS=$JOBS BUILD_DIR=$BUILD_DIR  (log: $BUILD_DIR/build.log)"
  if ! make -f Makefile.gpu JOBS="$JOBS" BUILD_DIR="$BUILD_DIR" > "$BUILD_DIR/build.log" 2>&1; then
    echo "[run_all_s73] build FAILED. Last lines of $BUILD_DIR/build.log:"
    tail -n 40 "$BUILD_DIR/build.log"
    exit 1
  fi
  echo "[run_all_s73] build ok"
fi

exec python3 "$ROOT/benchmarks/gpu/run_sweep.py" --build-dir "$BUILD_DIR" "$@"
