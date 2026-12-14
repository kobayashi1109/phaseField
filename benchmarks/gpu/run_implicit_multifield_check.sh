#!/bin/bash
# Multi-field GPU linear solve check on s73: implicit Cahn-Hilliard (c and mu
# in one Newton block, BiCGStab without preconditioner). Builds the library
# and the application with Makefile.gpu, runs the same problem on the CPU and
# with the GPU BiCGStab (PRISMS_PF_D_GPU_BICGSTAB=1), compares every VTU
# output, and prints the Newton/linear iteration counts and timers.
#
#   nohup bash benchmarks/gpu/run_implicit_multifield_check.sh > implicit.log 2>&1 &
#
# Environment (defaults: the validated s73 setup of run_all_s73.sh):
#   SKIP_BUILD=1   skip make
#   BUILD_DIR      build directory (default: build/gpu)
#   DEVICE         GPU index for CUDA_VISIBLE_DEVICES (default: 0)
#   THREADS        DEAL_II_NUM_THREADS for all runs (default: 32)
#   PRM            parameter file (default: benchmarks/gpu/cahn_hilliard_implicit.prm)
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

# Makefile.gpu passes the compilers to CMake explicitly. A CXX left in the
# environment (e.g. nvcc_wrapper) would also be picked up by the vendored
# libassert build, which nvcc cannot compile.
unset CXX CC

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export MPI_ROOT="${MPI_ROOT:-/opt/openmpi/4.1.1/gcc-11.4.0}"
export KOKKOS_ROOT="${KOKKOS_ROOT:-/data1/kobayashi/tools/kokkos-4.2.01-cuda12.0-cxx17-shared}"
export DEAL_II_DIR="${DEAL_II_DIR:-/data1/kobayashi/tools/dealii-9.6.0-cuda12.0-kokkos4201-shared-release/lib/cmake/deal.II}"
CMAKE_BIN="${CMAKE_BIN:-/data1/kobayashi/tools/cmake-3.31.12-linux-x86_64/bin}"
export PATH="$CMAKE_BIN:$MPI_ROOT/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$MPI_ROOT/lib:$KOKKOS_ROOT/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

BUILD_DIR="${BUILD_DIR:-$ROOT/build/gpu}"
JOBS="${JOBS:-8}"
DEVICE="${DEVICE:-0}"
THREADS="${THREADS:-32}"
PRM="${PRM:-$ROOT/benchmarks/gpu/cahn_hilliard_implicit.prm}"
EXE="$BUILD_DIR/cahn-hilliard-implicit/main"
COMPARE="$ROOT/applications/allen_cahn/explicit/compare_allen_cahn_vtu.py"

echo "[implicit] repository: $ROOT ($(git rev-parse --short HEAD 2>/dev/null || echo unknown))"
echo "[implicit] start: $(date)"

if [ "${SKIP_BUILD:-0}" != "1" ]; then
  mkdir -p "$BUILD_DIR"
  echo "[implicit] build (log: $BUILD_DIR/build_implicit.log)"
  if ! make -f Makefile.gpu JOBS="$JOBS" BUILD_DIR="$BUILD_DIR" cahn-hilliard-implicit \
       > "$BUILD_DIR/build_implicit.log" 2>&1; then
    echo "[implicit] build FAILED. Last lines of $BUILD_DIR/build_implicit.log:"
    tail -n 40 "$BUILD_DIR/build_implicit.log"
    exit 1
  fi
  echo "[implicit] build ok"
fi

if [ ! -x "$EXE" ]; then
  echo "[implicit] missing executable $EXE"
  exit 1
fi

OUT="$BUILD_DIR/implicit_runs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
echo "[implicit] runs: $OUT"

run_mode() {
  local name="$1" bicgstab="$2"
  local d="$OUT/$name"
  mkdir -p "$d"
  cp "$PRM" "$d/parameters.prm"
  echo "[implicit] run $name (PRISMS_PF_D_GPU_BICGSTAB=$bicgstab) start: $(date +%T)"
  local t0=$SECONDS
  (cd "$d" && CUDA_VISIBLE_DEVICES="$DEVICE" DEAL_II_NUM_THREADS="$THREADS" \
     PRISMS_PF_D_GPU_BICGSTAB="$bicgstab" PRISMS_PF_TIMER_PATHS=1 \
     "$EXE" -i parameters.prm > run.log 2>&1)
  local rc=$?
  echo "[implicit] run $name exit $rc, $((SECONDS - t0)) s"
  grep -E "\[GPU BiCGStab\]|\[GPU operator\]" "$d/run.log" | head -3
  return $rc
}

status=0
run_mode cpu 0 || status=1
run_mode gpu 1 || status=1

check="$OUT/compare_gpu"
mkdir -p "$check"
ln -sfn "$OUT/cpu" "$check/cpu"
ln -sfn "$OUT/gpu" "$check/gpu"
echo "[implicit] compare cpu vs gpu"
python3 "$COMPARE" "$check" --fields c mu f_tot > "$check/compare.log" 2>&1
rc=$?
cat "$check/compare.log"
[ $rc -eq 0 ] || status=1

echo "[implicit] Newton/linear iterations at output increments:"
for name in cpu gpu; do
  echo "== $name"
  grep -E "Newton solve final residual|did not converge" "$OUT/$name/run.log" | head -12
done

echo "[implicit] timers:"
for name in cpu gpu; do
  echo "== $name"
  grep -E "^\[Timer\].*(> Solve Increment$|Nonlinear Solver$|Compute Operator$|D GPU BiCGStab|D H2D|D D2H)" \
    "$OUT/$name/run.log" | head -12
done

echo "[implicit] done: $(date), status $status ($([ $status -eq 0 ] && echo PASS || echo CHECK))"
exit $status
