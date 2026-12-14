#!/bin/bash
# Multi-field GPU check on s73: coupled Allen-Cahn / Cahn-Hilliard (c and n in
# one explicit block). Builds the library and the application with
# Makefile.gpu, runs the same problem on the CPU (PRISMS_PF_E_GPU_EXPLICIT=0),
# with the GPU bridge mode (=1) and with the GPU resident mode (=2), and
# compares every VTU output of the GPU runs with the CPU run.
#
#   nohup bash benchmarks/gpu/run_multifield_check.sh > multifield.log 2>&1 &
#
# Environment (defaults: the validated s73 setup of run_all_s73.sh):
#   SKIP_BUILD=1   skip make
#   BUILD_DIR      build directory (default: build/gpu)
#   DEVICE         GPU index for CUDA_VISIBLE_DEVICES (default: 0)
#   THREADS        DEAL_II_NUM_THREADS for all runs (default: 32)
#   PRM            parameter file (default: benchmarks/gpu/coupled_ac_ch.prm)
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
PRM="${PRM:-$ROOT/benchmarks/gpu/coupled_ac_ch.prm}"
EXE="$BUILD_DIR/coupled-ac-ch/main"
COMPARE="$ROOT/applications/allen_cahn/explicit/compare_allen_cahn_vtu.py"

echo "[multifield] repository: $ROOT ($(git rev-parse --short HEAD 2>/dev/null || echo unknown))"
echo "[multifield] start: $(date)"

if [ "${SKIP_BUILD:-0}" != "1" ]; then
  mkdir -p "$BUILD_DIR"
  echo "[multifield] build (log: $BUILD_DIR/build_multifield.log)"
  if ! make -f Makefile.gpu JOBS="$JOBS" BUILD_DIR="$BUILD_DIR" coupled-ac-ch \
       > "$BUILD_DIR/build_multifield.log" 2>&1; then
    echo "[multifield] build FAILED. Last lines of $BUILD_DIR/build_multifield.log:"
    tail -n 40 "$BUILD_DIR/build_multifield.log"
    exit 1
  fi
  echo "[multifield] build ok"
fi

if [ ! -x "$EXE" ]; then
  echo "[multifield] missing executable $EXE"
  exit 1
fi

OUT="$BUILD_DIR/multifield_runs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
echo "[multifield] runs: $OUT"

run_mode() {
  local name="$1" mode="$2"
  local d="$OUT/$name"
  mkdir -p "$d"
  cp "$PRM" "$d/parameters.prm"
  echo "[multifield] run $name (PRISMS_PF_E_GPU_EXPLICIT=$mode) start: $(date +%T)"
  local t0=$SECONDS
  (cd "$d" && CUDA_VISIBLE_DEVICES="$DEVICE" DEAL_II_NUM_THREADS="$THREADS" \
     PRISMS_PF_E_GPU_EXPLICIT="$mode" PRISMS_PF_TIMER_PATHS=1 \
     "$EXE" -i parameters.prm > run.log 2>&1)
  local rc=$?
  echo "[multifield] run $name exit $rc, $((SECONDS - t0)) s"
  grep -E "\[E1 GPU Explicit\]|\[GPU operator\]" "$d/run.log" | head -4
  return $rc
}

status=0
run_mode cpu 0 || status=1
run_mode gpu_bridge 1 || status=1
run_mode gpu_resident 2 || status=1

for name in gpu_bridge gpu_resident; do
  check="$OUT/compare_$name"
  mkdir -p "$check"
  ln -sfn "$OUT/cpu" "$check/cpu"
  ln -sfn "$OUT/$name" "$check/gpu"
  echo "[multifield] compare cpu vs $name"
  python3 "$COMPARE" "$check" > "$check/compare.log" 2>&1
  rc=$?
  cat "$check/compare.log"
  [ $rc -eq 0 ] || status=1
done

echo "[multifield] timers (E1 GPU RHS and InvM, Explicit Solver, total):"
for name in cpu gpu_bridge gpu_resident; do
  echo "== $name"
  grep -E "^\[Timer\].*(Explicit Solver|E1 GPU RHS and InvM|E1 H2D|E1 D2H|Solve Increment)" \
    "$OUT/$name/run.log" | head -8
done

echo "[multifield] done: $(date), status $status ($([ $status -eq 0 ] && echo PASS || echo CHECK))"
exit $status
