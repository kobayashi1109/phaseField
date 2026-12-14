# Experimental GPU solvers for PRISMS-PF

This development snapshot extends PRISMS-PF's matrix-free finite-element implementation with a single-rank GPU linear solver (CG and Jacobi PCG) and GPU-resident explicit time stepping for the scalar Allen–Cahn example. The existing CPU solver paths are retained. This is experimental work, not a general GPU backend for all PRISMS-PF applications.

## Requirements

Reference environment used for the November 2026 benchmarks: Linux, NVIDIA V100S/V100 GPUs, CUDA Toolkit 12.0, GCC 11.4, Open MPI 4.1.1, CMake 3.31.12, Kokkos 4.2.01, and deal.II 9.6.0 built with CUDA-enabled Kokkos support. CMake 3.25 or later is required by the original project. PRISMS-PF requires a C++20-capable configuration; deal.II must have compatible MPI, LAPACK, zlib, p4est, and index-width settings. Use the same MPI and Kokkos installations for deal.II, PRISMS-PF, and the examples. Configure the Kokkos architecture for the actual GPU. The NVIDIA driver, compiler and third-party libraries must be installed separately. The existing build may fetch vendored dependencies.

## Build

After cloning the development branch, enter the repository root. Set paths for your machine, not the paths on the original benchmark machine:

```bash
export CUDA_HOME=/path/to/cuda
export KOKKOS_ROOT=/path/to/kokkos-install
export MPI_ROOT=/path/to/openmpi-install
export DEAL_II_DIR=/path/to/dealii-install/lib/cmake/deal.II
export PATH="$MPI_ROOT/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$MPI_ROOT/lib:$KOKKOS_ROOT/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
make -f Makefile.gpu JOBS=4
```

The helper uses the original CMake build system and builds the core library before the applications. Executables: `build/gpu/laplace/main` and `build/gpu/allen-cahn/main`. To use a different build directory, set `BUILD_DIR`. To pass additional options to the original CMake configuration, set `CORE_EXTRA_ARGS` or `APP_EXTRA_ARGS`. A new build directory is recommended when changing compilers or dependency installations.

## Run the benchmarks

The input files `benchmarks/gpu/laplace.prm` and `benchmarks/gpu/allen_cahn.prm` are to be copied from the validated reference runs when preparing the repository snapshot. Use single-rank execution. The reference Allen–Cahn input has mesh adaptivity disabled, zero-normal-gradient natural boundary conditions, 200 time steps and dt = 0.0005.

```bash
# From the repository root, after building and including the reference inputs:
python3 benchmarks/gpu/run_benchmarks.py laplace --refs 5 6 7 8 9 --repeats 3
python3 benchmarks/gpu/run_benchmarks.py allen-cahn --refs 7 8 9 10 --repeats 1
```

For a quick functional check, use `--refs 5 --repeats 1` for Laplace, or `--refs 7 --repeats 1` for Allen–Cahn. Select a visible CUDA device with `--device`; set CPU threads with `--threads`. Each invocation creates a new output directory under `build/gpu/runs`. Logs, input copies and VTU outputs are retained there.

| Mode | PRISMS_PF_D_GPU_CG | PRISMS_PF_D_JACOBI | PRISMS_PF_E_GPU_EXPLICIT |
|---|---:|---:|---:|
| Laplace CPU CG | 0 | 0 | 0 |
| Laplace GPU CG | 1 | 0 | 0 |
| Laplace CPU Jacobi PCG | 0 | 1 | 0 |
| Laplace GPU Jacobi PCG | 1 | 1 | 0 |
| Allen–Cahn CPU | 0 | 0 | 0 |
| Allen–Cahn GPU Resident | 0 | 0 | 2 |

`PRISMS_PF_C_GPU_VMULT=0` and `PRISMS_PF_C_GPU_VERIFY=0` disable the earlier bridge/probe flags during these solver comparisons. Compare `Linear Solver` wall time for Laplace and `Solve Blocks` wall time for Allen–Cahn. These are application timing scopes, not isolated kernel times. The script rejects a reported linear solver convergence failure. Inspect the GPU execution-space/mode messages in the logs.

## Stage-C operator study (one command)

`benchmarks/gpu/run_all_s73.sh` builds with `Makefile.gpu` and then runs `benchmarks/gpu/run_sweep.py`, which performs the whole study in one go:

| Stage | What runs | Purpose |
|---|---|---|
| baseline | Laplace CPU/GPU CG/PCG (ref 5–9) and Allen–Cahn CPU/GPU resident (ref 7–10), 3 repeats, Kokkos AUTO | reproduce the 2026-11-24 numbers with the operator probe in every run |
| team | GPU runs with `PRISMS_PF_C_TEAM_SIZE` = 128, 64, 32, 16 | effect of threads per cell team |
| threads | operator probe with `DEAL_II_NUM_THREADS` = 1, 2, 4, 8, 16, 32 (largest refinement) | CPU reference scaling |
| mftasks (opt-in, `--stages ... mftasks`) | every Laplace/Allen–Cahn mode at the largest refinement with `PRISMS_PF_C_MF_TASKS` = each of `--mf-tasks` (default none, partition_color, color) | CPU MatrixFree setup time vs CPU cell-loop speed; VTU of every run against the default CPU run |
| ncu | Nsight Compute `--set full` on one cell-kernel launch per team size | occupancy, active threads per warp, memory, stall reasons |

```bash
bash benchmarks/gpu/run_all_s73.sh --quick                   # smoke test of every stage
nohup bash benchmarks/gpu/run_all_s73.sh > sweep.log 2>&1 &  # full study
```

Results go to `build/gpu/runs/sweep_<date>/`: `summary.md` (tables), `runs.csv` (one row per run), `environment.txt` (git, GPU clocks, load, other GPU processes) and one directory per run. Every GPU run is checked against the CPU result: the operator probe relative L2 error (< 1e-12) in every run, and the existing VTU comparison scripts for run 1 of each configuration. VTU files of thread/ncu runs and of team-sweep repeats run 2+ are deleted after the run unless `--keep-all-vtu` is given. `--resume --out DIR` continues an interrupted sweep. `python3 benchmarks/gpu/check_progress.py <log>` shows the progress of a running sweep (build progress, runs done/planned, rough remaining time, failures so far, processes and GPU use). `python3 benchmarks/gpu/run_sweep.py --help` lists all options.

Run-time switches (since the one-cell-per-thread kernel became the default, `PRISMS_PF_C_KERNEL=team` reproduces commit `c4fb9e84`):

| Variable | Default | Meaning |
|---|---|---|
| `PRISMS_PF_C_TEAM_SIZE` | AUTO | threads per cell team in `SingleRankPortableOperator::apply_cells()`; vector length stays 1 |
| `PRISMS_PF_C_PROBE` | Laplace 1, Allen–Cahn 0 | CPU/GPU operator probe after the solve |
| `PRISMS_PF_C_PROBE_REPEATS` | 500 | timed repetitions in the probe |
| `PRISMS_PF_C_COLORING` | 0 | 1 = deal.II Portable MatrixFree cell coloring: one launch per color, plain additions instead of atomics in the scatter |
| `PRISMS_PF_C_KERNEL` | auto | `auto`: one-cell-per-thread kernel (`include/prismspf/solvers/portable_cell_per_thread.h`) for 2D scalar `PortableScalarPDECell` operations without hanging nodes, otherwise the deal.II one-cell-per-team kernel; an explicit `PRISMS_PF_C_TEAM_SIZE` implies the team kernel. `team` / `thread` force one of them. Same arithmetic as deal.II 9.6 Portable FEEvaluation |
| `PRISMS_PF_TIMER_PATHS` | 0 | 1 = after the timing table, print one `[Timer] <wall s> <calls> <full section path>` line per section (the sweep sets it and writes the tree to section 7 of `summary.md`). New sections: `Init` > `Mesh`, `DoFHandlers`, `Constraints`, `MatrixFree` (> `MatrixFree CPU Shared` / `CPU Generic` / `Portable`), `InvM`, `Solver Init`; `Solve Blocks` > `Initial Condition` (increment 0), `IC Old Fields`, `MG Transfer`, `Pre/Post Solve Hook`; `Solve Increment` > `Time-dependent Constraints`, `NaN Check`, `Output`, `Solution Update` |
| `PRISMS_PF_C_MF_TASKS` | default | `tasks_parallel_scheme` of every CPU MatrixFree object (shared, generic, multigrid levels): `none`, `partition_partition`, `partition_color`, `color`. Unset keeps `partition_partition`. deal.II already uses `none` with one thread; with more threads `partition_partition` builds a cell connectivity graph and task graph in `MatrixFree::reinit()` (Allen–Cahn ref10: 2.3 s with 1 thread, 38.5 s with 32). The scheme also changes the cell order, so results can differ at round-off level. Also available without `PRISMS_PF_GPU` |

Device PDE functors (`GpuLHS`, `GpuRHS`) take the field as a template parameter (`template <typename ScalarField> operator()(ScalarField &field) const`) so that both kernels can call them.

`run_sweep.py --env KEY=VALUE` passes such a switch to every run (for example `--env PRISMS_PF_C_COLORING=1`), and `--team-sizes` accepts `AUTO` next to integers.

The first GPU operator launch prints one `[GPU operator]` line with the effective team size (AUTO resolves to Kokkos `team_size_recommended`). The probe prints CPU operator, GPU operator (zero + kernel + fence per call) and GPU kernel-only (back-to-back launches, one fence) times and a machine-readable `[Probe]` line.

## Multi-field explicit check (coupled Allen–Cahn / Cahn–Hilliard)

An explicit block with several scalar fields (here `c` and `n`) runs on the GPU with the multi-field one-cell-per-thread kernel (`include/prismspf/solvers/portable_multi_field.h`, launched by `portable_multi_field_operator.h`). The application supplies `compute_gpu_rhs_block()`; see `applications/coupled_allen_cahn_cahn_hilliard/custom_pde.h`. All fields of the block must be scalar, share one DoFHandler and have no affine constraints. Same limits as the single-field path otherwise (2D, one MPI rank, no AMR, no hanging nodes).

`benchmarks/gpu/run_multifield_check.sh` builds the application (`make -f Makefile.gpu coupled-ac-ch`), runs `benchmarks/gpu/coupled_ac_ch.prm` on the CPU (`PRISMS_PF_E_GPU_EXPLICIT=0`), in GPU bridge mode (`=1`) and GPU resident mode (`=2`), and compares every VTU output of the GPU runs with the CPU run:

```bash
nohup bash benchmarks/gpu/run_multifield_check.sh > multifield.log 2>&1 &
```

## Multi-field implicit check (implicit Cahn–Hilliard, GPU BiCGStab)

A Newton block with two scalar fields (here `c` and `mu`) can solve its linear systems on the GPU with `PRISMS_PF_D_GPU_BICGSTAB=1` (bridge mode: the right-hand side, the initial guess and the current values of the two fields are copied to the GPU for each linear solve, and the solution is copied back). The solver is a port of deal.II 9.6 `SolverBicgstab` without preconditioner (`portable_block_bicgstab.h`); the Jacobian is applied by the multi-input/output kernel (`MultiIOKernel`) through the application's `compute_gpu_lhs_block()` (see `applications/cahn_hilliard/implicit/custom_pde.h`). The Newton residual is still computed on the CPU. Requirements: solver type `bicgstab`, preconditioner none, two unconstrained scalar fields sharing one DoFHandler, no AMR, one MPI rank.

```bash
nohup bash benchmarks/gpu/run_implicit_multifield_check.sh > implicit.log 2>&1 &
```

runs `benchmarks/gpu/cahn_hilliard_implicit.prm` on the CPU and with the GPU BiCGStab, compares the VTU outputs (c, mu, f_tot) and prints the Newton/linear iteration counts and timers.

## Validation and limitations

The single-field examples use the same numerical formulation as the CPU version. The Jacobi inverse diagonal and lumped inverse mass vector are prepared on the CPU; their application is on the GPU. The explicit solver retains its primary solution on the GPU and synchronizes it for CPU postprocessing and output. Single MPI rank only; fixed meshes; no AMR or multi-GPU support; several coupled primary scalar fields are supported only within one explicit block (see above) in the resident explicit path. The CPU comparison runs use the CPU execution path of the same GPU-enabled build.

The reference results were obtained up to 1,050,625 DoFs. Validate on a new installation before interpreting performance. Performance varies with GPU, CPU, dependency builds, mesh and runtime environment. Keep upstream copyright notices and license files intact.
