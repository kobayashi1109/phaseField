# Host check of the one-cell-per-thread kernel

`test_cell_per_thread.cc` compiles `include/prismspf/solvers/portable_cell_per_thread.h`
on the CPU with minimal stand-ins for deal.II and Kokkos (`stub/`), and compares the
kernel with a direct (non sum-factorized) evaluation of the same weak form:
Q1/Q2, values+gradients (Allen–Cahn `GpuRHS` formula) and gradients only (Laplace
`GpuLHS`), Gauss–Lobatto and Gauss points, random non-symmetric inverse Jacobians.
A transposed-Jacobian reference must fail (sensitivity check).

```bash
cd benchmarks/gpu/host_check
g++ -std=c++20 -O2 -Wall -Wextra -I stub -I ../../../include test_cell_per_thread.cc -o test_cell_per_thread
./test_cell_per_thread
```

This checks the arithmetic only; GPU compilation and the CPU/GPU comparison are
done by the operator probes and `run_sweep.py`.
