# Host checks (no GPU, deal.II or Kokkos needed)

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

`test_multi_field.cc` checks the multi-field kernel (`portable_multi_field.h`): with
one field it must equal the single-field kernel bit for bit; with two fields and the
coupled Allen–Cahn/Cahn–Hilliard formula it must match a direct evaluation; swapping
the two fields must fail (sensitivity check).

```bash
g++ -std=c++20 -O2 -Wall -Wextra -I stub -I ../../../include test_multi_field.cc -o test_multi_field
./test_multi_field
```

`test_multi_field.cc` also checks the multi-input/output kernel (`MultiIOKernel`, used for
the implicit Cahn–Hilliard Jacobian: inputs change(c), change(mu), c; outputs c, mu).

`test_block_bicgstab.cc` checks `block_bicgstab_solve()` (`portable_block_bicgstab.h`, the
port of deal.II 9.6 SolverBicgstab used on the GPU) on a small nonsymmetric 2x2-block system
against a dense direct solve (needs no stubs):

```bash
g++ -std=c++20 -O2 -Wall -Wextra -I ../../../include test_block_bicgstab.cc -o test_block_bicgstab
./test_block_bicgstab
```

This checks the arithmetic only; GPU compilation and the CPU/GPU comparison are
done by the operator probes and `run_sweep.py`.

`test_tuning.cc` compiles `include/prismspf/solvers/portable_operator_tuning.h` and
calls every switch the solvers and probes use; the argument is the expected kernel
choice for the current environment.

```bash
g++ -std=c++20 -O2 -Wall -Wextra -I ../../../include test_tuning.cc -o test_tuning
./test_tuning automatic && PRISMS_PF_C_TEAM_SIZE=64 ./test_tuning team \
  && PRISMS_PF_C_KERNEL=thread ./test_tuning thread && PRISMS_PF_C_KERNEL=team ./test_tuning team
```
