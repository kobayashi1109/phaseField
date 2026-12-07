#pragma once

// Opt-in CPU/GPU operator probe for the Allen-Cahn explicit RHS (stage C).
// Same structure as the Laplace probe in applications/laplace/main.cc.
// Measures ONLY the shared cell operator RHS(n_old): no inverse mass,
// no time stepping, no output. Enabled with PRISMS_PF_C_PROBE=1;
// PRISMS_PF_C_PROBE_REPEATS sets the timed repetitions (default 500).
// Single MPI rank only (same assumption as the GPU-resident explicit solver).

#ifndef PRISMS_PF_GPU
#  error "allen_cahn_operator_probe.h requires PRISMS_PF_GPU"
#endif

#include <prismspf/core/matrix_free_manager.h>
#include <prismspf/solvers/portable_operator_tuning.h>
#include <prismspf/solvers/portable_scalar_pde_operator.h>

#include <deal.II/base/mpi.h>
#include <deal.II/base/multithread_info.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/matrix_free/fe_evaluation.h>
#include <deal.II/matrix_free/matrix_free.h>
#include <deal.II/matrix_free/portable_matrix_free.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace prismspf
{

// CPU counterpart of CustomPDE::GpuRHS (solve block 1), written with
// dealii::FEEvaluation like CpuLaplaceCell. Same formula as compute_rhs():
//   eq_n  = n - dt*L*f'(n),  f'(n) = 4 n (n-1) (n-0.5)
//   eqx_n = -dt*kappa*L*grad(n)
template <int dim, int degree, typename Number>
struct CpuAllenCahnRHSCell
{
  using HostVector =
    dealii::LinearAlgebra::distributed::Vector<Number>;
  using ScalarValue = dealii::VectorizedArray<Number>;

  Number dt;
  Number mobility;
  Number gradient_energy;

  void apply(
    const dealii::MatrixFree<dim, Number> &data,
    HostVector &dst,
    const HostVector &src,
    const std::pair<unsigned int, unsigned int> &cell_range) const
  {
    dealii::FEEvaluation<dim, degree, degree + 1, 1, Number>
      fe_eval(data, 0);

    for (unsigned int cell = cell_range.first;
         cell < cell_range.second; ++cell)
    {
      fe_eval.reinit(cell);
      fe_eval.read_dof_values(src);
      fe_eval.evaluate(dealii::EvaluationFlags::values |
                       dealii::EvaluationFlags::gradients);

      for (unsigned int q = 0; q < fe_eval.n_q_points; ++q)
      {
        const ScalarValue n_val  = fe_eval.get_value(q);
        const auto        n_grad = fe_eval.get_gradient(q);
        const ScalarValue f_well =
          4.0 * n_val * (n_val - 1.0) * (n_val - 0.5);

        fe_eval.submit_value(n_val - dt * mobility * f_well, q);
        fe_eval.submit_gradient(-dt * gradient_energy * mobility * n_grad, q);
      }

      fe_eval.integrate(dealii::EvaluationFlags::values |
                        dealii::EvaluationFlags::gradients);
      fe_eval.distribute_local_to_global(dst);
    }
  }
};

// GpuRHS is CustomPDE<dim, degree, Number>::GpuRHS (aggregate {dt, L, kappa}).
template <unsigned int dim, unsigned int degree, typename Number, typename GpuRHS>
void
run_allen_cahn_operator_probe(const MatrixFreeManager<dim, Number> &matrix_free_manager,
                              const Number                          dt,
                              const Number                          mobility,
                              const Number                          gradient_energy)
{
  if (dealii::Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD) != 1)
    throw std::runtime_error("Allen-Cahn CPU/GPU probe requires one MPI process.");

  using HostVector = dealii::LinearAlgebra::distributed::Vector<Number>;
  using DeviceVector =
    dealii::LinearAlgebra::distributed::Vector<
      Number, dealii::MemorySpace::Default>;

  const auto &cpu_mf = matrix_free_manager.get_shared_matrix_free();
  const auto &portable_mf =
    matrix_free_manager.get_portable_shared_matrix_free(0);

  HostVector src_cpu;
  HostVector dst_cpu;
  DeviceVector src_gpu;
  DeviceVector dst_gpu;

  cpu_mf.initialize_dof_vector(src_cpu, 0);
  cpu_mf.initialize_dof_vector(dst_cpu, 0);
  portable_mf.initialize_dof_vector(src_gpu);
  portable_mf.initialize_dof_vector(dst_gpu);

  // Same device functor and operator as the GPU-resident explicit step.
  PortableScalarPDEOperator<dim, degree, Number, GpuRHS>
    gpu_operator(matrix_free_manager, 0);
  const GpuRHS gpu_pde{dt, mobility, gradient_energy};

  CpuAllenCahnRHSCell<dim, degree, Number> cpu_operator{dt, mobility, gradient_energy};

  const auto &portable_partitioner = portable_mf.get_vector_partitioner();
  if (!portable_partitioner ||
      portable_partitioner->n_ghost_indices() != 0 ||
      portable_partitioner->n_import_indices() != 0)
    throw std::runtime_error("Allen-Cahn probe requires zero ghost/import DoFs.");

  const unsigned int n_owned = src_cpu.locally_owned_size();
  if (n_owned != src_gpu.locally_owned_size())
    throw std::runtime_error("Host/device owned DoF counts differ.");

  // Deterministic input in [0, 1). No affine constraints in this example.
  for (unsigned int i = 0; i < n_owned; ++i)
    src_cpu.local_element(i) = static_cast<Number>(i % 101) / Number(101.0);

  using DeviceMemory = dealii::MemorySpace::Default::kokkos_space;
  using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
  using DeviceView = Kokkos::View<Number *, DeviceMemory, Unmanaged>;

  Kokkos::View<Number *, Kokkos::HostSpace> input_host(
    "allen_cahn_probe_input", n_owned);
  for (unsigned int i = 0; i < n_owned; ++i)
    input_host(i) = src_cpu.local_element(i);

  DeviceView input_gpu(src_gpu.get_values(), n_owned);
  Kokkos::deep_copy(input_gpu, input_host);
  Kokkos::fence();

  // --------------------------------------------------------------------------
  // One correctness check outside the timed loops.
  // --------------------------------------------------------------------------
  cpu_mf.cell_loop(&CpuAllenCahnRHSCell<dim, degree, Number>::apply,
                   &cpu_operator,
                   dst_cpu,
                   src_cpu,
                   true);

  dst_gpu = Number(0);
  gpu_operator.apply_cells(dst_gpu, src_gpu, gpu_pde);
  Kokkos::fence();

  DeviceView result_gpu(dst_gpu.get_values(), n_owned);
  Kokkos::View<Number *, Kokkos::HostSpace> result_host(
    "allen_cahn_probe_result", n_owned);
  Kokkos::deep_copy(result_host, result_gpu);

  double error_sq = 0.0;
  double ref_sq   = 0.0;
  double max_abs  = 0.0;
  for (unsigned int i = 0; i < n_owned; ++i)
    {
      const double ref = dst_cpu.local_element(i);
      const double err = result_host(i) - ref;
      error_sq += err * err;
      ref_sq += ref * ref;
      max_abs = std::max(max_abs, std::abs(err));
    }
  const double rel_l2 = std::sqrt(error_sq / std::max(ref_sq, 1.0e-300));

  // --------------------------------------------------------------------------
  // Warm-up, then timed loops (same scopes as the Laplace probe).
  // --------------------------------------------------------------------------
  constexpr int n_warmup = 10;
  const int     n_repeat = ExperimentalGPU::operator_probe_repeats();

  for (int i = 0; i < n_warmup; ++i)
    cpu_mf.cell_loop(&CpuAllenCahnRHSCell<dim, degree, Number>::apply,
                     &cpu_operator,
                     dst_cpu,
                     src_cpu,
                     true);

  for (int i = 0; i < n_warmup; ++i)
    {
      dst_gpu = Number(0);
      gpu_operator.apply_cells(dst_gpu, src_gpu, gpu_pde);
      Kokkos::fence();
    }

  using Clock = std::chrono::steady_clock;
  const auto ms = [](Clock::duration t) {
    return std::chrono::duration<double, std::milli>(t).count();
  };

  // CPU: cell_loop(..., true) includes destination zeroing.
  const auto cpu_start = Clock::now();
  for (int i = 0; i < n_repeat; ++i)
    cpu_mf.cell_loop(&CpuAllenCahnRHSCell<dim, degree, Number>::apply,
                     &cpu_operator,
                     dst_cpu,
                     src_cpu,
                     true);
  const auto cpu_end = Clock::now();

  // GPU operator: zeroing + kernel + fence, as in one E1 RHS evaluation.
  Kokkos::fence();
  const auto gpu_start = Clock::now();
  for (int i = 0; i < n_repeat; ++i)
    {
      dst_gpu = Number(0);
      gpu_operator.apply_cells(dst_gpu, src_gpu, gpu_pde);
      Kokkos::fence();
    }
  const auto gpu_end = Clock::now();

  // GPU kernel only: back-to-back launches and ONE fence.
  Kokkos::fence();
  const auto kernel_start = Clock::now();
  for (int i = 0; i < n_repeat; ++i)
    gpu_operator.apply_cells(dst_gpu, src_gpu, gpu_pde);
  Kokkos::fence();
  const auto kernel_end = Clock::now();

  const double cpu_avg_ms    = ms(cpu_end - cpu_start) / n_repeat;
  const double gpu_avg_ms    = ms(gpu_end - gpu_start) / n_repeat;
  const double kernel_avg_ms = ms(kernel_end - kernel_start) / n_repeat;
  const auto   n_cells =
    portable_mf.get_dof_handler().get_triangulation().n_active_cells();

  std::cout << std::scientific << std::setprecision(12);
  std::cout << "[AC probe] DoFs: " << portable_mf.get_dof_handler().n_dofs() << '\n';
  std::cout << "[AC probe] Relative L2 error: " << rel_l2 << '\n';
  std::cout << "[AC probe] Max abs error: " << max_abs << '\n';
  std::cout << "[AC probe] CPU operator: " << cpu_avg_ms << " ms\n";
  std::cout << "[AC probe] GPU operator: " << gpu_avg_ms << " ms\n";
  std::cout << "[AC probe] GPU kernel only: " << kernel_avg_ms << " ms\n";

  // One machine-readable line for benchmarks/gpu/run_sweep.py.
  std::cout << "[Probe] problem=allen_cahn"
            << " cells=" << n_cells
            << " dofs=" << portable_mf.get_dof_handler().n_dofs()
            << " repeats=" << n_repeat
            << " cpu_threads=" << dealii::MultithreadInfo::n_threads()
            << " requested_team_size=" << ExperimentalGPU::requested_team_size()
            << " cpu_ms=" << cpu_avg_ms
            << " gpu_ms=" << gpu_avg_ms
            << " gpu_kernel_ms=" << kernel_avg_ms
            << " rel_l2=" << rel_l2
            << " max_abs=" << max_abs << std::endl;
}

} // namespace prismspf
