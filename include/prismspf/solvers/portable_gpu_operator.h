#pragma once

// Experimental PRISMS-PF single-rank GPU matrix-free operator (deal.II 9.6).
// Generalizes the previously validated SingleGpuLaplaceOperator:
// the element operation is supplied as a template parameter.
// Intentionally bypasses Portable::MatrixFree::cell_loop() and MPI compress().
// NOT valid for multiple MPI ranks or nonzero ghost/import DoFs.

#ifndef PRISMS_PF_GPU
#  error "portable_gpu_operator.h requires PRISMS_PF_GPU"
#endif

#include <deal.II/base/memory_space.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/matrix_free/portable_matrix_free.h>

#include <prismspf/solvers/portable_cell_per_thread.h>
#include <prismspf/solvers/portable_operator_tuning.h>

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>

namespace prismspf
{
  // CellOperation must expose n_local_dofs and a device-callable operator():
  // operator()(unsigned int cell, const MatrixFree::Data*,
  //            Portable::SharedData<dim, Number>*, const Number*, Number*) const.
  template <int dim, int degree, typename Number, typename CellOperation>
  class SingleRankPortableOperator
  {
  public:
    using MatrixFree = dealii::Portable::MatrixFree<dim, Number>;
    using Vector = dealii::LinearAlgebra::distributed::Vector<
      Number, dealii::MemorySpace::Default>;
    using ExecutionSpace =
      typename dealii::MemorySpace::Default::kokkos_space::execution_space;
    using TeamPolicy = Kokkos::TeamPolicy<ExecutionSpace>;
    using TeamHandle = typename TeamPolicy::member_type;
    using ScratchView1D =
      Kokkos::View<Number *,
                   typename ExecutionSpace::scratch_memory_space,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using ScratchView2D =
      Kokkos::View<Number *[dim],
                   typename ExecutionSpace::scratch_memory_space,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

    explicit SingleRankPortableOperator(const MatrixFree &matrix_free)
      : matrix_free_(matrix_free)
    {}

    // Public for CUDA/Kokkos-generated kernel registration code.
    struct DeviceCellKernel
    {
      typename MatrixFree::Data gpu_data;
      const Number             *src;
      Number                   *dst;
      CellOperation             cell_operation;

      DeviceCellKernel(const typename MatrixFree::Data &data,
                       const Number                   *src_ptr,
                       Number                         *dst_ptr,
                       const CellOperation &cell_operation_in = CellOperation{})
        : gpu_data(data)
        , src(src_ptr)
        , dst(dst_ptr)
        , cell_operation(cell_operation_in)
      {}

      std::size_t
      team_shmem_size(int /*team_size*/) const
      {
        return ScratchView1D::shmem_size(CellOperation::n_local_dofs) +
               ScratchView2D::shmem_size(CellOperation::n_local_dofs);
      }

      DEAL_II_HOST_DEVICE void
      operator()(const TeamHandle &team_member) const
      {
        ScratchView1D values(team_member.team_shmem(),
                             CellOperation::n_local_dofs);
        ScratchView2D gradients(team_member.team_shmem(),
                                CellOperation::n_local_dofs);

        dealii::Portable::SharedData<dim, Number> shared_data(
          team_member, values, gradients);

        cell_operation(team_member.league_rank(),
                       &gpu_data,
                       &shared_data,
                       src,
                       dst);
      }
    };

    // The caller zeros dst, deals with Dirichlet conditions, and fences as
    // necessary. No data transfer, MPI ghost exchange or compress is invoked.
    void
    apply_cells(Vector &dst,
                const Vector &src,
                const CellOperation &cell_operation = CellOperation{}) const
    {
      check_single_rank_layout(dst, src);

      const unsigned int n_colors = static_cast<unsigned int>(
        matrix_free_.get_colored_graph().size());

      // Cell kernel (portable_operator_tuning.h): one cell per thread where
      // supported, otherwise the deal.II one-cell-per-team kernel below.
      if constexpr (CellPerThread::is_supported<dim, CellOperation>::value)
        {
          if (use_thread_kernel(n_colors))
            {
              apply_cells_per_thread(dst, src, cell_operation, n_colors);
              return;
            }
        }
      else if (ExperimentalGPU::requested_kernel() ==
               ExperimentalGPU::KernelChoice::thread)
        throw std::runtime_error(
          "PRISMS_PF_C_KERNEL=thread supports 2D PortableScalarPDECell "
          "operations only.");

      // 0 = Kokkos::AUTO (validated default). PRISMS_PF_C_TEAM_SIZE=N requests
      // N threads per cell team; vector_length stays 1.
      const int team_size = ExperimentalGPU::requested_team_size();

      for (unsigned int color = 0; color < n_colors; ++color)
        {
          const auto gpu_data = matrix_free_.get_data(color);
          if (gpu_data.n_cells == 0)
            continue;

          const ExecutionSpace exec;
          const TeamPolicy policy =
            (team_size == 0)
              ? TeamPolicy(exec, gpu_data.n_cells, Kokkos::AUTO)
              : TeamPolicy(exec, gpu_data.n_cells, team_size);
          const DeviceCellKernel kernel(gpu_data,
                                        src.get_values(),
                                        dst.get_values(),
                                        cell_operation);
          report_launch_once(policy, kernel, team_size, gpu_data.n_cells, n_colors);
          Kokkos::parallel_for("prismspf::single_rank_portable_operator",
                               policy,
                               kernel);
        }
    }

    // Standard operator interface: y = A*x, including constrained DoF copy.
    // The vectors remain resident on the GPU. No fence by design.
    void
    vmult(Vector &dst, const Vector &src) const
    {
      dst = Number(0);
      apply_cells(dst, src);
      matrix_free_.copy_constrained_values(src, dst);
    }

  private:
    // Thread kernel unless the team kernel is requested or the mesh has
    // hanging-node constraints (checked once per operation type; the mesh is
    // fixed in the GPU paths: no AMR). An explicit PRISMS_PF_C_KERNEL=thread
    // on a mesh with hanging nodes is an error instead of a fallback.
    bool
    use_thread_kernel(const unsigned int n_colors) const
    {
      using ExperimentalGPU::KernelChoice;
      const KernelChoice choice = ExperimentalGPU::requested_kernel();
      if (choice == KernelChoice::team)
        return false;

      static int hanging = -1; // -1: not checked, 0: none, 1: present
      if (hanging < 0)
        {
          hanging = 0;
          for (unsigned int color = 0; color < n_colors; ++color)
            {
              const auto gpu_data = matrix_free_.get_data(color);
              if (gpu_data.n_cells != 0 &&
                  CellPerThread::has_hanging_node_constraints(gpu_data))
                hanging = 1;
            }
          if (hanging == 1 && choice == KernelChoice::automatic)
            std::cout << "[GPU operator] hanging-node constraints found: "
                         "using the team kernel" << std::endl;
        }

      if (hanging == 1)
        {
          if (choice == KernelChoice::thread)
            throw std::runtime_error(
              "PRISMS_PF_C_KERNEL=thread does not support hanging-node "
              "constraints.");
          return false;
        }
      return true;
    }

    // One thread per cell (see portable_cell_per_thread.h).
    template <typename Op = CellOperation>
    void
    apply_cells_per_thread(Vector             &dst,
                           const Vector       &src,
                           const Op           &cell_operation,
                           const unsigned int  n_colors) const
    {
      using Kernel =
        CellPerThread::Kernel<dim, degree, Number, typename Op::pde_type>;
      using RangePolicy =
        Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<int>>;

      static bool checked = false;

      for (unsigned int color = 0; color < n_colors; ++color)
        {
          const auto gpu_data = matrix_free_.get_data(color);
          if (gpu_data.n_cells == 0)
            continue;

          const Kernel kernel{gpu_data,
                              src.get_values(),
                              dst.get_values(),
                              cell_operation.pde};

          if (!checked)
            std::cout << "[GPU operator] kernel=thread cell_dofs="
                      << CellOperation::n_local_dofs
                      << " cells=" << gpu_data.n_cells
                      << " colors=" << n_colors
                      << " use_coloring=" << gpu_data.use_coloring
                      << std::endl;

          Kokkos::parallel_for("prismspf::single_rank_portable_operator_thread",
                               RangePolicy(ExecutionSpace(), 0,
                                           static_cast<int>(gpu_data.n_cells)),
                               kernel);
        }
      checked = true;
    }

    // Validate a requested team size and print the effective launch
    // configuration once per cell operation type (one line, key=value).
    // In Kokkos 4.2 (CUDA), AUTO resolves to team_size_recommended().
    void
    report_launch_once(const TeamPolicy       &policy,
                       const DeviceCellKernel &kernel,
                       const int               requested_team_size,
                       const unsigned int      n_cells,
                       const unsigned int      n_colors) const
    {
      static bool reported = false;
      if (reported)
        return;

      const int max_team_size =
        policy.team_size_max(kernel, Kokkos::ParallelForTag());
      const int recommended_team_size =
        policy.team_size_recommended(kernel, Kokkos::ParallelForTag());

      if (requested_team_size > max_team_size)
        throw std::runtime_error(
          "PRISMS_PF_C_TEAM_SIZE=" + std::to_string(requested_team_size) +
          " exceeds the Kokkos team_size_max=" + std::to_string(max_team_size) +
          " for this cell kernel.");

      const int effective_team_size =
        (requested_team_size == 0) ? recommended_team_size : requested_team_size;

      std::cout << "[GPU operator] kernel=team cell_dofs="
                << CellOperation::n_local_dofs
                << " cells=" << n_cells << " colors=" << n_colors
                << " team_size=" << effective_team_size << " requested="
                << (requested_team_size == 0 ? std::string("AUTO")
                                             : std::to_string(requested_team_size))
                << " recommended=" << recommended_team_size
                << " max=" << max_team_size << " vector_length=1"
                << " team_shmem_bytes=" << kernel.team_shmem_size(effective_team_size)
                << std::endl;
      reported = true;
    }

    void
    check_single_rank_layout(const Vector &dst, const Vector &src) const
    {
      const auto &partitioner = matrix_free_.get_vector_partitioner();
      if (!partitioner || partitioner->n_mpi_processes() != 1 ||
          partitioner->n_ghost_indices() != 0 ||
          partitioner->n_import_indices() != 0)
        throw std::runtime_error(
          "SingleRankPortableOperator requires one MPI rank and zero "
          "ghost/import DoFs; multi-rank use requires proper communication.");

      if (src.get_partitioner().get() != partitioner.get() ||
          dst.get_partitioner().get() != partitioner.get())
        throw std::runtime_error(
          "SingleRankPortableOperator requires matching src/dst partitioners.");
    }

    const MatrixFree &matrix_free_;
  };
} // namespace prismspf
