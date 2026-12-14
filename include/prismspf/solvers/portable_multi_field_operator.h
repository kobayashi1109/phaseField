#pragma once

// Launches the multi-field one-cell-per-thread kernel
// (portable_multi_field.h) on one MPI rank. Like SingleRankPortableOperator,
// it bypasses Portable::MatrixFree::cell_loop() and MPI compress(), and is
// NOT valid for multiple MPI ranks or nonzero ghost/import DoFs.
//
// matrix_free is the Portable MatrixFree object of the first field of the
// block. The caller checks that every field of the block uses the same
// DoFHandler and has no affine constraints (see ExplicitSolver).

#ifndef PRISMS_PF_GPU
#  error "portable_multi_field_operator.h requires PRISMS_PF_GPU"
#endif

#include <deal.II/base/memory_space.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/matrix_free/portable_matrix_free.h>

#include <prismspf/solvers/portable_multi_field.h>

#include <Kokkos_Core.hpp>

#include <array>
#include <iostream>
#include <stdexcept>

namespace prismspf
{
  template <int dim, int degree, int n_fields, typename Number, typename PDE>
  class SingleRankPortableMultiFieldOperator
  {
  public:
    using MatrixFree = dealii::Portable::MatrixFree<dim, Number>;
    using Vector = dealii::LinearAlgebra::distributed::Vector<
      Number, dealii::MemorySpace::Default>;
    using ExecutionSpace =
      typename dealii::MemorySpace::Default::kokkos_space::execution_space;
    using Kernel = CellPerThread::MultiKernel<dim, degree, n_fields, Number, PDE>;

    explicit SingleRankPortableMultiFieldOperator(const MatrixFree &matrix_free)
      : matrix_free_(matrix_free)
    {}

    // Cell integrals only: the caller zeros dst and deals with constraints.
    // No data transfer, MPI ghost exchange, compress or fence.
    void
    apply_cells(const std::array<Vector *, n_fields>       &dst,
                const std::array<const Vector *, n_fields> &src,
                const PDE                                  &pde) const
    {
      for (int f = 0; f < n_fields; ++f)
        check_single_rank_layout(*dst[f], *src[f]);

      const unsigned int n_colors = static_cast<unsigned int>(
        matrix_free_.get_colored_graph().size());
      check_no_hanging_nodes(n_colors);

      using RangePolicy =
        Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<int>>;

      static bool reported = false;
      for (unsigned int color = 0; color < n_colors; ++color)
        {
          const auto gpu_data = matrix_free_.get_data(color);
          if (gpu_data.n_cells == 0)
            continue;

          Kernel kernel{gpu_data, {}, {}, pde};
          for (int f = 0; f < n_fields; ++f)
            {
              kernel.src[f] = src[f]->get_values();
              kernel.dst[f] = dst[f]->get_values();
            }

          if (!reported)
            std::cout << "[GPU operator] kernel=thread fields=" << n_fields
                      << " cells=" << gpu_data.n_cells
                      << " colors=" << n_colors
                      << " use_coloring=" << gpu_data.use_coloring
                      << std::endl;

          Kokkos::parallel_for(
            "prismspf::single_rank_portable_multi_field_operator",
            RangePolicy(ExecutionSpace(), 0, static_cast<int>(gpu_data.n_cells)),
            kernel);
        }
      reported = true;
    }

  private:
    // The mesh is fixed in the GPU explicit path (no AMR), so check once.
    void
    check_no_hanging_nodes(const unsigned int n_colors) const
    {
      static bool checked = false;
      if (checked)
        return;
      for (unsigned int color = 0; color < n_colors; ++color)
        {
          const auto gpu_data = matrix_free_.get_data(color);
          if (gpu_data.n_cells != 0 &&
              CellPerThread::has_hanging_node_constraints(gpu_data))
            throw std::runtime_error(
              "The multi-field GPU kernel does not support hanging-node "
              "constraints.");
        }
      checked = true;
    }

    void
    check_single_rank_layout(const Vector &dst, const Vector &src) const
    {
      const auto &partitioner = matrix_free_.get_vector_partitioner();
      if (!partitioner || partitioner->n_mpi_processes() != 1 ||
          partitioner->n_ghost_indices() != 0 ||
          partitioner->n_import_indices() != 0)
        throw std::runtime_error(
          "SingleRankPortableMultiFieldOperator requires one MPI rank and zero "
          "ghost/import DoFs.");

      if (src.locally_owned_size() != partitioner->locally_owned_size() ||
          dst.locally_owned_size() != partitioner->locally_owned_size())
        throw std::runtime_error(
          "SingleRankPortableMultiFieldOperator: vector sizes do not match the "
          "MatrixFree partitioner.");
    }

    const MatrixFree &matrix_free_;
  };

  // Same launch for MultiIOKernel: n_in inputs, n_out outputs (e.g. a Newton
  // Jacobian with inputs = changes + current state, outputs = fields).
  template <int dim,
            int degree,
            int n_in,
            int n_out,
            typename Number,
            typename PDE>
  class SingleRankPortableMultiIOOperator
  {
  public:
    using MatrixFree = dealii::Portable::MatrixFree<dim, Number>;
    using Vector = dealii::LinearAlgebra::distributed::Vector<
      Number, dealii::MemorySpace::Default>;
    using ExecutionSpace =
      typename dealii::MemorySpace::Default::kokkos_space::execution_space;
    using Kernel =
      CellPerThread::MultiIOKernel<dim, degree, n_in, n_out, Number, PDE>;

    explicit SingleRankPortableMultiIOOperator(const MatrixFree &matrix_free)
      : matrix_free_(matrix_free)
    {}

    // Cell integrals only: the caller zeros dst and deals with constraints.
    void
    apply_cells(const std::array<Vector *, n_out>     &dst,
                const std::array<const Vector *, n_in> &src,
                const PDE                              &pde) const
    {
      const auto &partitioner = matrix_free_.get_vector_partitioner();
      if (!partitioner || partitioner->n_mpi_processes() != 1 ||
          partitioner->n_ghost_indices() != 0 ||
          partitioner->n_import_indices() != 0)
        throw std::runtime_error(
          "SingleRankPortableMultiIOOperator requires one MPI rank and zero "
          "ghost/import DoFs.");
      for (int f = 0; f < n_in; ++f)
        if (src[f]->locally_owned_size() != partitioner->locally_owned_size())
          throw std::runtime_error(
            "SingleRankPortableMultiIOOperator: input size mismatch.");
      for (int f = 0; f < n_out; ++f)
        if (dst[f]->locally_owned_size() != partitioner->locally_owned_size())
          throw std::runtime_error(
            "SingleRankPortableMultiIOOperator: output size mismatch.");

      const unsigned int n_colors = static_cast<unsigned int>(
        matrix_free_.get_colored_graph().size());

      static bool checked = false;
      if (!checked)
        {
          for (unsigned int color = 0; color < n_colors; ++color)
            {
              const auto gpu_data = matrix_free_.get_data(color);
              if (gpu_data.n_cells != 0 &&
                  CellPerThread::has_hanging_node_constraints(gpu_data))
                throw std::runtime_error(
                  "The multi-field GPU kernel does not support hanging-node "
                  "constraints.");
            }
          std::cout << "[GPU operator] kernel=thread inputs=" << n_in
                    << " outputs=" << n_out << " colors=" << n_colors
                    << std::endl;
          checked = true;
        }

      using RangePolicy =
        Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<int>>;
      for (unsigned int color = 0; color < n_colors; ++color)
        {
          const auto gpu_data = matrix_free_.get_data(color);
          if (gpu_data.n_cells == 0)
            continue;
          Kernel kernel{gpu_data, {}, {}, pde};
          for (int f = 0; f < n_in; ++f)
            kernel.src[f] = src[f]->get_values();
          for (int f = 0; f < n_out; ++f)
            kernel.dst[f] = dst[f]->get_values();
          Kokkos::parallel_for(
            "prismspf::single_rank_portable_multi_io_operator",
            RangePolicy(ExecutionSpace(), 0, static_cast<int>(gpu_data.n_cells)),
            kernel);
        }
    }

  private:
    const MatrixFree &matrix_free_;
  };
} // namespace prismspf
