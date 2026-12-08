#pragma once

// Stage-C kernel: one GPU thread evaluates one whole cell. Used by default
// for supported operations (see portable_operator_tuning.h);
// PRISMS_PF_C_KERNEL=team selects the deal.II one-cell-per-team kernel
// (DeviceCellKernel). Validated 2026-12-08 against the CPU path (operator
// probes, VTU, CG/PCG iterations, Allen-Cahn long run).
//
// Why: in the team kernel only 4 (Q1) or 9 (Q2) of the team threads work,
// every cell needs ~11-13 team barriers, and at most 32 cells run per SM.
// Here, consecutive threads take consecutive cells, so the per-cell arrays of
// Portable::MatrixFree::Data (LayoutLeft, cell index fastest) are read
// coalesced, and there are no barriers or shared memory.
//
// The arithmetic reproduces deal.II 9.6 Portable::FEEvaluation step by step
// (same shape matrices from Data, same contraction order and inverse
// Jacobian convention, same atomic or colored scatter).
// Limits: 2D, scalar, n_q_points_1d = degree + 1, values/gradients only,
// no hanging-node constraints (checked once on the host before launch).

#ifndef PRISMS_PF_GPU
#  error "portable_cell_per_thread.h requires PRISMS_PF_GPU"
#endif

#include <deal.II/base/tensor.h>
#include <deal.II/matrix_free/evaluation_flags.h>
#include <deal.II/matrix_free/hanging_nodes_internal.h>
#include <deal.II/matrix_free/portable_matrix_free.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cstddef>
#include <type_traits>

namespace prismspf
{
  namespace CellPerThread
  {
    // Serial version of deal.II 9.6 internal::apply_2d (one thread does all
    // n x n outputs). Lexicographic index: x + n * y.
    // shape layout (as in deal.II): shape[dof * n + quad].
    //   dof_to_quad = true : out[quad] = sum_k shape[k * n + quad] * in[k]
    //   dof_to_quad = false: out[dof]  = sum_k shape[dof * n + k] * in[k]
    // All outputs are computed before any is written, so in == out is fine.
    template <int n,
              int  direction,
              bool dof_to_quad,
              bool add,
              typename Number>
    KOKKOS_INLINE_FUNCTION void
    apply_2d(const Number *shape, const Number *in, Number *out)
    {
      Number t[n * n];
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
          {
            const int base_shape   = dof_to_quad ? j : j * n;
            const int stride_shape = dof_to_quad ? n : 1;
            const int base_in      = (direction == 0) ? (n * i) : i;
            const int stride_in    = (direction == 0) ? 1 : n;

            Number sum = shape[base_shape] * in[base_in];
            for (int k = 1; k < n; ++k)
              sum += shape[base_shape + k * stride_shape] *
                     in[base_in + k * stride_in];
            t[i + j * n] = sum;
          }

      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
          {
            const int destination =
              (direction == 0) ? (j + n * i) : (i + n * j);
            if constexpr (add)
              out[destination] += t[i + j * n];
            else
              out[destination] = t[i + j * n];
          }
    }

    // Quadrature-point view with the same interface as PortableScalarField
    // (get_value, get_gradient, set_value_term, set_gradient_term).
    // values[q], gradients[d * n_q + q] live in the calling thread.
    template <int dim, int n_q, typename Number, typename Data>
    class ScalarField
    {
    public:
      using Gradient = dealii::Tensor<1, dim, Number>;

      KOKKOS_INLINE_FUNCTION
      ScalarField(const Data  &data,
                  const int    cell,
                  const int    q,
                  Number      *values,
                  Number      *gradients)
        : data_(data)
        , cell_(cell)
        , q_(q)
        , values_(values)
        , gradients_(gradients)
      {}

      KOKKOS_INLINE_FUNCTION Number
      get_value() const
      {
        return values_[q_];
      }

      // Same as Portable::FEEvaluation::get_gradient().
      KOKKOS_INLINE_FUNCTION Gradient
      get_gradient() const
      {
        Gradient grad;
        for (int d_1 = 0; d_1 < dim; ++d_1)
          {
            Number tmp = 0.;
            for (int d_2 = 0; d_2 < dim; ++d_2)
              tmp += data_.inv_jacobian(cell_, q_, d_2, d_1) *
                     gradients_[d_2 * n_q + q_];
            grad[d_1] = tmp;
          }
        return grad;
      }

      // Same as Portable::FEEvaluation::submit_value().
      KOKKOS_INLINE_FUNCTION void
      set_value_term(const Number value) const
      {
        values_[q_] = value * data_.JxW(cell_, q_);
      }

      // Same as Portable::FEEvaluation::submit_gradient().
      KOKKOS_INLINE_FUNCTION void
      set_gradient_term(const Gradient &gradient) const
      {
        for (int d_1 = 0; d_1 < dim; ++d_1)
          {
            Number tmp = 0.;
            for (int d_2 = 0; d_2 < dim; ++d_2)
              tmp += data_.inv_jacobian(cell_, q_, d_1, d_2) * gradient[d_2];
            gradients_[d_1 * n_q + q_] = tmp * data_.JxW(cell_, q_);
          }
      }

    private:
      const Data &data_;
      int         cell_;
      int         q_;
      Number     *values_;
      Number     *gradients_;
    };

    // One thread = one cell. PDE: device functor with static evaluation_flags,
    // integration_flags and a templated operator()(ScalarField &) const.
    template <int dim, int degree, typename Number, typename PDE>
    struct Kernel
    {
      static_assert(dim == 2, "The cell-per-thread kernel supports 2D only.");

      using Data = typename dealii::Portable::MatrixFree<dim, Number>::Data;

      static constexpr int n_1d = degree + 1;
      static constexpr int n_q  = n_1d * n_1d;

      static constexpr unsigned int eval_flags =
        static_cast<unsigned int>(PDE::evaluation_flags);
      static constexpr unsigned int int_flags =
        static_cast<unsigned int>(PDE::integration_flags);
      static constexpr unsigned int flag_values =
        static_cast<unsigned int>(dealii::EvaluationFlags::values);
      static constexpr unsigned int flag_gradients =
        static_cast<unsigned int>(dealii::EvaluationFlags::gradients);

      static_assert((eval_flags & ~(flag_values | flag_gradients)) == 0 &&
                      (int_flags & ~(flag_values | flag_gradients)) == 0,
                    "The cell-per-thread kernel supports values and gradients "
                    "only.");

      static constexpr bool eval_values    = (eval_flags & flag_values) != 0;
      static constexpr bool eval_gradients = (eval_flags & flag_gradients) != 0;
      static constexpr bool int_values     = (int_flags & flag_values) != 0;
      static constexpr bool int_gradients  = (int_flags & flag_gradients) != 0;

      // Which 1D matrices the deal.II sequences below use.
      static constexpr bool need_co_gradients =
        (eval_values && eval_gradients) || (int_values && int_gradients);
      static constexpr bool need_shape_gradients =
        (eval_gradients && !eval_values) || (int_gradients && !int_values);

      Data          data;
      const Number *src;
      Number       *dst;
      PDE           pde;

      KOKKOS_FUNCTION void
      operator()(const int cell) const
      {
        Number shape_values[n_1d * n_1d];
        Number shape_gradients[n_1d * n_1d];
        Number co_shape_gradients[n_1d * n_1d];
        for (int i = 0; i < n_1d * n_1d; ++i)
          {
            shape_values[i] = data.shape_values(i);
            if constexpr (need_shape_gradients)
              shape_gradients[i] = data.shape_gradients(i);
            if constexpr (need_co_gradients)
              co_shape_gradients[i] = data.co_shape_gradients(i);
          }

        Number values[n_q];
        Number gradients[dim * n_q];

        // read_dof_values (hanging nodes excluded on the host).
        for (int i = 0; i < n_q; ++i)
          values[i] = src[data.local_to_global(cell, i)];

        // evaluate(): same branches and order as FEEvaluation::evaluate().
        if constexpr (eval_values && eval_gradients)
          {
            apply_2d<n_1d, 0, true, false>(shape_values, values, values);
            apply_2d<n_1d, 1, true, false>(shape_values, values, values);
            apply_2d<n_1d, 0, true, false>(co_shape_gradients, values, gradients);
            apply_2d<n_1d, 1, true, false>(co_shape_gradients,
                                           values,
                                           gradients + n_q);
          }
        else if constexpr (eval_gradients)
          {
            apply_2d<n_1d, 0, true, false>(shape_gradients, values, gradients);
            apply_2d<n_1d, 0, true, false>(shape_values, values, gradients + n_q);
            apply_2d<n_1d, 1, true, false>(shape_values, gradients, gradients);
            apply_2d<n_1d, 1, true, false>(shape_gradients,
                                           gradients + n_q,
                                           gradients + n_q);
          }
        else if constexpr (eval_values)
          {
            apply_2d<n_1d, 0, true, false>(shape_values, values, values);
            apply_2d<n_1d, 1, true, false>(shape_values, values, values);
          }

        // Quadrature-point operation.
        for (int q = 0; q < n_q; ++q)
          {
            ScalarField<dim, n_q, Number, Data> field(
              data, cell, q, values, gradients);
            pde(field);
          }

        // integrate(): same branches and order as FEEvaluation::integrate().
        if constexpr (int_values && int_gradients)
          {
            apply_2d<n_1d, 1, false, true>(co_shape_gradients,
                                           gradients + n_q,
                                           values);
            apply_2d<n_1d, 0, false, true>(co_shape_gradients, gradients, values);
            apply_2d<n_1d, 1, false, false>(shape_values, values, values);
            apply_2d<n_1d, 0, false, false>(shape_values, values, values);
          }
        else if constexpr (int_values)
          {
            apply_2d<n_1d, 0, false, false>(shape_values, values, values);
            apply_2d<n_1d, 1, false, false>(shape_values, values, values);
          }
        else if constexpr (int_gradients)
          {
            apply_2d<n_1d, 0, false, false>(shape_gradients, gradients, gradients);
            apply_2d<n_1d, 0, false, false>(shape_values,
                                            gradients + n_q,
                                            gradients + n_q);
            apply_2d<n_1d, 1, false, false>(shape_values, gradients, values);
            apply_2d<n_1d, 1, false, true>(shape_gradients,
                                           gradients + n_q,
                                           values);
          }

        // distribute_local_to_global().
        for (int i = 0; i < n_q; ++i)
          {
            Number *target = &dst[data.local_to_global(cell, i)];
            if (data.use_coloring)
              *target += values[i];
            else
              Kokkos::atomic_add(target, values[i]);
          }
      }
    };

    // True if any cell of this color carries hanging-node constraints.
    template <typename Data>
    bool
    has_hanging_node_constraints(const Data &data)
    {
      const auto mask = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                            data.constraint_mask);
      const std::size_t n =
        std::min<std::size_t>(mask.extent(0), static_cast<std::size_t>(data.n_cells));
      for (std::size_t i = 0; i < n; ++i)
        if (mask(i) !=
            dealii::internal::MatrixFreeFunctions::ConstraintKinds::unconstrained)
          return true;
      return false;
    }

    // CellOperation types usable by this kernel expose pde_type and pde
    // (PortableScalarPDECell does); only 2D is implemented.
    template <int dim, typename CellOperation, typename = void>
    struct is_supported : std::false_type
    {};

    template <int dim, typename CellOperation>
    struct is_supported<dim,
                        CellOperation,
                        std::void_t<typename CellOperation::pde_type>>
      : std::bool_constant<dim == 2>
    {};
  } // namespace CellPerThread
} // namespace prismspf
