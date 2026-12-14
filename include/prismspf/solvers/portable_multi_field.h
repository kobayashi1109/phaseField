#pragma once

// Multi-field version of the one-cell-per-thread kernel
// (portable_cell_per_thread.h). One GPU thread evaluates one cell for
// n_fields scalar fields at once, so a PDE can couple the fields at each
// quadrature point (e.g. Allen-Cahn + Cahn-Hilliard).
//
// All scalar fields in PRISMS-PF share one DoFHandler, so they share
// local_to_global, the shape matrices, JxW and the inverse Jacobians. The
// kernel therefore reads one Portable::MatrixFree::Data (from the first field
// of the block) and n_fields source/destination vectors.
//
// The arithmetic for each field is the same as the single-field kernel
// (same evaluate/integrate sequences, same inverse Jacobian convention).
// Limits: same as the single-field kernel (2D, scalar, values/gradients,
// n_q_points_1d = degree + 1, no hanging-node constraints). The launch is in
// portable_multi_field_operator.h.

#ifndef PRISMS_PF_GPU
#  error "portable_multi_field.h requires PRISMS_PF_GPU"
#endif

#include <prismspf/solvers/portable_cell_per_thread.h>


namespace prismspf
{
  namespace CellPerThread
  {
    // Quadrature-point view of n_fields scalar fields. The field index i is
    // the position of the field in the solve block (0, 1, ..., n_fields - 1,
    // in increasing global field index). Same member names as
    // FieldContainer, with the field index as the first argument.
    template <int dim, int n_q, int n_fields, typename Number, typename Data>
    class MultiScalarField
    {
    public:
      using Gradient = dealii::Tensor<1, dim, Number>;

      KOKKOS_INLINE_FUNCTION
      MultiScalarField(const Data  &data,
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
      get_value(const int i) const
      {
        return values_[i * n_q + q_];
      }

      KOKKOS_INLINE_FUNCTION Gradient
      get_gradient(const int i) const
      {
        const Number *gradients = gradients_ + i * dim * n_q;
        Gradient      grad;
        for (int d_1 = 0; d_1 < dim; ++d_1)
          {
            Number tmp = 0.;
            for (int d_2 = 0; d_2 < dim; ++d_2)
              tmp += data_.inv_jacobian(cell_, q_, d_2, d_1) *
                     gradients[d_2 * n_q + q_];
            grad[d_1] = tmp;
          }
        return grad;
      }

      KOKKOS_INLINE_FUNCTION void
      set_value_term(const int i, const Number value) const
      {
        values_[i * n_q + q_] = value * data_.JxW(cell_, q_);
      }

      KOKKOS_INLINE_FUNCTION void
      set_gradient_term(const int i, const Gradient &gradient) const
      {
        Number *gradients = gradients_ + i * dim * n_q;
        for (int d_1 = 0; d_1 < dim; ++d_1)
          {
            Number tmp = 0.;
            for (int d_2 = 0; d_2 < dim; ++d_2)
              tmp += data_.inv_jacobian(cell_, q_, d_1, d_2) * gradient[d_2];
            gradients[d_1 * n_q + q_] = tmp * data_.JxW(cell_, q_);
          }
      }

    private:
      const Data &data_;
      int         cell_;
      int         q_;
      Number     *values_;
      Number     *gradients_;
    };

    // One thread = one cell, n_fields fields. PDE: device functor with static
    // evaluation_flags, integration_flags (the same for all fields) and a
    // templated operator()(MultiField &) const.
    template <int dim, int degree, int n_fields, typename Number, typename PDE>
    struct MultiKernel
    {
      static_assert(dim == 2, "The cell-per-thread kernel supports 2D only.");
      static_assert(n_fields >= 1, "At least one field is required.");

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

      static constexpr bool need_co_gradients =
        (eval_values && eval_gradients) || (int_values && int_gradients);
      static constexpr bool need_shape_gradients =
        (eval_gradients && !eval_values) || (int_gradients && !int_values);

      // Plain arrays (not std::array) so that device code does not depend
      // on constexpr host functions.
      Data          data;
      const Number *src[n_fields];
      Number       *dst[n_fields];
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

        // Field f uses values[f * n_q ...] and gradients[f * dim * n_q ...].
        Number values[n_fields * n_q];
        Number gradients[n_fields * dim * n_q];

        // read_dof_values and evaluate() for each field. Same branches and
        // order as the single-field kernel.
        for (int f = 0; f < n_fields; ++f)
          {
            Number *val  = values + f * n_q;
            Number *grad = gradients + f * dim * n_q;

            for (int i = 0; i < n_q; ++i)
              val[i] = src[f][data.local_to_global(cell, i)];

            if constexpr (eval_values && eval_gradients)
              {
                apply_2d<n_1d, 0, true, false>(shape_values, val, val);
                apply_2d<n_1d, 1, true, false>(shape_values, val, val);
                apply_2d<n_1d, 0, true, false>(co_shape_gradients, val, grad);
                apply_2d<n_1d, 1, true, false>(co_shape_gradients,
                                               val,
                                               grad + n_q);
              }
            else if constexpr (eval_gradients)
              {
                apply_2d<n_1d, 0, true, false>(shape_gradients, val, grad);
                apply_2d<n_1d, 0, true, false>(shape_values, val, grad + n_q);
                apply_2d<n_1d, 1, true, false>(shape_values, grad, grad);
                apply_2d<n_1d, 1, true, false>(shape_gradients,
                                               grad + n_q,
                                               grad + n_q);
              }
            else if constexpr (eval_values)
              {
                apply_2d<n_1d, 0, true, false>(shape_values, val, val);
                apply_2d<n_1d, 1, true, false>(shape_values, val, val);
              }
          }

        // Quadrature-point operation (all fields at once).
        for (int q = 0; q < n_q; ++q)
          {
            MultiScalarField<dim, n_q, n_fields, Number, Data> field(
              data, cell, q, values, gradients);
            pde(field);
          }

        // integrate() and distribute_local_to_global() for each field.
        for (int f = 0; f < n_fields; ++f)
          {
            Number *val  = values + f * n_q;
            Number *grad = gradients + f * dim * n_q;

            if constexpr (int_values && int_gradients)
              {
                apply_2d<n_1d, 1, false, true>(co_shape_gradients,
                                               grad + n_q,
                                               val);
                apply_2d<n_1d, 0, false, true>(co_shape_gradients, grad, val);
                apply_2d<n_1d, 1, false, false>(shape_values, val, val);
                apply_2d<n_1d, 0, false, false>(shape_values, val, val);
              }
            else if constexpr (int_values)
              {
                apply_2d<n_1d, 0, false, false>(shape_values, val, val);
                apply_2d<n_1d, 1, false, false>(shape_values, val, val);
              }
            else if constexpr (int_gradients)
              {
                apply_2d<n_1d, 0, false, false>(shape_gradients, grad, grad);
                apply_2d<n_1d, 0, false, false>(shape_values,
                                                grad + n_q,
                                                grad + n_q);
                apply_2d<n_1d, 1, false, false>(shape_values, grad, val);
                apply_2d<n_1d, 1, false, true>(shape_gradients,
                                               grad + n_q,
                                               val);
              }

            for (int i = 0; i < n_q; ++i)
              {
                Number *target = &dst[f][data.local_to_global(cell, i)];
                if (data.use_coloring)
                  *target += val[i];
                else
                  Kokkos::atomic_add(target, val[i]);
              }
          }
      }
    };

    // Quadrature-point view with separate inputs and outputs, for operators
    // whose inputs are not the fields they write (e.g. a Newton Jacobian:
    // inputs = change of each field + current state, outputs = each field).
    // Inputs: get_value(i), get_gradient(i), i < n_in. Outputs:
    // set_value_term(j, .), set_gradient_term(j, .), j < n_out. An output term
    // that is not set contributes zero.
    template <int dim, int n_q, int n_in, int n_out, typename Number, typename Data>
    class MultiIOField
    {
    public:
      using Gradient = dealii::Tensor<1, dim, Number>;

      KOKKOS_INLINE_FUNCTION
      MultiIOField(const Data   &data,
                   const int     cell,
                   const int     q,
                   const Number *in_values,
                   const Number *in_gradients,
                   Number       *out_values,
                   Number       *out_gradients)
        : data_(data)
        , cell_(cell)
        , q_(q)
        , in_values_(in_values)
        , in_gradients_(in_gradients)
        , out_values_(out_values)
        , out_gradients_(out_gradients)
      {}

      KOKKOS_INLINE_FUNCTION Number
      get_value(const int i) const
      {
        return in_values_[i * n_q + q_];
      }

      KOKKOS_INLINE_FUNCTION Gradient
      get_gradient(const int i) const
      {
        const Number *gradients = in_gradients_ + i * dim * n_q;
        Gradient      grad;
        for (int d_1 = 0; d_1 < dim; ++d_1)
          {
            Number tmp = 0.;
            for (int d_2 = 0; d_2 < dim; ++d_2)
              tmp += data_.inv_jacobian(cell_, q_, d_2, d_1) *
                     gradients[d_2 * n_q + q_];
            grad[d_1] = tmp;
          }
        return grad;
      }

      KOKKOS_INLINE_FUNCTION void
      set_value_term(const int j, const Number value) const
      {
        out_values_[j * n_q + q_] = value * data_.JxW(cell_, q_);
      }

      KOKKOS_INLINE_FUNCTION void
      set_gradient_term(const int j, const Gradient &gradient) const
      {
        Number *gradients = out_gradients_ + j * dim * n_q;
        for (int d_1 = 0; d_1 < dim; ++d_1)
          {
            Number tmp = 0.;
            for (int d_2 = 0; d_2 < dim; ++d_2)
              tmp += data_.inv_jacobian(cell_, q_, d_1, d_2) * gradient[d_2];
            gradients[d_1 * n_q + q_] = tmp * data_.JxW(cell_, q_);
          }
      }

    private:
      const Data   &data_;
      int           cell_;
      int           q_;
      const Number *in_values_;
      const Number *in_gradients_;
      Number       *out_values_;
      Number       *out_gradients_;
    };

    // One thread = one cell, n_in input fields and n_out output fields that
    // share one DoFHandler. All inputs are evaluated with values and
    // gradients; PDE::integration_flags (values and/or gradients) applies to
    // all outputs. Same evaluate/integrate sequences as the other kernels.
    template <int dim,
              int degree,
              int n_in,
              int n_out,
              typename Number,
              typename PDE>
    struct MultiIOKernel
    {
      static_assert(dim == 2, "The cell-per-thread kernel supports 2D only.");
      static_assert(n_in >= 1 && n_out >= 1, "At least one input and output.");

      using Data = typename dealii::Portable::MatrixFree<dim, Number>::Data;

      static constexpr int n_1d = degree + 1;
      static constexpr int n_q  = n_1d * n_1d;

      static constexpr unsigned int int_flags =
        static_cast<unsigned int>(PDE::integration_flags);
      static constexpr unsigned int flag_values =
        static_cast<unsigned int>(dealii::EvaluationFlags::values);
      static constexpr unsigned int flag_gradients =
        static_cast<unsigned int>(dealii::EvaluationFlags::gradients);

      static_assert((int_flags & ~(flag_values | flag_gradients)) == 0,
                    "The cell-per-thread kernel supports values and gradients "
                    "only.");

      static constexpr bool int_values    = (int_flags & flag_values) != 0;
      static constexpr bool int_gradients = (int_flags & flag_gradients) != 0;

      Data          data;
      const Number *src[n_in];
      Number       *dst[n_out];
      PDE           pde;

      KOKKOS_FUNCTION void
      operator()(const int cell) const
      {
        Number shape_values[n_1d * n_1d];
        Number shape_gradients[n_1d * n_1d];
        Number co_shape_gradients[n_1d * n_1d];
        for (int i = 0; i < n_1d * n_1d; ++i)
          {
            shape_values[i]       = data.shape_values(i);
            shape_gradients[i]    = data.shape_gradients(i);
            co_shape_gradients[i] = data.co_shape_gradients(i);
          }

        Number in_values[n_in * n_q];
        Number in_gradients[n_in * dim * n_q];

        // read_dof_values and evaluate(values | gradients) for each input.
        for (int f = 0; f < n_in; ++f)
          {
            Number *val  = in_values + f * n_q;
            Number *grad = in_gradients + f * dim * n_q;
            for (int i = 0; i < n_q; ++i)
              val[i] = src[f][data.local_to_global(cell, i)];
            apply_2d<n_1d, 0, true, false>(shape_values, val, val);
            apply_2d<n_1d, 1, true, false>(shape_values, val, val);
            apply_2d<n_1d, 0, true, false>(co_shape_gradients, val, grad);
            apply_2d<n_1d, 1, true, false>(co_shape_gradients, val, grad + n_q);
          }

        Number out_values[n_out * n_q];
        Number out_gradients[n_out * dim * n_q];
        for (int i = 0; i < n_out * n_q; ++i)
          out_values[i] = 0.;
        for (int i = 0; i < n_out * dim * n_q; ++i)
          out_gradients[i] = 0.;

        for (int q = 0; q < n_q; ++q)
          {
            MultiIOField<dim, n_q, n_in, n_out, Number, Data> field(
              data, cell, q, in_values, in_gradients, out_values, out_gradients);
            pde(field);
          }

        for (int f = 0; f < n_out; ++f)
          {
            Number *val  = out_values + f * n_q;
            Number *grad = out_gradients + f * dim * n_q;

            if constexpr (int_values && int_gradients)
              {
                apply_2d<n_1d, 1, false, true>(co_shape_gradients,
                                               grad + n_q,
                                               val);
                apply_2d<n_1d, 0, false, true>(co_shape_gradients, grad, val);
                apply_2d<n_1d, 1, false, false>(shape_values, val, val);
                apply_2d<n_1d, 0, false, false>(shape_values, val, val);
              }
            else if constexpr (int_values)
              {
                apply_2d<n_1d, 0, false, false>(shape_values, val, val);
                apply_2d<n_1d, 1, false, false>(shape_values, val, val);
              }
            else if constexpr (int_gradients)
              {
                apply_2d<n_1d, 0, false, false>(shape_gradients, grad, grad);
                apply_2d<n_1d, 0, false, false>(shape_values,
                                                grad + n_q,
                                                grad + n_q);
                apply_2d<n_1d, 1, false, false>(shape_values, grad, val);
                apply_2d<n_1d, 1, false, true>(shape_gradients,
                                               grad + n_q,
                                               val);
              }

            for (int i = 0; i < n_q; ++i)
              {
                Number *target = &dst[f][data.local_to_global(cell, i)];
                if (data.use_coloring)
                  *target += val[i];
                else
                  Kokkos::atomic_add(target, val[i]);
              }
          }
      }
    };
  } // namespace CellPerThread

} // namespace prismspf
