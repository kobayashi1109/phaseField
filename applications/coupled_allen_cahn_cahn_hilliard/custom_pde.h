// SPDX-FileCopyrightText: © 2026 PRISMS Center at the University of Michigan
// SPDX-License-Identifier: GNU Lesser General Public Version 2.1

#include <prismspf/core/pde_operator_base.h>

#ifdef PRISMS_PF_GPU
#  include <prismspf/solvers/portable_multi_field_operator.h>
#endif

#include <random>

PRISMS_PF_BEGIN_NAMESPACE

template <unsigned int dim, unsigned int degree, typename number>
class CustomPDE : public PDEOperatorBase<dim, degree, number>
{
public:
  using ScalarValue = dealii::VectorizedArray<number>;
  using ScalarGrad  = dealii::Tensor<1, dim, ScalarValue>;
  using ScalarHess  = dealii::Tensor<2, dim, ScalarValue>;
  using VectorValue = dealii::Tensor<1, dim, ScalarValue>;
  using VectorGrad  = dealii::Tensor<2, dim, ScalarValue>;
  using VectorHess  = dealii::Tensor<3, dim, ScalarValue>;
  using PDEOperatorBase<dim, degree, number>::get_user_inputs;
  using PDEOperatorBase<dim, degree, number>::get_pf_tools;

  /**
   * @brief Constructor.
   */
  CustomPDE(const UserInputParameters<dim> &_user_inputs, PhaseFieldTools<dim> &_pf_tools)
    : PDEOperatorBase<dim, degree, number>(_user_inputs, _pf_tools)
    , Mc(get_user_inputs().user_constants.get_double("Mc"))
    , Mn(get_user_inputs().user_constants.get_double("Mn"))
    , Kn(get_user_inputs().user_constants.get_double("Kn"))
    , center1(get_user_inputs().user_constants.get_rank_1_tensor("center1"))
    , center2(get_user_inputs().user_constants.get_rank_1_tensor("center2"))
    , radius1(get_user_inputs().user_constants.get_double("radius1"))
    , radius2(get_user_inputs().user_constants.get_double("radius2"))
    , matrix_concentration(
        get_user_inputs().user_constants.get_double("matrix_concentration"))
  {}

private:
  void
  set_initial_condition([[maybe_unused]] const unsigned int       &index,
                        [[maybe_unused]] const unsigned int       &component,
                        [[maybe_unused]] const dealii::Point<dim> &point,
                        [[maybe_unused]] number                   &scalar_value,
                        [[maybe_unused]] number &vector_component_value) const override
  {
    double dist1 = point.distance(center1);
    double dist2 = point.distance(center2);

    if (index == 0)
      {
        scalar_value = matrix_concentration;
        scalar_value += 0.5 * (0.125) * (1.0 - std::tanh((dist1 - radius1) / (1.0)));
        scalar_value += 0.5 * (0.125) * (1.0 - std::tanh((dist2 - radius2) / (1.0)));
      }
    else
      {
        scalar_value += 0.5 * (1.0 - std::tanh((dist1 - radius1) / (1.0)));
        scalar_value += 0.5 * (1.0 - std::tanh((dist2 - radius2) / (1.0)));
      }
  }

  void
  compute_rhs(FieldContainer<dim, degree, number> &variable_list,
              const SimulationTimer               &sim_timer,
              unsigned int                         solve_block_id) const override
  {
    const double     dt = sim_timer.get_timestep();
    constexpr double a0 = -1.6704;
    constexpr double a1 = -4.776;
    constexpr double a2 = 5.1622;
    constexpr double a3 = -2.7375;
    constexpr double a4 = 1.3687;
    constexpr double b0 = -1.5924;
    constexpr double b1 = -5.9746;
    constexpr double b2 = 5.0;

    if (solve_block_id == 0) // explicit
      {
        // --- Getting the values and derivatives of the model variables ---

        const ScalarValue c  = variable_list.template get_value<Scalar, OldOne>(0);
        const ScalarGrad  cx = variable_list.template get_gradient<Scalar, OldOne>(0);

        const ScalarValue n  = variable_list.template get_value<Scalar, OldOne>(1);
        const ScalarGrad  nx = variable_list.template get_gradient<Scalar, OldOne>(1);

        // --- Setting the expressions for the terms in the governing equations ---

        const ScalarValue c2 = c * c;
        const ScalarValue c3 = c * c2;
        const ScalarValue c4 = c2 * c2;

        const ScalarValue n2 = n * n;
        const ScalarValue n3 = n * n2;
        const ScalarValue n4 = n2 * n2;
        const ScalarValue n5 = n * n4;

        // Free energy for each phase and their first and second derivatives

        ScalarValue fa    = a0 + a1 * c + a2 * c2 + a3 * c3 + a4 * c4;
        ScalarValue fa_c  = a1 + 2 * a2 * c + 3 * a3 * c2 + 4 * a4 * c3;
        ScalarValue fa_cc = 2 * a2 + 6 * a3 * c + 12 * a4 * c2;

        ScalarValue fb    = b0 + b1 * c + b2 * c2;
        ScalarValue fb_c  = b1 + 2 * b2 * c;
        ScalarValue fb_cc = 2 * b2;

        // Interpolation function and its derivative
        ScalarValue h  = 10.0 * n3 - 15.0 * n4 + 6.0 * n5;
        ScalarValue hn = 30.0 * n2 - 60.0 * n3 + 30.0 * n4;

        // RHS equations
        ScalarGrad mu_grad =
          -(cx * ((1.0 - h) * fa_cc + h * fb_cc) + nx * ((fb_c - fa_c) * hn));
        ScalarGrad  dcdt_vec = Mc * -mu_grad;
        ScalarValue dndt_val = -Mn * (fb - fa) * hn;
        ScalarGrad  dndt_vec = Kn * Mn * nx;

        // --- Submitting the terms for the governing equations ---

        // Terms for the equation to evolve the concentration
        variable_list.set_value_term(0, c);
        variable_list.set_gradient_term(0, -dt * dcdt_vec);

        // Terms for the equation to evolve the order parameter
        variable_list.set_value_term(1, n + dt * dndt_val);
        variable_list.set_gradient_term(1, -dt * dndt_vec);
      }
    else if (solve_block_id == 1) // postprocess
      {
        // --- Getting the values and derivatives of the model variables ---

        // c
        const ScalarValue c  = variable_list.template get_value<Scalar, Current>(0);
        const ScalarGrad  cx = variable_list.template get_gradient<Scalar, Current>(0);

        // n
        const ScalarValue n  = variable_list.template get_value<Scalar, Current>(1);
        const ScalarGrad  nx = variable_list.template get_gradient<Scalar, Current>(1);

        // --- Setting the expressions for the terms in the postprocessing expressions
        // ---
        const ScalarValue c2 = c * c;
        const ScalarValue c3 = c * c2;
        const ScalarValue c4 = c2 * c2;

        const ScalarValue n2 = n * n;
        const ScalarValue n3 = n * n2;
        const ScalarValue n4 = n2 * n2;
        const ScalarValue n5 = n * n4;

        // Free energy for each phase and their first and second derivatives
        ScalarValue fa = a0 + a1 * c + a2 * c2 + a3 * c3 + a4 * c4;
        ScalarValue fb = b0 + b1 * c + b2 * c2;

        // Interpolation function and its derivative
        ScalarValue h = 10.0 * n3 - 15.0 * n4 + 6.0 * n5;

        // The homogeneous free energy
        ScalarValue f_chem = (1.0 - h) * fa + h * fb;

        // The gradient free energy
        ScalarValue f_grad = 0.5 * Kn * nx * nx;

        // The total free energy
        ScalarValue f_tot = f_chem + f_grad;

        // The magnitude of the gradient of c
        ScalarValue mag_grad_c = cx.norm();

        // --- Submitting the terms for the postprocessing expressions ---
        variable_list.set_value_term(2, f_tot);
        variable_list.set_value_term(3, mag_grad_c);
      }
  }

#ifdef PRISMS_PF_GPU
  using DeviceVector = typename PDEOperatorBase<dim, degree, number>::DeviceVector;

public:
  // Public for CUDA/Kokkos-generated kernel registration code.
  // Device-callable version of the CPU RHS of the primary explicit block
  // (solve block 0). Field 0 is c and field 1 is n (the order of the block's
  // field indices). The inputs are old_1(c) and old_1(n). Inverse mass
  // scaling is done by the solver.
  struct GpuRHS
  {
    number dt;
    number Mc;
    number Mn;
    number Kn;

    // deal.II 9.6's EvaluationFlags::operator| is not constexpr.
    static constexpr auto evaluation_flags =
      static_cast<decltype(dealii::EvaluationFlags::values)>(
        static_cast<unsigned int>(dealii::EvaluationFlags::values) |
        static_cast<unsigned int>(dealii::EvaluationFlags::gradients));

    static constexpr auto integration_flags = evaluation_flags;

    // Same formula and order of operations as compute_rhs() above.
    template <typename MultiField>
    DEAL_II_HOST_DEVICE void
    operator()(MultiField &field) const
    {
      constexpr number a0 = -1.6704;
      constexpr number a1 = -4.776;
      constexpr number a2 = 5.1622;
      constexpr number a3 = -2.7375;
      constexpr number a4 = 1.3687;
      constexpr number b0 = -1.5924;
      constexpr number b1 = -5.9746;
      constexpr number b2 = 5.0;

      const number c  = field.get_value(0);
      const auto   cx = field.get_gradient(0);

      const number n  = field.get_value(1);
      const auto   nx = field.get_gradient(1);

      const number c2 = c * c;
      const number c3 = c * c2;
      const number c4 = c2 * c2;

      const number n2 = n * n;
      const number n3 = n * n2;
      const number n4 = n2 * n2;
      const number n5 = n * n4;

      // Free energy for each phase and their first and second derivatives
      const number fa    = a0 + a1 * c + a2 * c2 + a3 * c3 + a4 * c4;
      const number fa_c  = a1 + 2 * a2 * c + 3 * a3 * c2 + 4 * a4 * c3;
      const number fa_cc = 2 * a2 + 6 * a3 * c + 12 * a4 * c2;

      const number fb    = b0 + b1 * c + b2 * c2;
      const number fb_c  = b1 + 2 * b2 * c;
      const number fb_cc = 2 * b2;

      // Interpolation function and its derivative
      const number h  = number(10.0) * n3 - number(15.0) * n4 + number(6.0) * n5;
      const number hn = number(30.0) * n2 - number(60.0) * n3 + number(30.0) * n4;

      // RHS equations
      const auto mu_grad =
        -(cx * ((number(1.0) - h) * fa_cc + h * fb_cc) + nx * ((fb_c - fa_c) * hn));
      const auto   dcdt_vec = Mc * -mu_grad;
      const number dndt_val = -Mn * (fb - fa) * hn;
      const auto   dndt_vec = Kn * Mn * nx;

      // Terms for the equation to evolve the concentration
      field.set_value_term(0, c);
      field.set_gradient_term(0, -dt * dcdt_vec);

      // Terms for the equation to evolve the order parameter
      field.set_value_term(1, n + dt * dndt_val);
      field.set_gradient_term(1, -dt * dndt_vec);
    }
  };

private:
  bool
  supports_gpu_rhs(unsigned int solve_block_id) const override
  {
    return solve_block_id == 0;
  }

  // The primary block depends only on the old values of its own fields (c, n).
  // The postprocess block reads Current c and n at output increments only.
  // This example has no pre/post solve hooks.
  bool
  supports_gpu_resident_explicit(unsigned int solve_block_id) const override
  {
    return solve_block_id == 0;
  }

  bool
  compute_gpu_rhs_block(unsigned int                             solve_block_id,
                        const std::vector<unsigned int>         &field_indices,
                        const MatrixFreeManager<dim, number>    &manager,
                        const SimulationTimer                   &sim_timer,
                        const std::vector<DeviceVector *>       &dst,
                        const std::vector<const DeviceVector *> &src) const override
  {
    if (solve_block_id != 0 || field_indices != std::vector<unsigned int>{0, 1} ||
        dst.size() != 2 || src.size() != 2)
      return false;

    SingleRankPortableMultiFieldOperator<dim, degree, 2, number, GpuRHS> gpu_operator(
      manager.get_portable_shared_matrix_free(field_indices[0]));

    const GpuRHS pde{static_cast<number>(sim_timer.get_timestep()), Mc, Mn, Kn};

    // Assemble only the RHS (no constrained-DoF treatment).
    *dst[0] = number(0);
    *dst[1] = number(0);
    gpu_operator.apply_cells({dst[0], dst[1]}, {src[0], src[1]}, pde);

    return true;
  }
#endif

  number             Mc;
  number             Mn;
  number             Kn;
  dealii::Point<dim> center1;
  dealii::Point<dim> center2;
  number             radius1;
  number             radius2;
  number             matrix_concentration;
};

PRISMS_PF_END_NAMESPACE
