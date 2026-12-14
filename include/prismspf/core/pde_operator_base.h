// SPDX-FileCopyrightText: © 2026 PRISMS Center at the University of Michigan
// SPDX-License-Identifier: GNU Lesser General Public Version 2.1

#pragma once

#include <prismspf/core/field_container.h>
#include <prismspf/core/phase_field_tools.h>
#include <prismspf/core/simulation_timer.h>
#include <prismspf/core/types.h>

#include <prismspf/user_inputs/user_input_parameters.h>

#include <prismspf/config.h>

#ifdef PRISMS_PF_GPU
#  include <deal.II/lac/la_parallel_vector.h>

#  include <vector>
#endif

PRISMS_PF_BEGIN_NAMESPACE

#ifdef PRISMS_PF_GPU
template <unsigned int dim, typename number>
class MatrixFreeManager;
#endif

template <unsigned int dim, unsigned int degree, typename number>
class SolveContext;

/**
 * @brief This class contains the user implementation of each PDE operator.
 */
template <unsigned int dim, unsigned int degree, typename number>
class PDEOperatorBase
{
public:
  using SizeType = dealii::VectorizedArray<number>;

  /**
   * @brief Constructor.
   */
  explicit PDEOperatorBase(const UserInputParameters<dim> &_user_inputs,
                           const PhaseFieldTools<dim>     &_pf_tools)
    : user_inputs(&_user_inputs)
    , pf_tools(&_pf_tools)
  {}

  /**
   * @brief Destructor.
   */
  virtual ~PDEOperatorBase() = default;


#ifdef PRISMS_PF_GPU
  // C-stage experimental bridge: the host virtual method dispatches to a
  // device-callable operator implemented by the derived application PDE.
  // The virtual call itself ALWAYS happens on the CPU, never in a GPU kernel.
  using DeviceVector = dealii::LinearAlgebra::distributed::Vector<
    number, dealii::MemorySpace::Default>;

  virtual bool
  supports_gpu_lhs([[maybe_unused]] unsigned int solve_block_id) const
  {
    return false;
  }

  virtual bool
  compute_gpu_lhs(
    [[maybe_unused]] unsigned int solve_block_id,
    [[maybe_unused]] unsigned int field_index,
    [[maybe_unused]] const MatrixFreeManager<dim, number> &manager,
    [[maybe_unused]] DeviceVector &dst,
    [[maybe_unused]] const DeviceVector &src) const
  {
    return false;
  }

  // E1-stage experimental RHS bridge. Like the LHS bridge, dispatch occurs
  // on the host. The source vector supplies the PDE's input field (OldOne
  // for the explicit Allen-Cahn example). The result is the assembled RHS
  // before inverse mass scaling and application of solution constraints.
  virtual bool
  supports_gpu_rhs([[maybe_unused]] unsigned int solve_block_id) const
  {
    return false;
  }

  // E1 resident execution is a separate opt-in from GPU RHS support.
  // The application promises that its primary explicit block depends only
  // on its own OldOne scalar field. CPU postprocess blocks may read Current
  // at output increments but may not change the primary field or read its
  // history. User pre/post solve hooks must not access/modify the resident
  // solution between synchronization points. See Problem::solve_increment.
  virtual bool
  supports_gpu_resident_explicit(
    [[maybe_unused]] unsigned int solve_block_id) const
  {
    return false;
  }

  virtual bool
  compute_gpu_rhs(
    [[maybe_unused]] unsigned int solve_block_id,
    [[maybe_unused]] unsigned int field_index,
    [[maybe_unused]] const MatrixFreeManager<dim, number> &manager,
    [[maybe_unused]] const SimulationTimer &sim_timer,
    [[maybe_unused]] DeviceVector &dst,
    [[maybe_unused]] const DeviceVector &src) const
  {
    return false;
  }

  // Multi-field Newton/linear blocks: GPU action of the LHS (Jacobian) on the
  // change of every field of the block. field_indices, dst, src and state
  // are in the order of the block's field indices: src[i] is the change of
  // field_indices[i] (the Krylov vector) and state[i] its Current value. The
  // result is the LHS applied to src, before any diagonal scaling and with no
  // constrained-DoF treatment (the caller does both).
  virtual bool
  supports_gpu_lhs_block([[maybe_unused]] unsigned int solve_block_id) const
  {
    return false;
  }

  virtual bool
  compute_gpu_lhs_block(
    [[maybe_unused]] unsigned int solve_block_id,
    [[maybe_unused]] const std::vector<unsigned int> &field_indices,
    [[maybe_unused]] const MatrixFreeManager<dim, number> &manager,
    [[maybe_unused]] const SimulationTimer &sim_timer,
    [[maybe_unused]] const std::vector<DeviceVector *> &dst,
    [[maybe_unused]] const std::vector<const DeviceVector *> &src,
    [[maybe_unused]] const std::vector<const DeviceVector *> &state) const
  {
    return false;
  }

  // Multi-field version of compute_gpu_rhs() for an explicit block with
  // several scalar fields. field_indices, dst and src are in the order of
  // the block's field indices (increasing global field index): dst[i] and
  // src[i] belong to field_indices[i]. src holds OldOne of each field. The
  // result is the assembled RHS of each field before inverse mass scaling.
  virtual bool
  compute_gpu_rhs_block(
    [[maybe_unused]] unsigned int solve_block_id,
    [[maybe_unused]] const std::vector<unsigned int> &field_indices,
    [[maybe_unused]] const MatrixFreeManager<dim, number> &manager,
    [[maybe_unused]] const SimulationTimer &sim_timer,
    [[maybe_unused]] const std::vector<DeviceVector *> &dst,
    [[maybe_unused]] const std::vector<const DeviceVector *> &src) const
  {
    return false;
  }
#endif  // PRISMS_PF_GPU

  /**
   * @brief User-implemented class for the setting initial conditions.
   */
  virtual void
  set_initial_condition([[maybe_unused]] const unsigned int       &index,
                        [[maybe_unused]] const unsigned int       &component,
                        [[maybe_unused]] const dealii::Point<dim> &point,
                        [[maybe_unused]] number                   &scalar_value,
                        [[maybe_unused]] number &vector_component_value) const
  {}

  /**
   * @brief User-implemented function for setting Dirichlet boundary conditions. Default
   * behavior is to call initial conditions.
   */
  virtual void
  set_dirichlet([[maybe_unused]] const unsigned int       &index,
                [[maybe_unused]] const unsigned int       &boundary_id,
                [[maybe_unused]] const unsigned int       &component,
                [[maybe_unused]] const dealii::Point<dim> &point,
                [[maybe_unused]] const SimulationTimer    &sim_timer,
                [[maybe_unused]] number                   &scalar_value,
                [[maybe_unused]] number                   &vector_component_value) const
  {
    this->set_initial_condition(index,
                                component,
                                point,
                                scalar_value,
                                vector_component_value);
  }

  /**
   * @brief User-implemented class for the RHS of explicit equations.
   */
  virtual void
  compute_rhs([[maybe_unused]] FieldContainer<dim, degree, number> &variable_list,
              [[maybe_unused]] const SimulationTimer               &sim_timer,
              [[maybe_unused]] unsigned int                         solver_id) const
  {}

  /**
   * @brief User-implemented class for the RHS of nonexplicit equations.
   */
  virtual void
  compute_lhs([[maybe_unused]] FieldContainer<dim, degree, number> &variable_list,
              [[maybe_unused]] const SimulationTimer               &sim_timer,
              [[maybe_unused]] unsigned int                         solver_id) const
  {}

  /**
   * @brief Function called right before a solve block. Gives access to all the internal
   * classes, so you can break things here.
   */
  virtual void
  pre_solve_block([[maybe_unused]] SolveContext<dim, degree, number> &solve_context,
                  [[maybe_unused]] unsigned int                       solver_id)
  {}

  /**
   * @brief Function called right after a solve block.Gives access to all the internal
   * classes, so you can break things here.
   */
  virtual void
  post_solve_block([[maybe_unused]] SolveContext<dim, degree, number> &solve_context,
                   [[maybe_unused]] unsigned int                       solver_id)
  {}

  /**
   * @brief Get the user inputs (constant reference).
   */
  [[nodiscard]] const UserInputParameters<dim> &
  get_user_inputs() const
  {
    Assert(user_inputs != nullptr, dealii::StandardExceptions::ExcNotInitialized());
    return *user_inputs;
  }

  /**
   * @brief Get the phase field tools (constant reference).
   */
  [[nodiscard]] const PhaseFieldTools<dim> &
  get_pf_tools() const
  {
    Assert(pf_tools != nullptr, dealii::StandardExceptions::ExcNotInitialized());
    return *pf_tools;
  }

  /**
   * @brief Set user triggered stop.
   */
  void
  set_user_stop(bool flag)
  {
    user_stop = flag;
  }

  /**
   * @brief Get user triggered stop.
   */
  bool
  get_user_stop()
  {
    return user_stop;
  }

private:
  /**
   * @brief The user-inputs.
   */
  const UserInputParameters<dim> *user_inputs = nullptr;

  /**
   * @brief Phase field tools.
   */
  const PhaseFieldTools<dim> *pf_tools = nullptr;

  /**
   * @brief User triggered stop.
   */
  bool user_stop = false;
};

PRISMS_PF_END_NAMESPACE
