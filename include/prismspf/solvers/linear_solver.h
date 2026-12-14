// SPDX-FileCopyrightText: © 2026 PRISMS Center at the University of Michigan
// SPDX-License-Identifier: GNU Lesser General Public Version 2.1

#pragma once

#include <deal.II/lac/diagonal_matrix.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_selector.h>

#include <prismspf/core/group_solution_handler.h>
#include <prismspf/core/invm_manager.h>
#include <prismspf/core/type_enums.h>
#include <prismspf/core/types.h>

#include <prismspf/solvers/mf_operator.h>
#ifdef PRISMS_PF_GPU
#  include <prismspf/solvers/portable_native_cg.h>
#include <prismspf/solvers/portable_native_pcg.h>
#  include <prismspf/solvers/portable_block_bicgstab.h>
#  include <prismspf/solvers/portable_device_vector.h>
#  include <Kokkos_Core.hpp>
#  include <array>
#  include <cstdlib>
#  include <cstring>
#  include <iostream>
#  include <limits>
#  include <vector>
#endif
#include <prismspf/solvers/solver_base.h>

#include <prismspf/user_inputs/solve_parameters.h>

#include <prismspf/utilities/timer.h>

#include <prismspf/config.h>

#include <memory>
#include <string>
//
#include <deal.II/lac/precondition_block.h>
#include <deal.II/multigrid/mg_coarse.h>
#include <deal.II/multigrid/mg_constrained_dofs.h>
#include <deal.II/multigrid/mg_matrix.h>
#include <deal.II/multigrid/mg_smoother.h>
#include <deal.II/multigrid/mg_tools.h>
#include <deal.II/multigrid/mg_transfer_global_coarsening.h>
#include <deal.II/multigrid/mg_transfer_matrix_free.h>
#include <deal.II/multigrid/multigrid.h>

PRISMS_PF_BEGIN_NAMESPACE

template <unsigned int dim, unsigned int degree, typename number>
class SolveContext;

/**
 * @brief Multigrid context. Everything multigrid needs to be alive to use.
 */
template <unsigned int dim, unsigned int degree, typename number>
class MGContext
{
public:
  using PreconditionChebyshev =
    dealii::PreconditionChebyshev<MFOperator<dim, degree, number>,
                                  BlockVector<number>,
                                  dealii::DiagonalMatrix<BlockVector<number>>>;
  using SmootherPrecond = PreconditionChebyshev;
  using Smoother        = dealii::MGSmootherPrecondition<MFOperator<dim, degree, number>,
                                                         SmootherPrecond,
                                                         BlockVector<number>>;
#if DEAL_II_VERSION_GTE(9, 8, 0)
  using MGTransferType = dealii::MGTransferBlockMatrixFree<dim, number>;
#else
  using MGTransferType =
    dealii::MGTransferBlockGlobalCoarsening<dim, BlockVector<number>>;
#endif

  // dc = default constructible, ndc = not default constructible
  dealii::MGLevelObject<MFOperator<dim, degree, number>> mg_lhs_operators; // dc
  std::vector<dealii::MGConstrainedDoFs>                 mg_constraints;   // dc
  MGTransferType                                         mg_transfer;      // ndc
  Smoother                                               mg_smoother;      // dc
  dealii::MGCoarseGridApplySmoother<BlockVector<number>> mg_coarse_solver; // dc
  dealii::mg::Matrix<BlockVector<number>>                mg_matrix;        // dc
  dealii::Multigrid<BlockVector<number>>                 multigrid;        // ndc
  dealii::PreconditionMG<dim, BlockVector<number>, MGTransferType>
    multigrid_preconditioner; // ndc

  MGContext()
    : mg_transfer(mg_constraints)
    , multigrid(mg_matrix,
                mg_coarse_solver,
                mg_transfer,
                mg_smoother,
                mg_smoother,
                0,
                0,
                dealii::Multigrid<BlockVector<number>>::Cycle::v_cycle)
    , multigrid_preconditioner(std::vector<const dealii::DoFHandler<dim> *>(),
                               multigrid,
                               mg_transfer)
  {}

  void
  init(unsigned int                             min_level,
       unsigned int                             max_level,
       const SolveBlock                        &solve_block,
       const LinearSolverParameters            &lin_params,
       const SolveContext<dim, degree, number> &solve_context,
       const GroupSolutionHandler<dim, number> &solutions)
  {
    // 1. Level operators
    mg_lhs_operators =
      dealii::MGLevelObject<MFOperator<dim, degree, number>>(min_level, max_level);
    for (unsigned level = min_level; level <= max_level; ++level)
      {
        const unsigned int relative_level = max_level - level;
        mg_lhs_operators[level].init(solve_context.get_pde_operator(),
                                     &PDEOperatorBase<dim, degree, number>::compute_lhs,
                                     solve_context.get_field_attributes(),
                                     solve_context.get_solution_indexer(),
                                     solve_context.get_matrix_free_manager(),
                                     solve_context.get_simulation_timer(),
                                     solve_block,
                                     solve_block.dependencies_lhs);
        mg_lhs_operators[level].set_scaling_diagonal(
          lin_params.tolerance_type != AbsoluteResidual,
          solve_context.get_invm_manager().get_invm_sqrt(
            solve_context.get_field_attributes(),
            solve_block.field_indices,
            relative_level));
        mg_lhs_operators[level].set_relative_level(relative_level);
      }

    // 2. MG Constraints (homogeneous)
    mg_constraints = make_mg_constraints(solve_block, solve_context, solutions);

    // 3. MG Transfer
    mg_transfer.initialize_constraints(mg_constraints);
    mg_transfer.build(
      solve_context.get_dof_manager().get_block_dof_handlers(solve_block.field_indices));

    // 4. MG Smoother
    dealii::MGLevelObject<typename SmootherPrecond::AdditionalData> smoother_data(
      min_level,
      max_level);
    const auto &chebyshev_params = lin_params.chebyshev_parameters;
    for (unsigned int level = min_level; level <= max_level; ++level)
      {
        unsigned int relative_level              = level - min_level;
        smoother_data[level].smoothing_range     = chebyshev_params.smoothing_range;
        smoother_data[level].degree              = chebyshev_params.degree;
        smoother_data[level].eig_cg_n_iterations = chebyshev_params.eig_cg_n_iterations;
        smoother_data[level].constraints.close(); // todo

        mg_lhs_operators[level].reinit_matrix_diagonal();
        smoother_data[level].preconditioner =
          mg_lhs_operators[level].get_matrix_diagonal_inverse();
      }
    mg_smoother.initialize(mg_lhs_operators, smoother_data);

    // 5. Coarse grid solver
    mg_coarse_solver.initialize(mg_smoother);

    // 6. Multigrid object
    mg_matrix = dealii::mg::Matrix<BlockVector<number>>(mg_lhs_operators);
    multigrid = dealii::Multigrid<BlockVector<number>>(
      mg_matrix,
      mg_coarse_solver,
      mg_transfer,
      mg_smoother,
      mg_smoother,
      min_level,
      max_level,
      dealii::Multigrid<BlockVector<number>>::Cycle::v_cycle);

    // multigrid_preconditioner =
    //   dealii::PreconditionMG<dim, BlockVector<number>, MGTransferType>(
    //     solve_context.get_dof_manager()
    //       .get_block_dof_handlers(solve_block.field_indices),
    //     multigrid,
    //     mg_transfer);
  }

  /**
   * @brief Multigrid constraints.
   */
  static std::vector<dealii::MGConstrainedDoFs>
  make_mg_constraints(const SolveBlock                        &solve_block,
                      const SolveContext<dim, degree, number> &solve_context,
                      const GroupSolutionHandler<dim, number> &solutions)
  {
    std::vector<dealii::MGConstrainedDoFs> mg_constraints(
      solve_block.field_indices.size());
    for (unsigned int block_index = 0; block_index < solve_block.field_indices.size();
         block_index++)
      {
        unsigned int field_index = solutions.get_block_to_global_index()[block_index];
        mg_constraints[block_index].initialize(
          solve_context.get_dof_manager().get_field_dof_handler(field_index));
      }
    const std::vector<FieldAttributes> &field_attributes =
      solve_context.get_field_attributes();
    for (unsigned int block_index = 0; block_index < solve_block.field_indices.size();
         block_index++)
      {
        unsigned int field_index     = solutions.get_block_to_global_index()[block_index];
        const FieldAttributes &field = field_attributes[field_index];
        unsigned int num_comps       = (field.field_type == TensorRank::Vector) ? dim : 1;
        for (const auto &[comp, comp_bcs] :
             field.boundary_conditions.component_constraints)
          {
            std::set<unsigned int> constrained_boundary_ids;
            for (const auto &[boundary_id, boundary_type] : comp_bcs)
              {
                if (boundary_type == Condition::Dirichlet)
                  {
                    constrained_boundary_ids.insert(boundary_id);
                  }
              }
            mg_constraints[block_index].make_zero_boundary_constraints(
              solve_context.get_dof_manager().get_field_dof_handler(field_index),
              constrained_boundary_ids,
              num_comps == 1
                ? ConstraintManager<dim, degree, number>::scalar_empty_mask
                : ConstraintManager<dim, degree, number>::vector_component_mask.at(comp));
          }
      }
    return mg_constraints;
  }
};

/**
 * @brief This class handles the explicit solves of all explicit fields
 * @todo Separate implementation from header.
 */
template <unsigned int dim, unsigned int degree, typename number>
class LinearSolver : public SolverBase<dim, degree, number>
{
protected:
  using SolverBase<dim, degree, number>::solutions;
  using SolverBase<dim, degree, number>::solve_context;
  using SolverBase<dim, degree, number>::solve_block;
  using PreconditionChebyshev =
    dealii::PreconditionChebyshev<MFOperator<dim, degree, number>,
                                  BlockVector<number>,
                                  dealii::DiagonalMatrix<BlockVector<number>>>;

public:
  /**
   * @brief Constructor.
   * @pre Solve context has initialized members.
   */
  LinearSolver(SolveBlock                               _solve_block,
               const SolveContext<dim, degree, number> &_solve_context)
    : SolverBase<dim, degree, number>(_solve_block, _solve_context)
  {}

  /**
   * @brief Initialize the solver.
   */
  void
  init(const std::list<SolveBlock> &all_solve_blocks) override
  {
    SolverBase<dim, degree, number>::init(all_solve_blocks);
    rhs_vector.reinit(solutions.get_solution_full_vector());

    // Initialize rhs_operator
    rhs_operator.init(solve_context->get_pde_operator(),
                      &PDEOperatorBase<dim, degree, number>::compute_rhs,
                      solve_context->get_field_attributes(),
                      solve_context->get_solution_indexer(),
                      solve_context->get_matrix_free_manager(),
                      solve_context->get_simulation_timer(),
                      solve_block,
                      solve_block.dependencies_rhs);
    rhs_operator.set_scaling_diagonal(lin_params().tolerance_type != AbsoluteResidual,
                                      solve_context->get_invm_manager().get_invm_sqrt(
                                        solve_context->get_field_attributes(),
                                        solve_block.field_indices));
    // Initialize lhs_operator
    lhs_operator.init(solve_context->get_pde_operator(),
                      &PDEOperatorBase<dim, degree, number>::compute_lhs,
                      solve_context->get_field_attributes(),
                      solve_context->get_solution_indexer(),
                      solve_context->get_matrix_free_manager(),
                      solve_context->get_simulation_timer(),
                      solve_block,
                      solve_block.dependencies_lhs);
    lhs_operator.set_scaling_diagonal(lin_params().tolerance_type != AbsoluteResidual,
                                      solve_context->get_invm_manager().get_invm_sqrt(
                                        solve_context->get_field_attributes(),
                                        solve_block.field_indices));

    linear_solver_control.set_max_steps(lin_params().max_iterations);
    linear_solver_control.set_tolerance(lin_params().tolerance * normalization_value());
    initialize_solver();
    inhomogeneous_values.reinit(solutions.get_solution_full_vector());
    solutions.apply_constraints(inhomogeneous_values);
    inhomogeneous_rhs.reinit(solutions.get_solution_full_vector());
    initialize_preconditioner();
  }

  /**
   * @brief Reinitialize the solver.
   */
  void
  reinit() override
  {
    SolverBase<dim, degree, number>::reinit();
#ifdef PRISMS_PF_GPU
    gpu_block_linear_state.reset();
#endif
    rhs_vector.reinit(solutions.get_solution_full_vector());

    inhomogeneous_values.reinit(solutions.get_solution_full_vector());
    solutions.apply_constraints(inhomogeneous_values);
    inhomogeneous_rhs.reinit(solutions.get_solution_full_vector());
    initialize_preconditioner();
  }

  /**
   * @brief Solve for a single update step.
   */
  void
  solve_impl() override
  {
    Timer::Scope scope("Linear Solver");

    // Zero out the ghosts
    solutions.zero_out_ghosts();

    // Set up rhs vector
    rhs_operator.compute_operator(rhs_vector);

    // Set inhomogeneous Dirichlet values. TODO: only update if time-dependent
    solutions.apply_constraints(inhomogeneous_values);

    // Note 1. Use the previous result of the linear solve without nonzero dirichlet
    // as the initial guess in the next increment. See Note 2. `inhomogeneous_rhs` is
    // not actually what it is being used as here, we just don't want to allocate a
    // whole new vector for this purpose
    solutions.get_solution_full_vector().swap(inhomogeneous_rhs);
    // Get the homogeneous rhs
    lhs_operator.read_plain = true;
    lhs_operator.compute_operator(inhomogeneous_rhs, inhomogeneous_values);
    lhs_operator.read_plain = false;
    rhs_vector -= inhomogeneous_rhs;

    // Linear solve
    do_linear_solve(rhs_vector, lhs_operator, solutions.get_solution_full_vector());

    // Note 2. Make a copy of the solution to use as the initial guess in the next
    // increment. See Note 1. `inhomogeneous_rhs` is not actually what it is being
    // used as here, we just don't want to allocate a whole new vector for this
    // purpose
    inhomogeneous_rhs = solutions.get_solution_full_vector();
    // Add back in nonzero dirichlet conditions
    solutions.get_solution_full_vector() += inhomogeneous_values;

    // Apply constraints
    solutions.apply_constraints();

    // Update the ghosts
    solutions.update_ghosts();
  }

#ifdef PRISMS_PF_GPU
  // Experimental D-stage GPU-resident CG. Only explicitly supported problems
  // are admitted; do not silently switch to CPU when this mode is requested.
  bool
  try_gpu_native_cg(
    BlockVector<number> &b_vector,
    BlockVector<number> &x_vector,
    const BlockVector<number> *inverse_diagonal = nullptr)
  {
    const char *env = std::getenv("PRISMS_PF_D_GPU_CG");
    if (env == nullptr || std::strcmp(env, "1") != 0)
      return false;

    AssertThrow(lin_params().solver_type == "cg" &&
                  lin_params().preconditioner == None &&
                  lin_params().tolerance_type == AbsoluteResidual &&
                  solve_block.field_indices.size() == 1 &&
                  b_vector.n_blocks() == 1 && x_vector.n_blocks() == 1 &&
                  !solve_context->get_user_inputs().spatial_discretization.has_adaptivity,
                dealii::ExcMessage(
                  "D GPU-native CG Stage 1 requires cg, preconditioner=None, "
                  "tolerance type=AbsoluteResidual, one scalar field/block, "
                  "and no adaptive mesh refinement."));

    const unsigned int field_index = *solve_block.field_indices.begin();
    const auto &pde = solve_context->get_pde_operator();
    AssertThrow(pde.supports_gpu_lhs(solve_block.id),
                dealii::ExcMessage("D GPU-native CG: PDE has no GPU LHS implementation"));

    const auto &manager = solve_context->get_matrix_free_manager();
    const auto &mf = manager.get_portable_shared_matrix_free(field_index);
    const auto partitioner = mf.get_vector_partitioner();
    AssertThrow(partitioner != nullptr &&
                  partitioner->n_mpi_processes() == 1 &&
                  partitioner->n_ghost_indices() == 0 &&
                  partitioner->n_import_indices() == 0,
                dealii::ExcMessage(
                  "D GPU-native CG: requires one MPI rank, zero ghost/import DoFs"));

    std::cout << "[GPU Native CG] D-stage single-rank GPU "
              << (inverse_diagonal != nullptr
                    ? "CG with Jacobi"
                    : "CG without preconditioner")
              << std::endl;

    bool converged;

    if (inverse_diagonal != nullptr)
    {
        Timer::Scope scope("D2 GPU PCG");
    
        converged =
            ExperimentalGPU::native_pcg_solve<dim, degree, number>(
                pde, manager, solve_block.id, field_index,
                x_vector, b_vector, *inverse_diagonal,
                linear_solver_control);
    }
    else
    {
        converged =
            ExperimentalGPU::native_cg_solve<dim, degree, number>(
                pde, manager, solve_block.id, field_index,
                x_vector, b_vector, linear_solver_control);
    }

    std::cout << "[GPU Native CG] iterations: "
              << linear_solver_control.last_step()
              << " residual: " << linear_solver_control.last_value()
              << " converged: " << (converged ? 1 : 0) << std::endl;

    if (!converged)
      throw dealii::SolverControl::NoConvergence(
        linear_solver_control.last_step(), linear_solver_control.last_value());
    return true;
  }
#endif  // PRISMS_PF_D_GPU_CG

#ifdef PRISMS_PF_GPU
  // Experimental D-stage GPU BiCGStab for a block with two scalar fields
  // (e.g. c and mu of the implicit Cahn-Hilliard example), bridge mode:
  // b, the initial x and the Current values of the block's fields are copied
  // to the GPU, BiCGStab runs there (same algorithm as deal.II 9.6
  // SolverBicgstab with no preconditioner), and x is copied back. The LHS is
  // the PDE's compute_gpu_lhs_block(), scaled like the CPU MFOperator.
  // Opt-in with PRISMS_PF_D_GPU_BICGSTAB=1; unsupported cases are errors.
  using GpuVectorOps = DeviceVectorOps<number>;
  using GpuBlock2    = BlockVectorOf<GpuVectorOps, 2>;
  using GpuDeviceVector =
    typename PDEOperatorBase<dim, degree, number>::DeviceVector;

  struct GPUBlockLinearState
  {
    std::vector<unsigned int>     field_indices;
    GpuBlock2                     b;
    GpuBlock2                     x;
    std::array<GpuDeviceVector, 2> state;
    GpuDeviceVector               scaling;
    bool                          scale = false;
  };

  std::unique_ptr<GPUBlockLinearState> gpu_block_linear_state;

  // Device LHS for BiCGStab: dst = D * J(src), D = inverse sqrt mass when
  // the CPU MFOperator scales (tolerance type other than AbsoluteResidual).
  struct GpuBlockLhs
  {
    const PDEOperatorBase<dim, degree, number> *pde;
    unsigned int                                solve_block_id;
    const std::vector<unsigned int>            *field_indices;
    const MatrixFreeManager<dim, number>       *manager;
    const SimulationTimer                      *sim_timer;
    const GPUBlockLinearState                  *gpu;

    void
    vmult(GpuBlock2 &dst, const GpuBlock2 &src) const
    {
      std::vector<GpuDeviceVector *>       d = {&dst.block(0).vector(),
                                                &dst.block(1).vector()};
      std::vector<const GpuDeviceVector *> s = {&src.block(0).vector(),
                                                &src.block(1).vector()};
      std::vector<const GpuDeviceVector *> st = {&gpu->state[0], &gpu->state[1]};
      if (!pde->compute_gpu_lhs_block(
            solve_block_id, *field_indices, *manager, *sim_timer, d, s, st))
        throw std::runtime_error("D GPU BiCGStab: PDE rejected the GPU block LHS");
      if (gpu->scale)
        {
          dst.block(0).scale(gpu->scaling);
          dst.block(1).scale(gpu->scaling);
        }
    }
  };

  bool
  try_gpu_bicgstab_block(BlockVector<number> &b_vector, BlockVector<number> &x_vector)
  {
    const char *env = std::getenv("PRISMS_PF_D_GPU_BICGSTAB");
    if (env == nullptr || std::strcmp(env, "1") != 0 ||
        solve_block.field_indices.size() < 2)
      return false;

    const auto &pde        = solve_context->get_pde_operator();
    const auto &attributes = solve_context->get_field_attributes();
    const auto &manager    = solve_context->get_matrix_free_manager();
    AssertThrow(lin_params().solver_type == "bicgstab" &&
                  lin_params().preconditioner == None &&
                  solve_block.field_indices.size() == 2 && b_vector.n_blocks() == 2 &&
                  x_vector.n_blocks() == 2 &&
                  !solve_context->get_user_inputs().spatial_discretization.has_adaptivity &&
                  pde.supports_gpu_lhs_block(solve_block.id),
                dealii::ExcMessage(
                  "D GPU BiCGStab requires bicgstab, preconditioner=None, two scalar "
                  "fields in the block, no AMR and a GPU block LHS in the PDE"));

    const std::vector<unsigned int> field_indices(solve_block.field_indices.begin(),
                                                  solve_block.field_indices.end());
    const auto &mf_first = manager.get_portable_shared_matrix_free(field_indices[0]);
    for (const unsigned int field_index : field_indices)
      AssertThrow(attributes[field_index].field_type == TensorRank::Scalar &&
                    manager.get_shared_matrix_free()
                        .get_affine_constraints(field_index)
                        .n_constraints() == 0 &&
                    &manager.get_portable_shared_matrix_free(field_index)
                        .get_dof_handler() == &mf_first.get_dof_handler(),
                  dealii::ExcMessage("D GPU BiCGStab requires unconstrained scalar "
                                     "fields that share one DoFHandler"));
    const auto partitioner = mf_first.get_vector_partitioner();
    AssertThrow(partitioner != nullptr && partitioner->n_mpi_processes() == 1 &&
                  partitioner->n_ghost_indices() == 0 &&
                  partitioner->n_import_indices() == 0,
                dealii::ExcMessage(
                  "D GPU BiCGStab requires one MPI rank and zero ghost/import DoFs"));

    using DeviceSpace = dealii::MemorySpace::Default::kokkos_space;
    using Unmanaged   = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    using DeviceWrite = Kokkos::View<number *, DeviceSpace, Unmanaged>;
    using DeviceRead  = Kokkos::View<const number *, DeviceSpace, Unmanaged>;
    using HostWrite   = Kokkos::View<number *, Kokkos::HostSpace, Unmanaged>;
    using HostRead    = Kokkos::View<const number *, Kokkos::HostSpace, Unmanaged>;

    const std::size_t n = static_cast<std::size_t>(partitioner->locally_owned_size());
    AssertThrow(n > 0 && n <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
                dealii::ExcMessage("D GPU BiCGStab: invalid vector size"));
    for (unsigned int f = 0; f < 2; ++f)
      AssertThrow(b_vector.block(f).locally_owned_size() == n &&
                    x_vector.block(f).locally_owned_size() == n &&
                    solutions.get_solution_vector(field_indices[f]).locally_owned_size() ==
                      n,
                  dealii::ExcMessage("D GPU BiCGStab: host/device sizes differ"));

    // Fixed mesh: allocate once; reinit() invalidates the cache.
    if (!gpu_block_linear_state)
      {
        Timer::Scope setup_scope("D GPU BiCGStab Setup");
        auto         gpu  = std::make_unique<GPUBlockLinearState>();
        gpu->field_indices = field_indices;
        for (unsigned int f = 0; f < 2; ++f)
          {
            const auto &mf = manager.get_portable_shared_matrix_free(field_indices[f]);
            mf.initialize_dof_vector(gpu->b.block(f).vector());
            mf.initialize_dof_vector(gpu->x.block(f).vector());
            mf.initialize_dof_vector(gpu->state[f]);
          }
        gpu->scale = lin_params().tolerance_type != AbsoluteResidual;
        mf_first.initialize_dof_vector(gpu->scaling);
        if (gpu->scale)
          {
            const auto &host_scaling =
              solve_context->get_invm_manager().get_invm_sqrt(TensorRank::Scalar);
            AssertThrow(host_scaling.locally_owned_size() == n,
                        dealii::ExcMessage("D GPU BiCGStab: scaling size differs"));
            Kokkos::deep_copy(DeviceWrite(gpu->scaling.get_values(), n),
                              HostRead(host_scaling.get_values(), n));
          }
        Kokkos::fence();
        gpu_block_linear_state = std::move(gpu);
        std::cout << "[GPU BiCGStab] D-stage single-rank GPU BiCGStab, fields "
                  << field_indices[0] << " " << field_indices[1] << ", DoFs per field "
                  << n << (gpu_block_linear_state->scale ? ", scaled LHS" : "")
                  << std::endl;
      }
    auto &gpu = *gpu_block_linear_state;
    AssertThrow(gpu.field_indices == field_indices,
                dealii::ExcMessage("D GPU BiCGStab: cached layout changed"));

    {
      Timer::Scope copy_scope("D H2D");
      for (unsigned int f = 0; f < 2; ++f)
        {
          Kokkos::deep_copy(DeviceWrite(gpu.b.block(f).vector().get_values(), n),
                            HostRead(b_vector.block(f).get_values(), n));
          Kokkos::deep_copy(DeviceWrite(gpu.x.block(f).vector().get_values(), n),
                            HostRead(x_vector.block(f).get_values(), n));
          Kokkos::deep_copy(
            DeviceWrite(gpu.state[f].get_values(), n),
            HostRead(solutions.get_solution_vector(field_indices[f]).get_values(), n));
        }
      Kokkos::fence();
    }

    const GpuBlockLhs lhs{&pde,
                          solve_block.id,
                          &gpu.field_indices,
                          &manager,
                          &solve_context->get_simulation_timer(),
                          &gpu};
    bool converged = false;
    {
      Timer::Scope solve_scope("D GPU BiCGStab");
      converged = block_bicgstab_solve(lhs,
                                       gpu.x,
                                       gpu.b,
                                       linear_solver_control,
                                       lin_params().bicgstab_parameters.exact_residual,
                                       lin_params().bicgstab_parameters.breakdown);
      Kokkos::fence();
    }

    {
      Timer::Scope copy_scope("D D2H");
      for (unsigned int f = 0; f < 2; ++f)
        Kokkos::deep_copy(HostWrite(x_vector.block(f).get_values(), n),
                          DeviceRead(gpu.x.block(f).vector().get_values(), n));
      Kokkos::fence();
    }

    if (!converged)
      throw dealii::SolverControl::NoConvergence(linear_solver_control.last_step(),
                                                 linear_solver_control.last_value());
    return true;
  }
#endif

  int
  do_linear_solve(BlockVector<number>             &b_vector,
                  MFOperator<dim, degree, number> &lhs_matrix,
                  BlockVector<number>             &x_vector)
  {
    // Linear solve
    try
      {
#ifdef PRISMS_PF_GPU
        const char *native_cg_flag = std::getenv("PRISMS_PF_D_GPU_CG");
        if (native_cg_flag != nullptr && std::strcmp(native_cg_flag, "1") == 0)
          AssertThrow(lin_params().preconditioner == None,
                      dealii::ExcMessage(
                        "D GPU-native CG requires preconditioner=None"));
#endif
        if (lin_params().preconditioner == None)
        {
        #ifdef PRISMS_PF_GPU
          if (!try_gpu_bicgstab_block(b_vector, x_vector))
          {
        #endif
        #ifdef PRISMS_PF_GPU
            const char *jacobi_env =
                std::getenv("PRISMS_PF_D_JACOBI");
        
            const bool use_jacobi =
                jacobi_env != nullptr &&
                std::strcmp(jacobi_env, "1") == 0;
        
            if (use_jacobi)
            {
                AssertThrow(
                    lin_params().solver_type == "cg" &&
                    lin_params().tolerance_type == AbsoluteResidual &&
                    solve_block.field_indices.size() == 1 &&
                    b_vector.n_blocks() == 1 &&
                    x_vector.n_blocks() == 1 &&
                    !solve_context->get_user_inputs()
                         .spatial_discretization.has_adaptivity,
                    dealii::ExcMessage(
                        "D2 Jacobi requires CG, AbsoluteResidual, "
                        "one scalar block and no AMR"));
                    
                {
                    Timer::Scope scope("D2 Jacobi Setup");
                
                    lhs_matrix.reinit_matrix_diagonal();
                    lhs_matrix.eval_matrix_diagonal();
                }
              
                const auto &inverse_diagonal =
                    lhs_matrix.get_matrix_diagonal_inverse();
              
                if (!try_gpu_native_cg(
                        b_vector,
                        x_vector,
                        &inverse_diagonal->get_vector()))
                {
                    Timer::Scope scope("D2 CPU PCG");
                
                    std::cout << "[CPU PCG] Jacobi active"
                              << std::endl;
                
                    lin_solver.solve(
                        lhs_matrix,
                        x_vector,
                        b_vector,
                        *inverse_diagonal);
                }
            }
            else if (!try_gpu_native_cg(b_vector, x_vector))
        #endif
            {
                lin_solver.solve(
                    lhs_matrix,
                    x_vector,
                    b_vector,
                    dealii::PreconditionIdentity());
            }
        #ifdef PRISMS_PF_GPU
          }
        #endif
        }
        else if (lin_params().preconditioner == Chebyshev)
          {
            lhs_matrix.reinit_matrix_diagonal();
            lhs_matrix.eval_matrix_diagonal();

            lin_solver.solve(lhs_matrix, x_vector, b_vector, precond_chebyshev);
          }
        else if (lin_params().preconditioner == GMG)
          {
            // TODO: recalculate diagonals
            auto &lhs_ops = mg_context.mg_lhs_operators;
            for (unsigned int level = lhs_ops.min_level(); level <= lhs_ops.max_level();
                 ++level)
              {
                lhs_ops[level].reinit_matrix_diagonal(); // todo
                lhs_ops[level].eval_matrix_diagonal();
              }
            lin_solver.solve(lhs_operator, x_vector, b_vector, *multigrid_preconditioner);
          }
      }
    catch (dealii::SolverControl::NoConvergence &exc)
      {
        // TODO: Redo logger to adhere to standards
        Logger::instance()
          << "[Increment " << solve_context->get_simulation_timer().get_increment()
          << "] "
          << "Warning: linear solver did not converge as per set tolerances before "
          << lin_params().max_iterations << " iterations.\n";
      }
    if (solve_context->get_user_inputs().output_parameters.should_output(
          solve_context->get_simulation_timer().get_increment()))
      {
        // TODO: Redo logger to adhere to standards
        Logger::instance() << " Linear solve final residual : "
                           << linear_solver_control.last_value() / normalization_value()
                           << " Linear steps: " << linear_solver_control.last_step()
                           << "\n"
                           << std::flush;
      }
    return linear_solver_control.last_step();
  }

protected:
  /**
   * @brief Matrix free operators
   */
  MFOperator<dim, degree, number> rhs_operator;

  MFOperator<dim, degree, number> lhs_operator;
  BlockVector<number>             rhs_vector;

  double
  normalization_value()
  {
    SolverToleranceType type  = lin_params().tolerance_type;
    double              value = 1.0;
    if (type == RMSEPerField || type == RMSETotal)
      {
        value *= std::sqrt(solve_context->get_triangulation_manager().get_volume());
      }
    if (type == RMSEPerField || type == IntegratedPerField)
      {
        value *= std::sqrt(double(solve_block.field_indices.size()));
      }
    return value;
  }

  void
  initialize_preconditioner()
  {
    if (lin_params().preconditioner == None)
      {
        void(0); // do nothing
      }
    if (lin_params().preconditioner == Chebyshev)
      {
        initialize_chebyshev();
      }
    if (lin_params().preconditioner == GMG)
      {
        initialize_multigrid();
      }
  }

  void
  initialize_chebyshev()
  {
    const auto &chebyshev_params = lin_params().chebyshev_parameters;
    precond_data.degree          = chebyshev_params.degree;
    precond_data.smoothing_range = chebyshev_params.smoothing_range; // ≈ λ_max / λ_min
    precond_data.eig_cg_n_iterations = chebyshev_params.eig_cg_n_iterations;

    lhs_operator.reinit_matrix_diagonal();
    precond_data.preconditioner = lhs_operator.get_matrix_diagonal_inverse();

    precond_chebyshev.initialize(lhs_operator, precond_data);
  }

  void
  initialize_solver()
  {
    const auto &richardson_parameters = lin_params().richardson_parameters;
    const auto &bicgstab_parameters   = lin_params().bicgstab_parameters;
    const auto &gmres_parameters      = lin_params().gmres_parameters;
    const typename dealii::SolverRichardson<BlockVector<number>>::AdditionalData
      local_richardson_parameters(richardson_parameters.omega,
                                  richardson_parameters.use_preconditioned_residual);
    const typename dealii::SolverBicgstab<BlockVector<number>>::AdditionalData
      local_bicgstab_parameters(bicgstab_parameters.exact_residual,
                                bicgstab_parameters.breakdown);
    const typename dealii::SolverGMRES<BlockVector<number>>::AdditionalData
      local_gmres_parameters(gmres_parameters.max_basis_size,
                             gmres_parameters.right_preconditioning,
                             gmres_parameters.use_default_residual,
                             gmres_parameters.force_re_orthogonalization,
                             gmres_parameters.batched_mode,
                             gmres_parameters.orthogonalization_strategy);
    const typename dealii::SolverFGMRES<BlockVector<number>>::AdditionalData
      local_fgmres_parameters(gmres_parameters.max_basis_size,
                              gmres_parameters.orthogonalization_strategy);

    lin_solver.set_data(local_richardson_parameters);
    lin_solver.set_data(local_bicgstab_parameters);
    lin_solver.set_data(local_gmres_parameters);
    lin_solver.set_data(local_fgmres_parameters);

    lin_solver.select(lin_params().solver_type);
    lin_solver.set_control(linear_solver_control);
  }

private:
  /**
   * @brief Linear solver parameters
   */
  const LinearSolverParameters &
  lin_params() const
  {
    return solve_block.linear_solver_parameters;
  }

  /**
   * @brief Solver control. Contains max iterations and tolerance.
   */
  dealii::SolverControl linear_solver_control;

  /**
   * @brief Solver. Can switch between different linear solvers.
   */
  dealii::SolverSelector<BlockVector<number>> lin_solver;

  /**
   * @brief Vector containing only the inhomogeneous constraints (namely, non-zero
   * Dirichlet values)
   */
  BlockVector<number> inhomogeneous_values;

  /**
   * @brief Result of the linear operator applied to the inhomogeneous values.
   */
  BlockVector<number> inhomogeneous_rhs;

  PreconditionChebyshev                 precond_chebyshev;
  PreconditionChebyshev::AdditionalData precond_data;

  MGContext<dim, degree, number> mg_context;

  using PreconditionMG =
    dealii::PreconditionMG<dim,
                           BlockVector<number>,
                           typename MGContext<dim, degree, number>::MGTransferType>;
  /**
   * @brief Multigrid preconditioner
   */
  std::shared_ptr<PreconditionMG> multigrid_preconditioner = nullptr;

  void
  initialize_multigrid()
  {
    const unsigned int global_refinement =
      solve_context->get_user_inputs().spatial_discretization.global_refinement;
    const unsigned int min_level = global_refinement - (lin_params().mg_depth) + 1;
    const unsigned int max_level = global_refinement;
    mg_context
      .init(min_level, max_level, solve_block, lin_params(), *solve_context, solutions);
    multigrid_preconditioner = std::make_shared<PreconditionMG>(
      solve_context->get_dof_manager().get_block_dof_handlers(solve_block.field_indices),
      mg_context.multigrid,
      mg_context.mg_transfer);
  }
};

PRISMS_PF_END_NAMESPACE
