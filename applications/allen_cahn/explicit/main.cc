// SPDX-FileCopyrightText: © 2026 PRISMS Center at the University of Michigan
// SPDX-License-Identifier: GNU Lesser General Public Version 2.1

#include "custom_pde.h"

#include <prismspf/core/parse_cmd_options.h>
#include <prismspf/core/problem.h>

#ifdef PRISMS_PF_GPU
#  include "allen_cahn_operator_probe.h"
#endif

using namespace prismspf;

int
main(int argc, char *argv[])
{
  // Initialize MPI
  prismspf::MPIInitFinalize mpi_init(argc, argv);

  // Parse the command line options (if there are any) to get the name of the input
  // file
  ParseCMDOptions cli_options(argc, argv);

  constexpr unsigned int dim    = 2;
  constexpr unsigned int degree = 1;

  std::vector<FieldAttributes> field_attributes = {
    FieldAttributes("n", Scalar),
    FieldAttributes("mg_n", Scalar),
    FieldAttributes("f_tot", Scalar),
  };

  SolveBlock exp_block;
  exp_block.id            = 1;
  exp_block.solve_type    = Explicit;
  exp_block.solve_timing  = Primary;
  exp_block.field_indices = {0};
  exp_block.dependencies_rhs =
    make_dependency_set(field_attributes, {"old_1(n)", "grad(old_1(n))"});

  SolveBlock pp_block;
  pp_block.id               = 2;
  pp_block.solve_type       = Explicit;
  pp_block.solve_timing     = PostProcess;
  pp_block.field_indices    = {1, 2};
  pp_block.dependencies_rhs = make_dependency_set(field_attributes, {"n", "grad(n)"});

  std::vector<SolveBlock> solve_blocks({exp_block, pp_block});

  UserInputParameters<dim>       user_inputs(cli_options.get_parameters_filename());
  PhaseFieldTools<dim>           pf_tools;
  CustomPDE<dim, degree, double> pde_operator(user_inputs, pf_tools);
  Problem<dim, degree, double>   problem(field_attributes,
                                       solve_blocks,
                                       user_inputs,
                                       pf_tools,
                                       pde_operator);
  problem.solve();

#ifdef PRISMS_PF_GPU
  // Opt-in stage-C operator probe (PRISMS_PF_C_PROBE=1). Off by default, so
  // the validated Allen-Cahn run and its log are unchanged.
  if (ExperimentalGPU::operator_probe_enabled(false))
    {
      using GpuRHS = CustomPDE<dim, degree, double>::GpuRHS;
      run_allen_cahn_operator_probe<dim, degree, double, GpuRHS>(
        problem.get_solve_context().get_matrix_free_manager(),
        user_inputs.temporal_discretization.dt,
        user_inputs.user_constants.get_double("m_well"),
        user_inputs.user_constants.get_double("kappa"));
    }
#endif

  return 0;
}
