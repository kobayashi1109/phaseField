// Host check of include/prismspf/solvers/portable_operator_tuning.h:
// every switch used by the solvers and probes must exist and parse its
// environment variable. Each run of this program checks one environment.
#include <prismspf/solvers/portable_operator_tuning.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

int
main(int argc, char **argv)
{
  using namespace prismspf::ExperimentalGPU;
  const char *expect = argc > 1 ? argv[1] : "automatic";
  const KernelChoice kernel = requested_kernel();
  const char *name = kernel == KernelChoice::automatic ? "automatic" :
                     kernel == KernelChoice::team      ? "team" :
                                                         "thread";
  const CpuMatrixFreeTasks tasks = requested_cpu_matrix_free_tasks();
  const char *tasks_name =
    tasks == CpuMatrixFreeTasks::keep                ? "keep" :
    tasks == CpuMatrixFreeTasks::none                ? "none" :
    tasks == CpuMatrixFreeTasks::partition_partition ? "partition_partition" :
    tasks == CpuMatrixFreeTasks::partition_color     ? "partition_color" :
                                                       "color";
  std::printf("team_size=%d probe(default 1)=%d probe(default 0)=%d repeats=%d "
              "coloring=%d kernel=%s mf_tasks=%s\n",
              requested_team_size(),
              static_cast<int>(operator_probe_enabled(true)),
              static_cast<int>(operator_probe_enabled(false)),
              operator_probe_repeats(),
              static_cast<int>(portable_coloring_enabled()),
              name,
              tasks_name);
  return std::strcmp(name, expect) == 0 ? 0 : 1;
}
