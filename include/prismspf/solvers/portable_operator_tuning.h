#pragma once

// Experimental stage-C tuning and probe switches (environment variables).
// All defaults reproduce the validated c4fb9e84 behavior:
//   PRISMS_PF_C_TEAM_SIZE       unset, "0" or "AUTO" -> Kokkos::AUTO
//                               positive integer     -> threads per cell team
//   PRISMS_PF_C_PROBE           0/1, CPU/GPU operator probe after solve()
//                               (default given by each application)
//   PRISMS_PF_C_PROBE_REPEATS   timed repetitions of the probe (default 500)
//   PRISMS_PF_C_COLORING        0/1, Portable MatrixFree cell coloring
//                               (default 0: one color, atomic scatter)
//   PRISMS_PF_C_KERNEL          unset/auto: one-cell-per-thread kernel where
//                               supported (2D scalar PortableScalarPDECell, no
//                               hanging nodes), deal.II team kernel otherwise
//                               or when PRISMS_PF_C_TEAM_SIZE is given;
//                               team / thread: force one of them
//   PRISMS_PF_C_MF_TASKS        unset/default: CPU MatrixFree objects keep
//                               their task scheme (partition_partition);
//                               none / partition_partition / partition_color /
//                               color: set it for every CPU MatrixFree object
//                               (also used without PRISMS_PF_GPU)
// The vector length is deliberately not exposed: deal.II 9.6 Portable
// FEEvaluation uses TeamThreadRange only, so vector lanes > 1 would repeat
// the same atomic additions and give wrong results.

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace prismspf
{
  namespace ExperimentalGPU
  {
    // Parse a positive integer environment variable.
    // Returns default_value when the variable is unset or empty.
    inline long
    read_positive_env(const char *name,
                      const long  default_value,
                      const long  max_value)
    {
      const char *env = std::getenv(name);
      if (env == nullptr || std::strcmp(env, "") == 0)
        return default_value;

      char      *end   = nullptr;
      const long value = std::strtol(env, &end, 10);
      if (end == env || *end != '\0' || value < 1 || value > max_value)
        throw std::runtime_error(std::string(name) +
                                 " must be a positive integer not larger than " +
                                 std::to_string(max_value));
      return value;
    }

    // 0 means Kokkos::AUTO (validated default).
    inline int
    requested_team_size()
    {
      static const int team_size = []() {
        const char *env = std::getenv("PRISMS_PF_C_TEAM_SIZE");
        if (env == nullptr || std::strcmp(env, "") == 0 ||
            std::strcmp(env, "0") == 0 || std::strcmp(env, "AUTO") == 0 ||
            std::strcmp(env, "auto") == 0)
          return 0;
        return static_cast<int>(
          read_positive_env("PRISMS_PF_C_TEAM_SIZE", 0, 1024));
      }();
      return team_size;
    }

    // Parse a 0/1 environment variable.
    inline bool
    read_bool_env(const char *name, const bool default_value)
    {
      const char *env = std::getenv(name);
      if (env == nullptr || std::strcmp(env, "") == 0)
        return default_value;
      if (std::strcmp(env, "0") == 0)
        return false;
      if (std::strcmp(env, "1") == 0)
        return true;
      throw std::runtime_error(std::string(name) + " must be 0 or 1");
    }

    inline bool
    operator_probe_enabled(const bool default_value)
    {
      return read_bool_env("PRISMS_PF_C_PROBE", default_value);
    }

    // PRISMS_PF_C_COLORING=1: deal.II Portable MatrixFree cell coloring, so the
    // device scatter uses plain additions instead of atomics (one launch per
    // color). Default 0 = validated single-color atomic scatter.
    inline bool
    portable_coloring_enabled()
    {
      return read_bool_env("PRISMS_PF_C_COLORING", false);
    }

    // Cell-kernel choice. automatic (default): thread kernel where supported,
    // team kernel otherwise; an explicit PRISMS_PF_C_TEAM_SIZE implies team.
    enum class KernelChoice
    {
      automatic,
      team,
      thread
    };

    inline KernelChoice
    requested_kernel()
    {
      static const KernelChoice value = []() {
        const char *env = std::getenv("PRISMS_PF_C_KERNEL");
        if (env == nullptr || std::strcmp(env, "") == 0 ||
            std::strcmp(env, "auto") == 0)
          return requested_team_size() != 0 ? KernelChoice::team
                                             : KernelChoice::automatic;
        if (std::strcmp(env, "team") == 0)
          return KernelChoice::team;
        if (std::strcmp(env, "thread") == 0)
          return KernelChoice::thread;
        throw std::runtime_error(
          "PRISMS_PF_C_KERNEL must be auto, team or thread");
      }();
      return value;
    }

    inline int
    operator_probe_repeats()
    {
      return static_cast<int>(
        read_positive_env("PRISMS_PF_C_PROBE_REPEATS", 500, 1000000));
    }

    // Task scheme of the CPU MatrixFree objects (shared, generic, multigrid
    // levels). keep (default) = unchanged. deal.II 9.6 already uses none when
    // only one thread is available; otherwise partition_partition builds a
    // cell connectivity graph and task graph in MatrixFree::reinit().
    enum class CpuMatrixFreeTasks
    {
      keep,
      none,
      partition_partition,
      partition_color,
      color
    };

    inline CpuMatrixFreeTasks
    requested_cpu_matrix_free_tasks()
    {
      static const CpuMatrixFreeTasks value = []() {
        const char *env = std::getenv("PRISMS_PF_C_MF_TASKS");
        if (env == nullptr || std::strcmp(env, "") == 0 ||
            std::strcmp(env, "default") == 0)
          return CpuMatrixFreeTasks::keep;
        if (std::strcmp(env, "none") == 0)
          return CpuMatrixFreeTasks::none;
        if (std::strcmp(env, "partition_partition") == 0)
          return CpuMatrixFreeTasks::partition_partition;
        if (std::strcmp(env, "partition_color") == 0)
          return CpuMatrixFreeTasks::partition_color;
        if (std::strcmp(env, "color") == 0)
          return CpuMatrixFreeTasks::color;
        throw std::runtime_error(
          "PRISMS_PF_C_MF_TASKS must be default, none, partition_partition, "
          "partition_color or color");
      }();
      return value;
    }
  } // namespace ExperimentalGPU
} // namespace prismspf
