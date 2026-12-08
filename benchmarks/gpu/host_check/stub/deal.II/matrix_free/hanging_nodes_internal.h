#pragma once
#include <cstdint>
namespace dealii { namespace internal { namespace MatrixFreeFunctions {
enum class ConstraintKinds : std::uint16_t { unconstrained = 0, other = 1 }; } } }
