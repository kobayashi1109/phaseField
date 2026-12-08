#pragma once
// Minimal host stand-in for the parts of Kokkos used by portable_cell_per_thread.h
#include <cstddef>
#include <vector>
#define KOKKOS_INLINE_FUNCTION inline
#define KOKKOS_FUNCTION
namespace Kokkos {
struct HostSpace {};
template <typename T> inline void atomic_add(T *p, T v) { *p += v; }
template <typename V> V create_mirror_view_and_copy(HostSpace, const V &v) { return v; }
}
