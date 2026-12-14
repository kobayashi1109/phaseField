#pragma once

// Device vector with the operations block_bicgstab_solve() needs
// (portable_block_bicgstab.h). Storage is a deal.II
// LinearAlgebra::distributed::Vector in MemorySpace::Default; every operation
// is a plain Kokkos loop on its values, like the validated GPU-native CG
// (portable_native_cg.h). Single MPI rank only (no communication), dot
// products are accumulated in double.

#ifndef PRISMS_PF_GPU
#  error "portable_device_vector.h requires PRISMS_PF_GPU"
#endif

#include <deal.II/base/memory_space.h>
#include <deal.II/lac/la_parallel_vector.h>

#include <Kokkos_Core.hpp>

#include <cmath>

namespace prismspf
{
  namespace ExperimentalGPU
  {
    // Free functions keep the CUDA lambdas out of class templates.
    template <typename Number>
    using DeviceRange = Kokkos::RangePolicy<
      typename dealii::MemorySpace::Default::kokkos_space::execution_space>;

    // x = a * v
    template <typename Number>
    void
    device_equ(Number *x, const Number a, const Number *v, const int n)
    {
      Kokkos::parallel_for(
        "prismspf::device_equ",
        DeviceRange<Number>(0, n),
        KOKKOS_LAMBDA(const int i) { x[i] = a * v[i]; });
    }

    // x = s * x + a * v
    template <typename Number>
    void
    device_sadd(Number *x, const Number s, const Number a, const Number *v, const int n)
    {
      Kokkos::parallel_for(
        "prismspf::device_sadd",
        DeviceRange<Number>(0, n),
        KOKKOS_LAMBDA(const int i) { x[i] = s * x[i] + a * v[i]; });
    }

    // x += a * v
    template <typename Number>
    void
    device_add(Number *x, const Number a, const Number *v, const int n)
    {
      Kokkos::parallel_for(
        "prismspf::device_add",
        DeviceRange<Number>(0, n),
        KOKKOS_LAMBDA(const int i) { x[i] += a * v[i]; });
    }

    // x += a * v + b * w
    template <typename Number>
    void
    device_add2(Number       *x,
                const Number  a,
                const Number *v,
                const Number  b,
                const Number *w,
                const int     n)
    {
      Kokkos::parallel_for(
        "prismspf::device_add2",
        DeviceRange<Number>(0, n),
        KOKKOS_LAMBDA(const int i) { x[i] += a * v[i] + b * w[i]; });
    }

    template <typename Number>
    double
    device_dot(const Number *u, const Number *v, const int n)
    {
      double result = 0.0;
      Kokkos::parallel_reduce(
        "prismspf::device_dot",
        DeviceRange<Number>(0, n),
        KOKKOS_LAMBDA(const int i, double &sum) {
          sum += static_cast<double>(u[i]) * static_cast<double>(v[i]);
        },
        result);
      return result;
    }

    // x += a * v, then return x . w
    template <typename Number>
    double
    device_add_and_dot(Number       *x,
                       const Number  a,
                       const Number *v,
                       const Number *w,
                       const int     n)
    {
      double result = 0.0;
      Kokkos::parallel_reduce(
        "prismspf::device_add_and_dot",
        DeviceRange<Number>(0, n),
        KOKKOS_LAMBDA(const int i, double &sum) {
          x[i] += a * v[i];
          sum += static_cast<double>(x[i]) * static_cast<double>(w[i]);
        },
        result);
      return result;
    }

    // x[i] *= d[i]
    template <typename Number>
    void
    device_scale(Number *x, const Number *d, const int n)
    {
      Kokkos::parallel_for(
        "prismspf::device_scale",
        DeviceRange<Number>(0, n),
        KOKKOS_LAMBDA(const int i) { x[i] *= d[i]; });
    }
  } // namespace ExperimentalGPU

  template <typename Number>
  class DeviceVectorOps
  {
  public:
    using value_type = Number;
    using Vector =
      dealii::LinearAlgebra::distributed::Vector<Number, dealii::MemorySpace::Default>;

    Vector &
    vector()
    {
      return vec_;
    }

    const Vector &
    vector() const
    {
      return vec_;
    }

    int
    size() const
    {
      return static_cast<int>(vec_.locally_owned_size());
    }

    void
    reinit(const DeviceVectorOps &other, const bool omit_zeroing = false)
    {
      vec_.reinit(other.vec_, omit_zeroing);
    }

    void
    equ(const Number a, const DeviceVectorOps &V)
    {
      ExperimentalGPU::device_equ(vec_.get_values(), a, V.vec_.get_values(), size());
    }

    void
    sadd(const Number s, const Number a, const DeviceVectorOps &V)
    {
      ExperimentalGPU::device_sadd(vec_.get_values(), s, a, V.vec_.get_values(), size());
    }

    void
    add(const Number a, const DeviceVectorOps &V)
    {
      ExperimentalGPU::device_add(vec_.get_values(), a, V.vec_.get_values(), size());
    }

    void
    add(const Number a, const DeviceVectorOps &V, const Number b, const DeviceVectorOps &W)
    {
      ExperimentalGPU::device_add2(
        vec_.get_values(), a, V.vec_.get_values(), b, W.vec_.get_values(), size());
    }

    Number
    operator*(const DeviceVectorOps &V) const
    {
      return static_cast<Number>(
        ExperimentalGPU::device_dot(vec_.get_values(), V.vec_.get_values(), size()));
    }

    Number
    l2_norm() const
    {
      return static_cast<Number>(std::sqrt(
        ExperimentalGPU::device_dot(vec_.get_values(), vec_.get_values(), size())));
    }

    Number
    add_and_dot(const Number a, const DeviceVectorOps &V, const DeviceVectorOps &W)
    {
      return static_cast<Number>(ExperimentalGPU::device_add_and_dot(
        vec_.get_values(), a, V.vec_.get_values(), W.vec_.get_values(), size()));
    }

    // vec_[i] *= d[i]
    void
    scale(const Vector &d)
    {
      ExperimentalGPU::device_scale(vec_.get_values(), d.get_values(), size());
    }

  private:
    Vector vec_;
  };
} // namespace prismspf
