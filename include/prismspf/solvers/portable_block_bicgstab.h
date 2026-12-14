#pragma once

// BiCGStab for the GPU block linear solve (e.g. the Newton system of the
// implicit Cahn-Hilliard example with fields c and mu).
//
// block_bicgstab_solve() is a line-by-line port of deal.II 9.6
// SolverBicgstab::solve()/iterate() with PreconditionIdentity: same updates,
// same residual estimate, same exact-residual option, same breakdown tests
// and the same restart after a breakdown. It is templated on the vector,
// operator and control types, so that it runs on BlockVectorOf<deal.II
// device vectors> in PRISMS-PF and on host vectors in the host check.
//
// VectorType needs: reinit(const VectorType &, bool omit_zeroing),
// equ(a, V), sadd(s, a, V), add(a, V), add(a, V, b, W), operator*(V),
// l2_norm(), add_and_dot(a, V, W). Operator needs vmult(dst, src).
// Control needs check(step, value) returning a State with the values
// iterate, success and failure (dealii::SolverControl does).

#include <array>
#include <cmath>
#include <cstddef>

namespace prismspf
{
  // Fixed number of blocks, each a vector with the operations above (for
  // example a deal.II LinearAlgebra::distributed::Vector on the device).
  // Reductions sum the blocks in order, like deal.II BlockVector.
  template <typename Vector, int n_blocks>
  class BlockVectorOf
  {
  public:
    using value_type = typename Vector::value_type;

    Vector &
    block(const int i)
    {
      return blocks_[i];
    }

    const Vector &
    block(const int i) const
    {
      return blocks_[i];
    }

    void
    reinit(const BlockVectorOf &other, const bool omit_zeroing = false)
    {
      for (int i = 0; i < n_blocks; ++i)
        blocks_[i].reinit(other.blocks_[i], omit_zeroing);
    }

    // this = a * V
    void
    equ(const value_type a, const BlockVectorOf &V)
    {
      for (int i = 0; i < n_blocks; ++i)
        blocks_[i].equ(a, V.blocks_[i]);
    }

    // this = s * this + a * V
    void
    sadd(const value_type s, const value_type a, const BlockVectorOf &V)
    {
      for (int i = 0; i < n_blocks; ++i)
        blocks_[i].sadd(s, a, V.blocks_[i]);
    }

    // this += a * V
    void
    add(const value_type a, const BlockVectorOf &V)
    {
      for (int i = 0; i < n_blocks; ++i)
        blocks_[i].add(a, V.blocks_[i]);
    }

    // this += a * V + b * W
    void
    add(const value_type   a,
        const BlockVectorOf &V,
        const value_type   b,
        const BlockVectorOf &W)
    {
      for (int i = 0; i < n_blocks; ++i)
        blocks_[i].add(a, V.blocks_[i], b, W.blocks_[i]);
    }

    value_type
    operator*(const BlockVectorOf &V) const
    {
      value_type sum = 0;
      for (int i = 0; i < n_blocks; ++i)
        sum += blocks_[i] * V.blocks_[i];
      return sum;
    }

    value_type
    l2_norm() const
    {
      value_type sum = 0;
      for (int i = 0; i < n_blocks; ++i)
        {
          const value_type norm = blocks_[i].l2_norm();
          sum += norm * norm;
        }
      return std::sqrt(sum);
    }

    // this += a * V, then return this * W
    value_type
    add_and_dot(const value_type a, const BlockVectorOf &V, const BlockVectorOf &W)
    {
      value_type sum = 0;
      for (int i = 0; i < n_blocks; ++i)
        sum += blocks_[i].add_and_dot(a, V.blocks_[i], W.blocks_[i]);
      return sum;
    }

  private:
    std::array<Vector, n_blocks> blocks_;
  };

  namespace BlockBiCGStab
  {
    template <typename State>
    struct IterationResult
    {
      bool         breakdown;
      State        state;
      unsigned int last_step;
      double       last_residual;
    };

    // deal.II SolverBicgstab::iterate() with PreconditionIdentity
    // (preconditioner.vmult(y, p) is y = p).
    template <typename VectorType, typename Operator, typename Control>
    IterationResult<typename Control::State>
    iterate(const Operator    &A,
            VectorType        &x,
            const VectorType  &b,
            Control           &control,
            const bool         exact_residual,
            const double       breakdown,
            const unsigned int last_step)
    {
      using State      = typename Control::State;
      using value_type = typename VectorType::value_type;

      VectorType r, rbar, p, y, z, t, v;
      r.reinit(x, true);
      rbar.reinit(x, true);
      p.reinit(x, true);
      y.reinit(x, true);
      z.reinit(x, true);
      t.reinit(x, true);
      v.reinit(x, true);

      A.vmult(r, x);
      r.sadd(-1., 1., b);
      value_type res = r.l2_norm();

      unsigned int step = last_step;

      State state = control.check(step, res);
      if (state == State::success)
        return {false, state, step, res};

      rbar.equ(1., r);

      value_type alpha = 1.;
      value_type rho   = 1.;
      value_type omega = 1.;

      do
        {
          ++step;

          const value_type rhobar = (step == 1 + last_step) ? res * res : r * rbar;

          if (std::fabs(rhobar) < breakdown)
            return {true, state, step, res};

          const value_type beta = rhobar * alpha / (rho * omega);
          rho                   = rhobar;
          if (step == last_step + 1)
            {
              p.equ(1., r);
            }
          else
            {
              p.sadd(beta, 1., r);
              p.add(-beta * omega, v);
            }

          y.equ(1., p);
          A.vmult(v, y);
          const value_type rbar_dot_v = rbar * v;
          if (std::fabs(rbar_dot_v) < breakdown)
            return {true, state, step, res};

          alpha = rho / rbar_dot_v;

          res = std::sqrt(r.add_and_dot(-alpha, v, r));

          // Early success (deal.II lac/bicgstab_early): x = x + alpha * y.
          if (control.check(step, res) == State::success)
            {
              x.add(alpha, y);
              return {false, State::success, step, res};
            }

          z.equ(1., r);
          A.vmult(t, z);
          const value_type t_dot_r   = t * r;
          const value_type t_squared = t * t;
          if (t_squared < breakdown)
            return {true, state, step, res};
          omega = t_dot_r / t_squared;
          x.add(alpha, y, omega, z);

          if (exact_residual)
            {
              r.add(-omega, t);
              // criterion(): t = A x - b, res = |t|
              A.vmult(t, x);
              res = std::sqrt(t.add_and_dot(-1.0, b, t));
            }
          else
            res = std::sqrt(r.add_and_dot(-omega, t, r));

          state = control.check(step, res);
        }
      while (state == State::iterate);

      return {false, state, step, res};
    }
  } // namespace BlockBiCGStab

  // deal.II SolverBicgstab::solve() (restart after a breakdown). Returns
  // true on success; on failure the caller throws NoConvergence like deal.II.
  template <typename VectorType, typename Operator, typename Control>
  bool
  block_bicgstab_solve(const Operator   &A,
                       VectorType       &x,
                       const VectorType &b,
                       Control          &control,
                       const bool        exact_residual,
                       const double      breakdown)
  {
    using State = typename Control::State;
    BlockBiCGStab::IterationResult<State> result{false, State::failure, 0, 0.};
    do
      {
        result = BlockBiCGStab::iterate(
          A, x, b, control, exact_residual, breakdown, result.last_step);
      }
    while (result.state == State::iterate);
    return result.state == State::success;
  }
} // namespace prismspf
