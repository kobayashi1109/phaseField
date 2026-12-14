// Host check of prismspf::block_bicgstab_solve() (portable_block_bicgstab.h)
// on BlockVectorOf<host vector, 2> with a nonsymmetric 2x2-block matrix like
// a Newton system: [M, a K; -b M - k K, M] (M: mass-like, K: Laplacian-like).
// The solution is compared with a dense Gaussian elimination, with both the
// exact and the estimated residual; reaching the step limit must fail.
#include <prismspf/solvers/portable_block_bicgstab.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

struct HostVector
{
  using value_type = double;
  std::vector<double> v;

  void
  reinit(const HostVector &o, bool = false)
  {
    v.assign(o.v.size(), 0.0);
  }
  void
  equ(double a, const HostVector &V)
  {
    for (size_t i = 0; i < v.size(); ++i)
      v[i] = a * V.v[i];
  }
  void
  sadd(double s, double a, const HostVector &V)
  {
    for (size_t i = 0; i < v.size(); ++i)
      v[i] = s * v[i] + a * V.v[i];
  }
  void
  add(double a, const HostVector &V)
  {
    for (size_t i = 0; i < v.size(); ++i)
      v[i] += a * V.v[i];
  }
  void
  add(double a, const HostVector &V, double b, const HostVector &W)
  {
    for (size_t i = 0; i < v.size(); ++i)
      v[i] += a * V.v[i] + b * W.v[i];
  }
  double
  operator*(const HostVector &V) const
  {
    double s = 0;
    for (size_t i = 0; i < v.size(); ++i)
      s += v[i] * V.v[i];
    return s;
  }
  double
  l2_norm() const
  {
    return std::sqrt((*this) * (*this));
  }
  double
  add_and_dot(double a, const HostVector &V, const HostVector &W)
  {
    add(a, V);
    return (*this) * W;
  }
};

using BV = prismspf::BlockVectorOf<HostVector, 2>;

struct Control
{
  enum class State
  {
    iterate,
    success,
    failure
  };
  double       tol;
  unsigned int max_steps, last_step = 0;
  State
  check(unsigned int step, double value)
  {
    last_step = step;
    if (value <= tol)
      return State::success;
    if (step >= max_steps || std::isnan(value))
      return State::failure;
    return State::iterate;
  }
};

constexpr int N = 30; // per block

struct Operator
{
  std::vector<double> A; // (2N)^2 dense
  void
  vmult(BV &dst, const BV &src) const
  {
    for (int i = 0; i < 2 * N; ++i)
      {
        double s = 0;
        for (int j = 0; j < 2 * N; ++j)
          s += A[i * 2 * N + j] * src.block(j / N).v[j % N];
        dst.block(i / N).v[i % N] = s;
      }
  }
};

std::vector<double>
gauss_solve(std::vector<double> A, std::vector<double> b)
{
  const int n = (int)b.size();
  for (int k = 0; k < n; ++k)
    {
      int p = k;
      for (int i = k + 1; i < n; ++i)
        if (std::fabs(A[i * n + k]) > std::fabs(A[p * n + k]))
          p = i;
      for (int j = 0; j < n; ++j)
        std::swap(A[k * n + j], A[p * n + j]);
      std::swap(b[k], b[p]);
      for (int i = k + 1; i < n; ++i)
        {
          const double f = A[i * n + k] / A[k * n + k];
          for (int j = k; j < n; ++j)
            A[i * n + j] -= f * A[k * n + j];
          b[i] -= f * b[k];
        }
    }
  std::vector<double> x(n);
  for (int i = n - 1; i >= 0; --i)
    {
      double s = b[i];
      for (int j = i + 1; j < n; ++j)
        s -= A[i * n + j] * x[j];
      x[i] = s / A[i * n + i];
    }
  return x;
}

double
run(bool exact_residual, double breakdown, unsigned int &steps, bool &ok,
    unsigned int max_steps = 1000)
{
  std::mt19937                           rng(5);
  std::uniform_real_distribution<double> U(-1, 1);
  Operator                               op;
  op.A.assign(4 * N * N, 0.0);
  auto at = [&](int i, int j) -> double & { return op.A[i * 2 * N + j]; };
  const double a = 0.05, b = 2.0, k = 1.5;
  for (int i = 0; i < N; ++i)
    {
      const double m = 1.0 + 0.2 * std::fabs(U(rng));
      at(i, i) += m;         // M (c, c)
      at(N + i, N + i) += m; // M (mu, mu)
      at(N + i, i) += -b * m * (1.0 + 0.3 * U(rng));
      for (int s : {-1, 1})
        if (i + s >= 0 && i + s < N)
          {
            at(i, N + i + s) += -a;    // a K (c, mu)
            at(N + i, i + s) += k;     // -k K (mu, c)
          }
      at(i, N + i) += 2 * a;
      at(N + i, i) += -2 * k;
    }
  BV bvec, x;
  bvec.block(0).v.resize(N);
  bvec.block(1).v.resize(N);
  x.block(0).v.assign(N, 0.0);
  x.block(1).v.assign(N, 0.0);
  std::vector<double> bflat(2 * N);
  for (int i = 0; i < 2 * N; ++i)
    bvec.block(i / N).v[i % N] = bflat[i] = U(rng);

  Control control{1e-12, max_steps};
  ok    = prismspf::block_bicgstab_solve(op, x, bvec, control, exact_residual, breakdown);
  steps = control.last_step;
  const auto ref = gauss_solve(op.A, bflat);
  double     e = 0, s = 0;
  for (int i = 0; i < 2 * N; ++i)
    {
      const double d = x.block(i / N).v[i % N] - ref[i];
      e += d * d;
      s += ref[i] * ref[i];
    }
  return std::sqrt(e / s);
}

int
main()
{
  int  fails = 0;
  auto check = [&](const char *name, bool exact, double breakdown)
  {
    unsigned int steps;
    bool         ok;
    const double err  = run(exact, breakdown, steps, ok);
    const bool   pass = ok && err < 1e-9;
    std::printf("%-46s steps = %3u  rel. error = %.3e  %s\n",
                name,
                steps,
                err,
                pass ? "OK" : "UNEXPECTED");
    fails += !pass;
  };
  check("exact residual (PRISMS-PF default)", true, 2.2250738585072014e-308);
  check("estimated residual", false, 2.2250738585072014e-308);
  {
    // Too few steps: must report failure (the solver then throws
    // NoConvergence in PRISMS-PF, like deal.II).
    unsigned int steps;
    bool         ok;
    run(true, 2.2250738585072014e-308, steps, ok, 5);
    const bool pass = !ok && steps == 5;
    std::printf("%-46s steps = %3u  converged = %d  %s\n",
                "max steps reached -> failure",
                steps,
                ok,
                pass ? "OK" : "UNEXPECTED");
    fails += !pass;
  }
  std::printf("%s\n", fails ? "TEST FAILED" : "ALL CHECKS PASSED");
  return fails;
}
