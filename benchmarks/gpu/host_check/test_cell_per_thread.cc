// Host check of prismspf::CellPerThread::Kernel against a direct (non sum-factorized)
// evaluation of the same weak form. Stub headers stand in for deal.II/Kokkos.
#define PRISMS_PF_GPU
#include <prismspf/solvers/portable_cell_per_thread.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using Flags = dealii::EvaluationFlags::EvaluationFlags;

struct AcPDE {  // same formula as Allen-Cahn GpuRHS
  double dt, mobility, gradient_energy;
  static constexpr Flags evaluation_flags = static_cast<Flags>(3);
  static constexpr Flags integration_flags = evaluation_flags;
  template <typename F> void operator()(F &field) const {
    const double n_val = field.get_value();
    const auto n_grad = field.get_gradient();
    const double f_well = 4.0 * n_val * (n_val - 1.0) * (n_val - 0.5);
    field.set_value_term(n_val - dt * mobility * f_well);
    field.set_gradient_term(-dt * gradient_energy * mobility * n_grad);
  }
};
struct LapPDE {  // same as Laplace GpuLHS
  static constexpr Flags evaluation_flags = dealii::EvaluationFlags::gradients;
  static constexpr Flags integration_flags = dealii::EvaluationFlags::gradients;
  template <typename F> void operator()(const F &field) const { field.set_gradient_term(field.get_gradient()); }
};

static double lag(const std::vector<double> &x, int k, double t) {
  double r = 1; for (size_t m = 0; m < x.size(); ++m) if ((int)m != k) r *= (t - x[m]) / (x[k] - x[m]); return r; }
static double dlag(const std::vector<double> &x, int k, double t) {
  double s = 0; for (size_t m = 0; m < x.size(); ++m) { if ((int)m == k) continue;
    double r = 1 / (x[k] - x[m]); for (size_t l = 0; l < x.size(); ++l) if ((int)l != k && l != m) r *= (t - x[l]) / (x[k] - x[l]); s += r; }
  return s; }

template <int degree, typename PDE>
double run(const PDE &pde, bool gauss, bool transpose_reference = false) {
  using MF = dealii::Portable::MatrixFree<2, double>;
  constexpr int n = degree + 1, nq = n * n, nc = 7, ndofs = 40;
  std::vector<double> sup = degree == 1 ? std::vector<double>{0, 1} : std::vector<double>{0, 0.5, 1};
  std::vector<double> qp = sup;
  if (gauss) qp = degree == 1 ? std::vector<double>{0.5 - 0.5 / std::sqrt(3.), 0.5 + 0.5 / std::sqrt(3.)}
                              : std::vector<double>{0.5 - 0.5 * std::sqrt(0.6), 0.5, 0.5 + 0.5 * std::sqrt(0.6)};
  std::mt19937 rng(42 + degree + 10 * gauss); std::uniform_real_distribution<double> U(-1, 1);
  MF::Data d;
  d.n_cells = nc; d.use_coloring = false;
  d.shape_values.a.resize(n * n); d.shape_gradients.a.resize(n * n); d.co_shape_gradients.a.resize(n * n);
  for (int k = 0; k < n; ++k) for (int q = 0; q < n; ++q) {
    d.shape_values.a[k * n + q] = lag(sup, k, qp[q]);
    d.shape_gradients.a[k * n + q] = dlag(sup, k, qp[q]);
    d.co_shape_gradients.a[k * n + q] = dlag(qp, k, qp[q]); }
  d.local_to_global.nc = nc; d.local_to_global.a.resize(nc * nq);
  for (auto &v : d.local_to_global.a) v = std::uniform_int_distribution<long>(0, ndofs - 1)(rng);
  d.JxW.nc = nc; d.JxW.a.resize(nc * nq); for (auto &v : d.JxW.a) v = 0.5 + 0.5 * std::fabs(U(rng));
  d.inv_jacobian.nc = nc; d.inv_jacobian.nq = nq; d.inv_jacobian.a.resize(nc * nq * 4); for (auto &v : d.inv_jacobian.a) v = U(rng);
  d.constraint_mask.a.assign(nc, dealii::internal::MatrixFreeFunctions::ConstraintKinds::unconstrained);
  std::vector<double> src(ndofs), dst(ndofs, 0.0), ref(ndofs, 0.0);
  for (auto &v : src) v = U(rng);

  prismspf::CellPerThread::Kernel<2, degree, double, PDE> kernel{d, src.data(), dst.data(), pde};
  for (int c = 0; c < nc; ++c) kernel(c);

  constexpr bool iv = PDE::integration_flags & 1, ig = PDE::integration_flags & 2;
  for (int c = 0; c < nc; ++c) {
    double u[nq]; for (int i = 0; i < nq; ++i) u[i] = src[d.local_to_global(c, i)];
    double res[nq] = {};
    for (int qy = 0; qy < n; ++qy) for (int qx = 0; qx < n; ++qx) {
      const int q = qx + n * qy;
      double val = 0, r0 = 0, r1 = 0;
      for (int b = 0; b < n; ++b) for (int a = 0; a < n; ++a) {
        const double ua = u[a + n * b];
        val += lag(sup, a, qp[qx]) * lag(sup, b, qp[qy]) * ua;
        r0 += dlag(sup, a, qp[qx]) * lag(sup, b, qp[qy]) * ua;
        r1 += lag(sup, a, qp[qx]) * dlag(sup, b, qp[qy]) * ua; }
      auto M = [&](int i, int j) { return transpose_reference ? d.inv_jacobian(c, q, j, i) : d.inv_jacobian(c, q, i, j); };
      double gr[2]; for (int d1 = 0; d1 < 2; ++d1) gr[d1] = M(0, d1) * r0 + M(1, d1) * r1;
      double vt = 0, g[2] = {gr[0], gr[1]};
      if constexpr (std::is_same_v<PDE, AcPDE>) {
        const double fw = 4.0 * val * (val - 1.0) * (val - 0.5);
        vt = val - pde.dt * pde.mobility * fw;
        for (double &x : g) x *= -pde.dt * pde.gradient_energy * pde.mobility; }
      const double w = d.JxW(c, q);
      double sg[2]; for (int d1 = 0; d1 < 2; ++d1) sg[d1] = (M(d1, 0) * g[0] + M(d1, 1) * g[1]) * w;
      for (int b = 0; b < n; ++b) for (int a = 0; a < n; ++a) {
        double r = 0;
        if (iv) r += vt * w * lag(sup, a, qp[qx]) * lag(sup, b, qp[qy]);
        if (ig) r += sg[0] * dlag(sup, a, qp[qx]) * lag(sup, b, qp[qy]) + sg[1] * lag(sup, a, qp[qx]) * dlag(sup, b, qp[qy]);
        res[a + n * b] += r; } }
    for (int i = 0; i < nq; ++i) ref[d.local_to_global(c, i)] += res[i]; }
  double e = 0, s = 0; for (int i = 0; i < ndofs; ++i) { e += (dst[i] - ref[i]) * (dst[i] - ref[i]); s += ref[i] * ref[i]; }
  return std::sqrt(e / s);
}

int main() {
  const AcPDE ac{0.01, 1.0, 2.0}; const LapPDE lap{};
  int fails = 0;
  auto check = [&](const char *name, double err, bool expect_pass) {
    const bool pass = err < 1e-13;
    std::printf("%-46s rel.L2 = %.3e  %s\n", name, err, pass == expect_pass ? "OK" : "UNEXPECTED");
    fails += pass != expect_pass; };
  check("Q1 Allen-Cahn (values+gradients), GL points", run<1>(ac, false), true);
  check("Q2 Allen-Cahn (values+gradients), GL points", run<2>(ac, false), true);
  check("Q1 Laplace (gradients), GL points", run<1>(lap, false), true);
  check("Q2 Laplace (gradients), GL points", run<2>(lap, false), true);
  check("Q2 Allen-Cahn, Gauss points (non-identity S)", run<2>(ac, true), true);
  check("Q2 Laplace, Gauss points (non-identity S)", run<2>(lap, true), true);
  check("sensitivity: transposed inv. Jacobian (must fail)", run<2>(lap, false, true), false);
  std::printf("%s\n", fails ? "TEST FAILED" : "ALL CHECKS PASSED");
  return fails;
}
