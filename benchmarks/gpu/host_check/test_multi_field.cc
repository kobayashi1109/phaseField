// Host check of prismspf::CellPerThread::MultiKernel (portable_multi_field.h).
// 1. With one field it must give exactly the same result as the validated
//    single-field Kernel (same arithmetic, bit for bit).
// 2. With two fields and the coupled Allen-Cahn/Cahn-Hilliard formula it must
//    match a direct (non sum-factorized) evaluation of the same weak form.
// 3. Swapping the two source fields must change the result (sensitivity).
// 4. MultiIOKernel (separate inputs and outputs): equal to MultiKernel for
//    the explicit formula, and correct for the implicit Cahn-Hilliard
//    Jacobian (inputs change(c), change(mu), c; outputs c, mu).
// Stub headers stand in for deal.II/Kokkos (see README.md).
#define PRISMS_PF_GPU
#include <prismspf/solvers/portable_multi_field.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using Flags = dealii::EvaluationFlags::EvaluationFlags;
constexpr Flags value_and_gradient = static_cast<Flags>(3);

// Allen-Cahn GpuRHS written for the single-field kernel.
struct AcSingle
{
  double                 dt, mobility, gradient_energy;
  static constexpr Flags evaluation_flags  = value_and_gradient;
  static constexpr Flags integration_flags = value_and_gradient;
  template <typename F>
  void
  operator()(F &field) const
  {
    const double n_val  = field.get_value();
    const auto   n_grad = field.get_gradient();
    const double f_well = 4.0 * n_val * (n_val - 1.0) * (n_val - 0.5);
    field.set_value_term(n_val - dt * mobility * f_well);
    field.set_gradient_term(-dt * gradient_energy * mobility * n_grad);
  }
};

// The same formula written for the multi-field kernel (field 0).
struct AcMulti
{
  double                 dt, mobility, gradient_energy;
  static constexpr Flags evaluation_flags  = value_and_gradient;
  static constexpr Flags integration_flags = value_and_gradient;
  template <typename F>
  void
  operator()(F &field) const
  {
    const double n_val  = field.get_value(0);
    const auto   n_grad = field.get_gradient(0);
    const double f_well = 4.0 * n_val * (n_val - 1.0) * (n_val - 0.5);
    field.set_value_term(0, n_val - dt * mobility * f_well);
    field.set_gradient_term(0, -dt * gradient_energy * mobility * n_grad);
  }
};

// Coupled Allen-Cahn/Cahn-Hilliard RHS (same formula as the CPU compute_rhs
// of applications/coupled_allen_cahn_cahn_hilliard). Field 0: c, field 1: n.
struct Coupled
{
  double                 dt, Mc, Mn, Kn;
  static constexpr Flags evaluation_flags  = value_and_gradient;
  static constexpr Flags integration_flags = value_and_gradient;

  // Value and gradient terms at one point (shared with the reference).
  static void
  terms(const Coupled &p,
        double         c,
        const double  *cx,
        double         n,
        const double  *nx,
        double        &c_val,
        double        *c_grad,
        double        &n_val,
        double        *n_grad)
  {
    const double a1 = -4.776, a2 = 5.1622, a3 = -2.7375, a4 = 1.3687;
    const double a0 = -1.6704, b0 = -1.5924, b1 = -5.9746, b2 = 5.0;
    const double c2 = c * c, c3 = c * c2, c4 = c2 * c2;
    const double n2 = n * n, n3 = n * n2, n4 = n2 * n2, n5 = n * n4;
    const double fa    = a0 + a1 * c + a2 * c2 + a3 * c3 + a4 * c4;
    const double fa_c  = a1 + 2 * a2 * c + 3 * a3 * c2 + 4 * a4 * c3;
    const double fa_cc = 2 * a2 + 6 * a3 * c + 12 * a4 * c2;
    const double fb    = b0 + b1 * c + b2 * c2;
    const double fb_c  = b1 + 2 * b2 * c;
    const double fb_cc = 2 * b2;
    const double h     = 10.0 * n3 - 15.0 * n4 + 6.0 * n5;
    const double hn    = 30.0 * n2 - 60.0 * n3 + 30.0 * n4;
    for (int d = 0; d < 2; ++d)
      {
        const double mu_grad =
          -(cx[d] * ((1.0 - h) * fa_cc + h * fb_cc) + nx[d] * ((fb_c - fa_c) * hn));
        c_grad[d] = -p.dt * (p.Mc * -mu_grad);
        n_grad[d] = -p.dt * (p.Kn * p.Mn * nx[d]);
      }
    c_val = c;
    n_val = n + p.dt * (-p.Mn * (fb - fa) * hn);
  }

  template <typename F>
  void
  operator()(F &field) const
  {
    const double c  = field.get_value(0);
    const auto   cx = field.get_gradient(0);
    const double n  = field.get_value(1);
    const auto   nx = field.get_gradient(1);
    const double cxa[2] = {cx[0], cx[1]}, nxa[2] = {nx[0], nx[1]};
    double       c_val, n_val, cg[2], ng[2];
    terms(*this, c, cxa, n, nxa, c_val, cg, n_val, ng);
    typename F::Gradient c_grad, n_grad;
    c_grad[0] = cg[0];
    c_grad[1] = cg[1];
    n_grad[0] = ng[0];
    n_grad[1] = ng[1];
    field.set_value_term(0, c_val);
    field.set_gradient_term(0, c_grad);
    field.set_value_term(1, n_val);
    field.set_gradient_term(1, n_grad);
  }
};

// Implicit Cahn-Hilliard Jacobian (same formula as compute_lhs of
// applications/cahn_hilliard/implicit). Inputs: 0 = change(c),
// 1 = change(mu), 2 = c. Outputs: 0 = c, 1 = mu.
struct ChLhs
{
  double                 dt, Mc, Kc, Wc;
  static constexpr Flags evaluation_flags  = value_and_gradient;
  static constexpr Flags integration_flags = value_and_gradient;

  static void
  terms(const ChLhs  &p,
        double        dc,
        const double *dc_grad,
        double        dmu,
        const double *dmu_grad,
        double        c,
        double       &v0,
        double       *g0,
        double       &v1,
        double       *g1)
  {
    const double j_c_c   = -dc;
    const double j_mu_c  = -p.Wc * (0.5 + 3.0 * (c * (c - 1.0))) * dc;
    const double j_mu_mu = dmu;
    v0                   = -j_c_c;
    v1                   = -j_mu_c - j_mu_mu;
    for (int d = 0; d < 2; ++d)
      {
        g0[d] = p.dt * p.Mc * dmu_grad[d];
        g1[d] = p.Kc * dc_grad[d];
      }
  }

  template <typename F>
  void
  operator()(F &field) const
  {
    const double dc   = field.get_value(0);
    const auto   dcg  = field.get_gradient(0);
    const double dmu  = field.get_value(1);
    const auto   dmug = field.get_gradient(1);
    const double c    = field.get_value(2);
    const double a[2] = {dcg[0], dcg[1]}, b[2] = {dmug[0], dmug[1]};
    double       v0, v1, g0[2], g1[2];
    terms(*this, dc, a, dmu, b, c, v0, g0, v1, g1);
    typename F::Gradient G0, G1;
    G0[0] = g0[0];
    G0[1] = g0[1];
    G1[0] = g1[0];
    G1[1] = g1[1];
    field.set_value_term(0, v0);
    field.set_gradient_term(0, G0);
    field.set_value_term(1, v1);
    field.set_gradient_term(1, G1);
  }
};

static double
lag(const std::vector<double> &x, int k, double t)
{
  double r = 1;
  for (size_t m = 0; m < x.size(); ++m)
    if ((int)m != k)
      r *= (t - x[m]) / (x[k] - x[m]);
  return r;
}
static double
dlag(const std::vector<double> &x, int k, double t)
{
  double s = 0;
  for (size_t m = 0; m < x.size(); ++m)
    {
      if ((int)m == k)
        continue;
      double r = 1 / (x[k] - x[m]);
      for (size_t l = 0; l < x.size(); ++l)
        if ((int)l != k && l != m)
          r *= (t - x[l]) / (x[k] - x[l]);
      s += r;
    }
  return s;
}

using MF = dealii::Portable::MatrixFree<2, double>;
constexpr int nc = 7, ndofs = 40;

struct Setup
{
  MF::Data            d;
  std::vector<double> sup, qp;
};

template <int degree>
Setup
make_setup(bool gauss, unsigned seed)
{
  constexpr int n = degree + 1, nq = n * n;
  Setup         s;
  s.sup = degree == 1 ? std::vector<double>{0, 1} : std::vector<double>{0, 0.5, 1};
  s.qp  = s.sup;
  if (gauss)
    s.qp = degree == 1 ?
             std::vector<double>{0.5 - 0.5 / std::sqrt(3.), 0.5 + 0.5 / std::sqrt(3.)} :
             std::vector<double>{0.5 - 0.5 * std::sqrt(0.6), 0.5, 0.5 + 0.5 * std::sqrt(0.6)};
  std::mt19937                           rng(seed);
  std::uniform_real_distribution<double> U(-1, 1);
  MF::Data                              &d = s.d;
  d.n_cells                                = nc;
  d.use_coloring                           = false;
  d.shape_values.a.resize(n * n);
  d.shape_gradients.a.resize(n * n);
  d.co_shape_gradients.a.resize(n * n);
  for (int k = 0; k < n; ++k)
    for (int q = 0; q < n; ++q)
      {
        d.shape_values.a[k * n + q]       = lag(s.sup, k, s.qp[q]);
        d.shape_gradients.a[k * n + q]    = dlag(s.sup, k, s.qp[q]);
        d.co_shape_gradients.a[k * n + q] = dlag(s.qp, k, s.qp[q]);
      }
  d.local_to_global.nc = nc;
  d.local_to_global.a.resize(nc * nq);
  for (auto &v : d.local_to_global.a)
    v = std::uniform_int_distribution<long>(0, ndofs - 1)(rng);
  d.JxW.nc = nc;
  d.JxW.a.resize(nc * nq);
  for (auto &v : d.JxW.a)
    v = 0.5 + 0.5 * std::fabs(U(rng));
  d.inv_jacobian.nc = nc;
  d.inv_jacobian.nq = nq;
  d.inv_jacobian.a.resize(nc * nq * 4);
  for (auto &v : d.inv_jacobian.a)
    v = U(rng);
  d.constraint_mask.a.assign(
    nc, dealii::internal::MatrixFreeFunctions::ConstraintKinds::unconstrained);
  return s;
}

std::vector<double>
random_vector(unsigned seed, double lo, double hi)
{
  std::mt19937                           rng(seed);
  std::uniform_real_distribution<double> U(lo, hi);
  std::vector<double>                    v(ndofs);
  for (auto &x : v)
    x = U(rng);
  return v;
}

// 1. One field: multi kernel vs single kernel, max |difference|.
template <int degree>
double
one_field_difference(bool gauss)
{
  const Setup s   = make_setup<degree>(gauss, 7 + degree + 10 * gauss);
  const auto  src = random_vector(3, -0.2, 1.2);

  std::vector<double> dst_single(ndofs, 0.0), dst_multi(ndofs, 0.0);
  prismspf::CellPerThread::Kernel<2, degree, double, AcSingle> single{
    s.d, src.data(), dst_single.data(), AcSingle{0.01, 1.0, 2.0}};
  prismspf::CellPerThread::MultiKernel<2, degree, 1, double, AcMulti> multi{
    s.d, {}, {}, AcMulti{0.01, 1.0, 2.0}};
  multi.src[0] = src.data();
  multi.dst[0] = dst_multi.data();
  for (int c = 0; c < nc; ++c)
    {
      single(c);
      multi(c);
    }
  double e = 0;
  for (int i = 0; i < ndofs; ++i)
    e = std::max(e, std::fabs(dst_single[i] - dst_multi[i]));
  return e;
}

// 2./3. Two coupled fields vs direct evaluation; relative L2 over both.
template <int degree>
double
coupled_error(bool gauss, bool swap_sources)
{
  constexpr int n = degree + 1, nq = n * n;
  const Setup   s = make_setup<degree>(gauss, 42 + degree + 10 * gauss);
  const auto   &d = s.d;
  const Coupled pde{0.01, 1.0, 150.0, 0.3};

  const auto c_src = random_vector(11, 0.0, 0.2);
  const auto n_src = random_vector(12, -0.1, 1.1);

  std::vector<double> c_dst(ndofs, 0.0), n_dst(ndofs, 0.0);
  prismspf::CellPerThread::MultiKernel<2, degree, 2, double, Coupled> kernel{
    d, {}, {}, pde};
  kernel.src[0] = swap_sources ? n_src.data() : c_src.data();
  kernel.src[1] = swap_sources ? c_src.data() : n_src.data();
  kernel.dst[0] = c_dst.data();
  kernel.dst[1] = n_dst.data();
  for (int c = 0; c < nc; ++c)
    kernel(c);

  std::vector<double> c_ref(ndofs, 0.0), n_ref(ndofs, 0.0);
  const auto         &sup = s.sup;
  const auto         &qp  = s.qp;
  for (int cell = 0; cell < nc; ++cell)
    {
      double uc[nq], un[nq];
      for (int i = 0; i < nq; ++i)
        {
          uc[i] = c_src[d.local_to_global(cell, i)];
          un[i] = n_src[d.local_to_global(cell, i)];
        }
      double rc[nq] = {}, rn[nq] = {};
      for (int qy = 0; qy < n; ++qy)
        for (int qx = 0; qx < n; ++qx)
          {
            const int q = qx + n * qy;
            // Values and reference gradients of both fields.
            double vc = 0, vn = 0, gc_r[2] = {}, gn_r[2] = {};
            for (int b = 0; b < n; ++b)
              for (int a = 0; a < n; ++a)
                {
                  const double phi  = lag(sup, a, qp[qx]) * lag(sup, b, qp[qy]);
                  const double dphx = dlag(sup, a, qp[qx]) * lag(sup, b, qp[qy]);
                  const double dphy = lag(sup, a, qp[qx]) * dlag(sup, b, qp[qy]);
                  vc += phi * uc[a + n * b];
                  vn += phi * un[a + n * b];
                  gc_r[0] += dphx * uc[a + n * b];
                  gc_r[1] += dphy * uc[a + n * b];
                  gn_r[0] += dphx * un[a + n * b];
                  gn_r[1] += dphy * un[a + n * b];
                }
            auto   M = [&](int i, int j) { return d.inv_jacobian(cell, q, i, j); };
            double gc[2], gn[2];
            for (int d1 = 0; d1 < 2; ++d1)
              {
                gc[d1] = M(0, d1) * gc_r[0] + M(1, d1) * gc_r[1];
                gn[d1] = M(0, d1) * gn_r[0] + M(1, d1) * gn_r[1];
              }
            double c_val, n_val, cg[2], ng[2];
            Coupled::terms(pde, vc, gc, vn, gn, c_val, cg, n_val, ng);
            const double w = d.JxW(cell, q);
            double       scg[2], sng[2];
            for (int d1 = 0; d1 < 2; ++d1)
              {
                scg[d1] = (M(d1, 0) * cg[0] + M(d1, 1) * cg[1]) * w;
                sng[d1] = (M(d1, 0) * ng[0] + M(d1, 1) * ng[1]) * w;
              }
            for (int b = 0; b < n; ++b)
              for (int a = 0; a < n; ++a)
                {
                  const double phi  = lag(sup, a, qp[qx]) * lag(sup, b, qp[qy]);
                  const double dphx = dlag(sup, a, qp[qx]) * lag(sup, b, qp[qy]);
                  const double dphy = lag(sup, a, qp[qx]) * dlag(sup, b, qp[qy]);
                  rc[a + n * b] += c_val * w * phi + scg[0] * dphx + scg[1] * dphy;
                  rn[a + n * b] += n_val * w * phi + sng[0] * dphx + sng[1] * dphy;
                }
          }
      for (int i = 0; i < nq; ++i)
        {
          c_ref[d.local_to_global(cell, i)] += rc[i];
          n_ref[d.local_to_global(cell, i)] += rn[i];
        }
    }

  double e = 0, s2 = 0;
  for (int i = 0; i < ndofs; ++i)
    {
      e += (c_dst[i] - c_ref[i]) * (c_dst[i] - c_ref[i]) +
           (n_dst[i] - n_ref[i]) * (n_dst[i] - n_ref[i]);
      s2 += c_ref[i] * c_ref[i] + n_ref[i] * n_ref[i];
    }
  return std::sqrt(e / s2);
}

// MultiIOKernel with 2 inputs / 2 outputs and the explicit coupled formula
// must equal MultiKernel bit for bit (all terms are set).
template <int degree>
double
io_vs_multi_difference()
{
  const Setup   s = make_setup<degree>(false, 77 + degree);
  const Coupled pde{0.01, 1.0, 150.0, 0.3};
  const auto    c_src = random_vector(31, 0.0, 0.2), n_src = random_vector(32, -0.1, 1.1);
  std::vector<double> a0(ndofs, 0), a1(ndofs, 0), b0(ndofs, 0), b1(ndofs, 0);
  prismspf::CellPerThread::MultiKernel<2, degree, 2, double, Coupled> km{s.d, {}, {}, pde};
  prismspf::CellPerThread::MultiIOKernel<2, degree, 2, 2, double, Coupled> ki{s.d, {}, {}, pde};
  km.src[0] = ki.src[0] = c_src.data();
  km.src[1] = ki.src[1] = n_src.data();
  km.dst[0]             = a0.data();
  km.dst[1]             = a1.data();
  ki.dst[0]             = b0.data();
  ki.dst[1]             = b1.data();
  for (int c = 0; c < nc; ++c)
    {
      km(c);
      ki(c);
    }
  double e = 0;
  for (int i = 0; i < ndofs; ++i)
    e = std::max({e, std::fabs(a0[i] - b0[i]), std::fabs(a1[i] - b1[i])});
  return e;
}

// MultiIOKernel with the implicit Cahn-Hilliard Jacobian (3 inputs, 2
// outputs) vs a direct evaluation. swap: pass c as change(c) (sensitivity).
template <int degree>
double
ch_lhs_error(bool gauss, bool swap)
{
  constexpr int n = degree + 1, nq = n * n;
  const Setup   s = make_setup<degree>(gauss, 55 + degree + 10 * gauss);
  const auto   &d = s.d;
  const ChLhs   pde{5e-4, 1.0, 1.5, 16.0};
  const auto    dc = random_vector(41, -1.0, 1.0), dmu = random_vector(42, -1.0, 1.0),
             c = random_vector(43, 0.0, 1.0);

  std::vector<double> o0(ndofs, 0.0), o1(ndofs, 0.0);
  prismspf::CellPerThread::MultiIOKernel<2, degree, 3, 2, double, ChLhs> k{d, {}, {}, pde};
  k.src[0] = swap ? c.data() : dc.data();
  k.src[1] = dmu.data();
  k.src[2] = swap ? dc.data() : c.data();
  k.dst[0] = o0.data();
  k.dst[1] = o1.data();
  for (int cell = 0; cell < nc; ++cell)
    k(cell);

  std::vector<double> r0(ndofs, 0.0), r1(ndofs, 0.0);
  const auto         &sup = s.sup;
  const auto         &qp  = s.qp;
  for (int cell = 0; cell < nc; ++cell)
    {
      const std::vector<double> *in[3] = {&dc, &dmu, &c};
      double                     u[3][nq];
      for (int f = 0; f < 3; ++f)
        for (int i = 0; i < nq; ++i)
          u[f][i] = (*in[f])[d.local_to_global(cell, i)];
      double rr0[nq] = {}, rr1[nq] = {};
      for (int qy = 0; qy < n; ++qy)
        for (int qx = 0; qx < n; ++qx)
          {
            const int q = qx + n * qy;
            double    v[3] = {}, gr[3][2] = {};
            for (int b = 0; b < n; ++b)
              for (int a = 0; a < n; ++a)
                {
                  const double phi  = lag(sup, a, qp[qx]) * lag(sup, b, qp[qy]);
                  const double dphx = dlag(sup, a, qp[qx]) * lag(sup, b, qp[qy]);
                  const double dphy = lag(sup, a, qp[qx]) * dlag(sup, b, qp[qy]);
                  for (int f = 0; f < 3; ++f)
                    {
                      v[f] += phi * u[f][a + n * b];
                      gr[f][0] += dphx * u[f][a + n * b];
                      gr[f][1] += dphy * u[f][a + n * b];
                    }
                }
            auto   M = [&](int i, int j) { return d.inv_jacobian(cell, q, i, j); };
            double g[3][2];
            for (int f = 0; f < 3; ++f)
              for (int d1 = 0; d1 < 2; ++d1)
                g[f][d1] = M(0, d1) * gr[f][0] + M(1, d1) * gr[f][1];
            double v0, v1, g0[2], g1[2];
            ChLhs::terms(pde, v[0], g[0], v[1], g[1], v[2], v0, g0, v1, g1);
            const double w = d.JxW(cell, q);
            double       s0[2], s1[2];
            for (int d1 = 0; d1 < 2; ++d1)
              {
                s0[d1] = (M(d1, 0) * g0[0] + M(d1, 1) * g0[1]) * w;
                s1[d1] = (M(d1, 0) * g1[0] + M(d1, 1) * g1[1]) * w;
              }
            for (int b = 0; b < n; ++b)
              for (int a = 0; a < n; ++a)
                {
                  const double phi  = lag(sup, a, qp[qx]) * lag(sup, b, qp[qy]);
                  const double dphx = dlag(sup, a, qp[qx]) * lag(sup, b, qp[qy]);
                  const double dphy = lag(sup, a, qp[qx]) * dlag(sup, b, qp[qy]);
                  rr0[a + n * b] += v0 * w * phi + s0[0] * dphx + s0[1] * dphy;
                  rr1[a + n * b] += v1 * w * phi + s1[0] * dphx + s1[1] * dphy;
                }
          }
      for (int i = 0; i < nq; ++i)
        {
          r0[d.local_to_global(cell, i)] += rr0[i];
          r1[d.local_to_global(cell, i)] += rr1[i];
        }
    }
  double e = 0, s2 = 0;
  for (int i = 0; i < ndofs; ++i)
    {
      e += (o0[i] - r0[i]) * (o0[i] - r0[i]) + (o1[i] - r1[i]) * (o1[i] - r1[i]);
      s2 += r0[i] * r0[i] + r1[i] * r1[i];
    }
  return std::sqrt(e / s2);
}

int
main()
{
  int  fails = 0;
  auto check = [&](const char *name, double err, double tol, bool expect_pass)
  {
    const bool pass = err <= tol;
    std::printf("%-52s %.3e  %s\n",
                name,
                err,
                pass == expect_pass ? "OK" : "UNEXPECTED");
    fails += pass != expect_pass;
  };
  // Bit-for-bit: tolerance 0.
  check("1 field = single kernel, Q1 GL (max abs diff)", one_field_difference<1>(false), 0.0, true);
  check("1 field = single kernel, Q2 GL (max abs diff)", one_field_difference<2>(false), 0.0, true);
  check("1 field = single kernel, Q2 Gauss (max abs diff)", one_field_difference<2>(true), 0.0, true);
  check("2 fields coupled AC-CH, Q1 GL (rel. L2)", coupled_error<1>(false, false), 1e-13, true);
  check("2 fields coupled AC-CH, Q2 GL (rel. L2)", coupled_error<2>(false, false), 1e-13, true);
  check("2 fields coupled AC-CH, Q2 Gauss (rel. L2)", coupled_error<2>(true, false), 1e-13, true);
  check("sensitivity: swapped fields (must fail)", coupled_error<2>(false, true), 1e-13, false);
  check("IO kernel (2 in / 2 out) = multi kernel, Q1 (max abs)", io_vs_multi_difference<1>(), 0.0, true);
  check("IO kernel (2 in / 2 out) = multi kernel, Q2 (max abs)", io_vs_multi_difference<2>(), 0.0, true);
  check("IO kernel CH Jacobian (3 in / 2 out), Q1 GL", ch_lhs_error<1>(false, false), 1e-13, true);
  check("IO kernel CH Jacobian (3 in / 2 out), Q2 GL", ch_lhs_error<2>(false, false), 1e-13, true);
  check("IO kernel CH Jacobian (3 in / 2 out), Q2 Gauss", ch_lhs_error<2>(true, false), 1e-13, true);
  check("sensitivity: change(c) and c swapped (must fail)", ch_lhs_error<2>(false, true), 1e-13, false);
  std::printf("%s\n", fails ? "TEST FAILED" : "ALL CHECKS PASSED");
  return fails;
}
