#pragma once
namespace dealii {
template <int rank, int dim, typename Number> struct Tensor {
  Number v[dim] = {};
  Number &operator[](int i) { return v[i]; }
  const Number &operator[](int i) const { return v[i]; }
  Tensor operator-() const { Tensor r; for (int i = 0; i < dim; ++i) r[i] = -v[i]; return r; }
};
template <int dim, typename Number>
Tensor<1, dim, Number> operator*(Number a, const Tensor<1, dim, Number> &t) {
  Tensor<1, dim, Number> r; for (int i = 0; i < dim; ++i) r[i] = a * t[i]; return r; }
template <int dim, typename Number>
Tensor<1, dim, Number> operator*(const Tensor<1, dim, Number> &t, Number a) {
  Tensor<1, dim, Number> r; for (int i = 0; i < dim; ++i) r[i] = t[i] * a; return r; }
template <int dim, typename Number>
Tensor<1, dim, Number> operator+(const Tensor<1, dim, Number> &a, const Tensor<1, dim, Number> &b) {
  Tensor<1, dim, Number> r; for (int i = 0; i < dim; ++i) r[i] = a[i] + b[i]; return r; }
}
