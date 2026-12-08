#pragma once
namespace dealii {
template <int rank, int dim, typename Number> struct Tensor {
  Number v[dim] = {};
  Number &operator[](int i) { return v[i]; }
  const Number &operator[](int i) const { return v[i]; }
};
template <int dim, typename Number>
Tensor<1, dim, Number> operator*(Number a, const Tensor<1, dim, Number> &t) {
  Tensor<1, dim, Number> r; for (int i = 0; i < dim; ++i) r[i] = a * t[i]; return r; }
}
