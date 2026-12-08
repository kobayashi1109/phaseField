#pragma once
// Host stand-in for Portable::MatrixFree<dim,Number>::Data (2D, LayoutLeft-like accessors)
#include <vector>
#include <deal.II/matrix_free/hanging_nodes_internal.h>
namespace dealii { namespace Portable {
template <int dim, typename Number> struct MatrixFree {
  struct V1 { std::vector<Number> a; Number &operator()(int i) const { return const_cast<Number&>(a[i]); } };
  struct L2G { std::vector<long> a; int nc; long &operator()(int c, int i) const { return const_cast<long&>(a[c + nc * i]); } };
  struct C2 { std::vector<Number> a; int nc; Number &operator()(int c, int q) const { return const_cast<Number&>(a[c + nc * q]); } };
  struct IJ { std::vector<Number> a; int nc, nq; Number &operator()(int c, int q, int d1, int d2) const {
      return const_cast<Number&>(a[((c + nc * q) * dim + d1) * dim + d2]); } };
  struct Mask { std::vector<internal::MatrixFreeFunctions::ConstraintKinds> a;
    std::size_t extent(int) const { return a.size(); }
    internal::MatrixFreeFunctions::ConstraintKinds operator()(std::size_t i) const { return a[i]; } };
  struct Data {
    L2G local_to_global; IJ inv_jacobian; C2 JxW; Mask constraint_mask;
    V1 shape_values, shape_gradients, co_shape_gradients;
    unsigned int n_cells; bool use_coloring;
  };
}; } }
