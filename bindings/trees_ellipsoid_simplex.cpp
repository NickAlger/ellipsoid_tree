// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree
// Python bindings: the Ellipsoid-node tree class over Simplex leaves (one class per
// translation unit keeps compile memory bounded).

#include "tree_bindings.hpp"

namespace etpy {

void bind_ellipsoid_tree_simplex( py::module_& m ) { bind_tree<Simplex, Ellipsoid>(m); }

} // end namespace etpy
