// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree
// Python bindings: the Ellipsoid-node tree class over Point leaves (one class per
// translation unit keeps compile memory bounded).

#include "tree_bindings.hpp"

namespace etpy {

void bind_ellipsoid_tree_point( py::module_& m ) { bind_tree<Point, Ellipsoid>(m); }

} // end namespace etpy
