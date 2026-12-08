// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree
// Python bindings: the AABB-node tree class over Ellipsoid leaves (one class per
// translation unit keeps compile memory bounded).

#include "tree_bindings.hpp"

namespace etpy {

void bind_aabb_tree_ellipsoid( py::module_& m ) { bind_tree<Ellipsoid, AABB>(m); }

} // end namespace etpy
