// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree
// Python bindings: the AABB-node tree class over Ball leaves (one class per
// translation unit keeps compile memory bounded).

#include "tree_bindings.hpp"

namespace etpy {

void bind_aabb_tree_ball( py::module_& m ) { bind_tree<Ball, AABB>(m); }

} // end namespace etpy
