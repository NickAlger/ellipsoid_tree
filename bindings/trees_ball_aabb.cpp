// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree
// Python bindings: the Ball-node tree class over AABB leaves (one class per
// translation unit keeps compile memory bounded).

#include "tree_bindings.hpp"

namespace etpy {

void bind_ball_tree_aabb( py::module_& m ) { bind_tree<AABB, Ball>(m); }

} // end namespace etpy
