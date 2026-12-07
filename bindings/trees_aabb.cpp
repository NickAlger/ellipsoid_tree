// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree
// Python bindings: the five AABB-node tree classes.

#include "tree_bindings.hpp"

namespace etpy {

void bind_aabb_trees( py::module_& m ) { bind_family<AABB>(m); }

} // end namespace etpy
