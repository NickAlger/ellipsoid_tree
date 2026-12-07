// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree
// Python bindings: collision pairs between AABB-node and AABB-node trees.

#include "tree_bindings.hpp"

namespace etpy {

void bind_pairs_aabb_aabb( py::module_& m ) { bind_family_pairs<AABB, AABB>(m); }

} // end namespace etpy
