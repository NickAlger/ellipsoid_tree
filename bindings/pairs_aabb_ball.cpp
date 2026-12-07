// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree
// Python bindings: collision pairs between AABB-node and Ball-node trees.

#include "tree_bindings.hpp"

namespace etpy {

void bind_pairs_aabb_ball( py::module_& m ) { bind_family_pairs<AABB, Ball>(m); }

} // end namespace etpy
