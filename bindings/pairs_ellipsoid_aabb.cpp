// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree
// Python bindings: collision pairs between Ellipsoid-node and AABB-node trees.

#include "tree_bindings.hpp"

namespace etpy {

void bind_pairs_ellipsoid_aabb( py::module_& m ) { bind_family_pairs<Ellipsoid, AABB>(m); }

} // end namespace etpy
