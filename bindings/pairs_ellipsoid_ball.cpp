// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree
// Python bindings: collision pairs between Ellipsoid-node and Ball-node trees.

#include "tree_bindings.hpp"

namespace etpy {

void bind_pairs_ellipsoid_ball( py::module_& m ) { bind_family_pairs<Ellipsoid, Ball>(m); }

} // end namespace etpy
