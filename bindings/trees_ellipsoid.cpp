// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree
// Python bindings: the five Ellipsoid-node tree classes.

#include "tree_bindings.hpp"

namespace etpy {

void bind_ellipsoid_trees( py::module_& m ) { bind_family<Ellipsoid>(m); }

} // end namespace etpy
