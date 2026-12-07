// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree
// Python bindings: the five Ball-node tree classes.

#include "tree_bindings.hpp"

namespace etpy {

void bind_ball_trees( py::module_& m ) { bind_family<Ball>(m); }

} // end namespace etpy
