// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree
// Python bindings: the five Ellipsoid-node tree classes (each in its own translation unit).

#include "common.hpp"

namespace etpy {

void bind_ellipsoid_tree_point( py::module_& m );
void bind_ellipsoid_tree_aabb( py::module_& m );
void bind_ellipsoid_tree_ball( py::module_& m );
void bind_ellipsoid_tree_ellipsoid( py::module_& m );
void bind_ellipsoid_tree_simplex( py::module_& m );

void bind_ellipsoid_trees( py::module_& m )
{
    bind_ellipsoid_tree_point(m);
    bind_ellipsoid_tree_aabb(m);
    bind_ellipsoid_tree_ball(m);
    bind_ellipsoid_tree_ellipsoid(m);
    bind_ellipsoid_tree_simplex(m);
}

} // end namespace etpy
