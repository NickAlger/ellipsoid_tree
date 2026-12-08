// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree
//
// Binding templates for the compiled tree classes (one per leaf type and node
// family) and for their tree-vs-tree pair queries.

#pragma once

#include <type_traits>

#include "common.hpp"

namespace etpy {

template <class Tree, class Query>
void def_query( py::class_<Tree>& cls )
{
    cls.def("collisions", []( const Tree& t, const Query& q ) { return t.collisions(q); },
            "query"_a, py::call_guard<py::gil_scoped_release>())
       .def("first_collision", []( const Tree& t, const Query& q ) { return t.first_collision(q); },
            "query"_a, py::call_guard<py::gil_scoped_release>())
       .def("collisions_batch",
            []( const Tree& t, const std::vector<Query>& qs, int num_threads ) { return t.collisions_batch(qs, num_threads); },
            "queries"_a, "num_threads"_a = 0, py::call_guard<py::gil_scoped_release>());
}

template <class Leaf, class Volume>
void bind_tree( py::module_& m )
{
    using Tree = ObjectTree<Leaf, Volume>;
    const std::string name = concrete_name<Leaf, Volume>();
    const std::string label = std::string(FamilyName<Volume>::get()) + "[" + Name<Leaf>::get() + "]";
    py::class_<Tree> cls(m, name.c_str(),
                         (label + ": tree with " + Name<Volume>::get() + " node volumes over "
                          + Name<Leaf>::get() + " leaves.").c_str());

    if constexpr ( std::is_same<Leaf, Point>::value )
    {
        cls.def(py::init([]( const RowsXd& points, const std::string& fit, double relative_padding, bool precompute,
                             double tau, double shape_regularization, int shape_iterations, int num_threads )
                {
                    return Tree(cols_from_rows(points),
                                make_options(fit, relative_padding, precompute, tau, shape_regularization, shape_iterations,
                                             num_threads));
                }),
                "points"_a, py::kw_only(), "fit"_a = "from_leaves", "relative_padding"_a = default_padding(),
                "precompute"_a = true, "tau"_a = 1.0, "shape_regularization"_a = 1e-6,
                "shape_iterations"_a = BuildOptions{}.shape_iterations, "num_threads"_a = 0,
                "Points as rows: shape (n, d).");
        cls.def_property_readonly("points", []( const Tree& t ) { return Eigen::MatrixXd(t.points().transpose()); });
    }
    else
    {
        cls.def(py::init([]( std::vector<Leaf> objects, const std::string& fit, double relative_padding,
                             bool precompute, double tau, double shape_regularization, int shape_iterations, int num_threads )
                {
                    return Tree(std::move(objects),
                                make_options(fit, relative_padding, precompute, tau, shape_regularization, shape_iterations,
                                             num_threads));
                }),
                "objects"_a, py::kw_only(), "fit"_a = "from_leaves", "relative_padding"_a = default_padding(),
                "precompute"_a = true, "tau"_a = 1.0, "shape_regularization"_a = 1e-6,
                "shape_iterations"_a = BuildOptions{}.shape_iterations, "num_threads"_a = 0);
        cls.def_property_readonly("objects", []( const Tree& t ) { return t.objects(); });
    }

    cls.def("__len__", &Tree::size)
       .def_property_readonly("size", &Tree::size)
       .def_property_readonly("dim", &Tree::dim)
       .def_property_readonly("num_nodes", []( const Tree& t ) { return t.bvh().num_nodes(); })
       .def("object", []( const Tree& t, int ii )
            {
                if ( ii < 0 || ii >= t.size() )
                {
                    throw py::index_error("object index out of range");
                }
                return Leaf(t.object(ii));
            }, "index"_a)
       .def("__repr__", [label]( const Tree& t )
            { return label + "(n=" + std::to_string(t.size()) + ", dim=" + std::to_string(t.dim()) + ")"; });

    def_query<Tree, Point>(cls);
    def_query<Tree, AABB>(cls);
    def_query<Tree, Ball>(cls);
    def_query<Tree, Ellipsoid>(cls);
    def_query<Tree, Simplex>(cls);
    def_query<Tree, Segment>(cls);
    def_query<Tree, Halfspace>(cls);
    // A raw point array is shorthand for Point (registered last so typed queries match first).
    cls.def("collisions", []( const Tree& t, const Eigen::VectorXd& p ) { return t.collisions(p); },
            "point"_a, py::call_guard<py::gil_scoped_release>())
       .def("first_collision", []( const Tree& t, const Eigen::VectorXd& p ) { return t.first_collision(p); },
            "point"_a, py::call_guard<py::gil_scoped_release>())
       .def("point_collisions_batch",
            []( const Tree& t, const RowsXd& points, int num_threads )
            { return t.point_collisions_batch(cols_from_rows(points), num_threads); },
            "points"_a, "num_threads"_a = 0, py::call_guard<py::gil_scoped_release>(),
            "Collision lists for many points at once; points has shape (m, d).")
       .def("self_collision_pairs", &Tree::self_collision_pairs, py::call_guard<py::gil_scoped_release>(),
            "Every intersecting pair (i, j), i < j, within the family.");

    if constexpr ( std::is_same<Leaf, Simplex>::value )
    {
        cls.def("affine_coordinates", []( const Tree& t, int ii, const Eigen::VectorXd& p )
                { return t.affine_coordinates(ii, p); }, "index"_a, "point"_a);
    }
    if constexpr ( std::is_same<Leaf, Ellipsoid>::value || std::is_same<Leaf, Ball>::value )
    {
        cls.def("rescale", &Tree::rescale, "factor"_a,
                "Scale every leaf about its own center; reuses the topology and eigendecompositions.");
    }

    m.def("pick_batches",
          []( const Tree& t, int max_batches, int num_threads ) { return pick_batches(t, max_batches, num_threads); },
          "tree"_a, "max_batches"_a = -1, "num_threads"_a = 0, py::call_guard<py::gil_scoped_release>(),
          "Greedy batches of mutually non-intersecting objects (anchors = object centers).");
    m.def("pick_batches",
          []( const Tree& t, const RowsXd& anchors, int max_batches, int num_threads )
          { return pick_batches(t, cols_from_rows(anchors), max_batches, num_threads); },
          "tree"_a, "anchor_points"_a, "max_batches"_a = -1, "num_threads"_a = 0,
          py::call_guard<py::gil_scoped_release>());
    m.def("draw_tree", []( Plot2D& f, const Tree& t, const DrawTreeOptions& o ) { draw_tree(f, t, o); },
          "figure"_a, "tree"_a, "options"_a = DrawTreeOptions{});
    m.def("draw_elements", []( Plot2D& f, const Tree& t, const std::vector<int>& inds, const Style& s )
          { draw_elements(f, t, inds, s); }, "figure"_a, "tree"_a, "indices"_a, "style"_a);
    m.def("draw_batches", []( Plot2D& f, const Tree& t, const std::vector<std::vector<int>>& batches,
                              double fill_alpha, double stroke_width )
          { draw_batches(f, t, batches, fill_alpha, stroke_width); },
          "figure"_a, "tree"_a, "batches"_a, "fill_alpha"_a = 0.3, "stroke_width"_a = 1.3);
}

template <class Volume>
void bind_family( py::module_& m )
{
    for_each_leaf([&]( auto tag ) { bind_tree<decltype(tag), Volume>(m); });
}

// Adds _collision_pairs(other) to the class of every (leaf, VA) tree, one
// overload per (leaf, VB) tree; et.collision_pairs dispatches through it, so
// overload resolution only scans the 15 candidates of the first argument's class.
template <class VA, class VB>
void bind_family_pairs( py::module_& )
{
    for_each_leaf([&]( auto tag_a )
    {
        using TA = ObjectTree<decltype(tag_a), VA>;
        auto cls = py::reinterpret_borrow<py::class_<TA>>(py::type::of<TA>());
        for_each_leaf([&]( auto tag_b )
        {
            using TB = ObjectTree<decltype(tag_b), VB>;
            cls.def("_collision_pairs", []( const TA& a, const TB& b ) { return collision_pairs(a, b); },
                    "other"_a, py::call_guard<py::gil_scoped_release>());
        });
    });
}

} // end namespace etpy
