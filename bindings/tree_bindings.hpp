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

    using Leaf = typename Tree::leaf_type;
    cls.def("closest",
            []( const Tree& t, const Query& q, double tol, int maxit, bool polish, int nt )
            { return t.closest(q, make_distance_options(tol, maxit, polish, nt)); },
            "query"_a, ETPY_DISTANCE_KWARGS, py::call_guard<py::gil_scoped_release>())
       .def("closest_k",
            []( const Tree& t, const Query& q, int k, double tol, int maxit, bool polish, int nt )
            { return t.closest_k(q, k, make_distance_options(tol, maxit, polish, nt)); },
            "query"_a, "k"_a, ETPY_DISTANCE_KWARGS, py::call_guard<py::gil_scoped_release>())
       .def("closest_batch",
            []( const Tree& t, const std::vector<Query>& qs, double tol, int maxit, bool polish, int nt )
            { return to_batch(t.closest_batch(qs, make_distance_options(tol, maxit, polish, nt)), t.dim()); },
            "queries"_a, ETPY_DISTANCE_KWARGS, py::call_guard<py::gil_scoped_release>());
    if constexpr ( detail::is_farthest_pair<Query, Leaf>::value )
    {
        cls.def("farthest",
                []( const Tree& t, const Query& q, double tol, int maxit, bool polish, int nt )
                { return t.farthest(q, make_distance_options(tol, maxit, polish, nt)); },
                "query"_a, ETPY_DISTANCE_KWARGS, py::call_guard<py::gil_scoped_release>())
           .def("farthest_k",
                []( const Tree& t, const Query& q, int k, double tol, int maxit, bool polish, int nt )
                { return t.farthest_k(q, k, make_distance_options(tol, maxit, polish, nt)); },
                "query"_a, "k"_a, ETPY_DISTANCE_KWARGS, py::call_guard<py::gil_scoped_release>())
           .def("farthest_batch",
                []( const Tree& t, const std::vector<Query>& qs, double tol, int maxit, bool polish, int nt )
                { return to_batch(t.farthest_batch(qs, make_distance_options(tol, maxit, polish, nt)), t.dim()); },
                "queries"_a, ETPY_DISTANCE_KWARGS, py::call_guard<py::gil_scoped_release>());
    }
}

[[noreturn]] inline void unsupported_tree_farthest( const py::object& tree, const py::object& query )
{
    throw py::type_error("farthest distance is not supported for query " + py::str(py::type::of(query).attr("__name__")).cast<std::string>()
                         + " against " + py::repr(tree).cast<std::string>()
                         + ": AABB-Ellipsoid and Ellipsoid-Ellipsoid have no robust exact method, and halfspaces are unbounded");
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
                             double tau, double shape_regularization, int shape_iterations, int num_threads,
                             int leaf_size )
                {
                    return Tree(cols_from_rows(points),
                                make_options(fit, relative_padding, precompute, tau, shape_regularization, shape_iterations,
                                             num_threads, leaf_size));
                }),
                "points"_a, py::kw_only(), "fit"_a = "from_leaves", "relative_padding"_a = default_padding(),
                "precompute"_a = true, "tau"_a = 1.0, "shape_regularization"_a = 1e-6,
                "shape_iterations"_a = BuildOptions{}.shape_iterations, "num_threads"_a = 0,
                "leaf_size"_a = BuildOptions{}.leaf_size,
                "Points as rows: shape (n, d).");
        cls.def_property_readonly("points", []( const Tree& t ) { return Eigen::MatrixXd(t.points().transpose()); });
    }
    else
    {
        cls.def(py::init([]( std::vector<Leaf> objects, const std::string& fit, double relative_padding,
                             bool precompute, double tau, double shape_regularization, int shape_iterations, int num_threads,
                             int leaf_size )
                {
                    return Tree(std::move(objects),
                                make_options(fit, relative_padding, precompute, tau, shape_regularization, shape_iterations,
                                             num_threads, leaf_size));
                }),
                "objects"_a, py::kw_only(), "fit"_a = "from_leaves", "relative_padding"_a = default_padding(),
                "precompute"_a = true, "tau"_a = 1.0, "shape_regularization"_a = 1e-6,
                "shape_iterations"_a = BuildOptions{}.shape_iterations, "num_threads"_a = 0,
                "leaf_size"_a = BuildOptions{}.leaf_size);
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
       .def("self_collision_pairs", []( const Tree& t, int num_threads ) { return t.self_collision_pairs(num_threads); },
            "num_threads"_a = 0, py::call_guard<py::gil_scoped_release>(),
            "Every intersecting pair (i, j), i < j, within the family (unspecified order).");

    // Distance queries with a raw point array, and the fallbacks for unsupported farthest pairs.
    cls.def("closest",
            []( const Tree& t, const Eigen::VectorXd& p, double tol, int maxit, bool polish, int nt )
            { return t.closest(p, make_distance_options(tol, maxit, polish, nt)); },
            "point"_a, ETPY_DISTANCE_KWARGS, py::call_guard<py::gil_scoped_release>())
       .def("closest_k",
            []( const Tree& t, const Eigen::VectorXd& p, int k, double tol, int maxit, bool polish, int nt )
            { return t.closest_k(p, k, make_distance_options(tol, maxit, polish, nt)); },
            "point"_a, "k"_a, ETPY_DISTANCE_KWARGS, py::call_guard<py::gil_scoped_release>())
       .def("farthest",
            []( const Tree& t, const Eigen::VectorXd& p, double tol, int maxit, bool polish, int nt )
            { return t.farthest(p, make_distance_options(tol, maxit, polish, nt)); },
            "point"_a, ETPY_DISTANCE_KWARGS, py::call_guard<py::gil_scoped_release>())
       .def("farthest_k",
            []( const Tree& t, const Eigen::VectorXd& p, int k, double tol, int maxit, bool polish, int nt )
            { return t.farthest_k(p, k, make_distance_options(tol, maxit, polish, nt)); },
            "point"_a, "k"_a, ETPY_DISTANCE_KWARGS, py::call_guard<py::gil_scoped_release>())
       .def("point_closest_batch",
            []( const Tree& t, const RowsXd& points, double tol, int maxit, bool polish, int nt )
            { return to_batch(t.point_closest_batch(cols_from_rows(points), make_distance_options(tol, maxit, polish, nt)), t.dim()); },
            "points"_a, ETPY_DISTANCE_KWARGS, py::call_guard<py::gil_scoped_release>(),
            "Closest objects for many points at once; points has shape (m, d).")
       .def("point_farthest_batch",
            []( const Tree& t, const RowsXd& points, double tol, int maxit, bool polish, int nt )
            { return to_batch(t.point_farthest_batch(cols_from_rows(points), make_distance_options(tol, maxit, polish, nt)), t.dim()); },
            "points"_a, ETPY_DISTANCE_KWARGS, py::call_guard<py::gil_scoped_release>(),
            "Farthest objects for many points at once; points has shape (m, d).")
       .def("_self_closest_pair",
            []( const Tree& t, double tol, int maxit, bool polish, int nt )
            { return self_closest_pair(t, make_distance_options(tol, maxit, polish, nt)); },
            ETPY_DISTANCE_KWARGS, py::call_guard<py::gil_scoped_release>());
    for ( const char* name : {"farthest", "farthest_batch"} )
    {
        cls.def(name, []( const py::object& t, const py::object& q, double, int, bool, int ) { unsupported_tree_farthest(t, q); },
                "query"_a, ETPY_DISTANCE_KWARGS);
    }
    cls.def("farthest_k", []( const py::object& t, const py::object& q, int, double, int, bool, int ) { unsupported_tree_farthest(t, q); },
            "query"_a, "k"_a, ETPY_DISTANCE_KWARGS);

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

// Adds _collision_pairs, _closest_pair and (where supported) _farthest_pair to
// the class of tree TA, one overload per (leaf, VB) tree; the module-level
// functions dispatch through them, so overload resolution only scans the 15
// candidates of the first argument's class. (A function template rather than
// nested generic lambdas: GCC 13 mis-evaluates `if constexpr` on an outer
// generic lambda's type alias inside an inner one.)
template <class LA, class VA, class VB>
void bind_pairs_from( py::class_<ObjectTree<LA, VA>>& cls )
{
    using TA = ObjectTree<LA, VA>;
    for_each_leaf([&]( auto tag_b )
    {
        using LB = decltype(tag_b);
        using TB = ObjectTree<LB, VB>;
        cls.def("_collision_pairs", []( const TA& a, const TB& b, int nt ) { return collision_pairs(a, b, nt); },
                "other"_a, "num_threads"_a = 0, py::call_guard<py::gil_scoped_release>());
        cls.def("_closest_pair",
                []( const TA& a, const TB& b, double tol, int maxit, bool polish, int nt )
                { return closest_pair(a, b, make_distance_options(tol, maxit, polish, nt)); },
                "other"_a, ETPY_DISTANCE_KWARGS, py::call_guard<py::gil_scoped_release>());
        if constexpr ( detail::is_farthest_pair<LA, LB>::value )
        {
            cls.def("_farthest_pair",
                    []( const TA& a, const TB& b, double tol, int maxit, bool polish, int nt )
                    { return farthest_pair(a, b, make_distance_options(tol, maxit, polish, nt)); },
                    "other"_a, ETPY_DISTANCE_KWARGS, py::call_guard<py::gil_scoped_release>());
        }
    });
}

template <class VA, class VB>
void bind_family_pairs( py::module_& )
{
    for_each_leaf([&]( auto tag_a )
    {
        using TA = ObjectTree<decltype(tag_a), VA>;
        auto cls = py::reinterpret_borrow<py::class_<TA>>(py::type::of<TA>());
        bind_pairs_from<decltype(tag_a), VA, VB>(cls);
    });
}

} // end namespace etpy
