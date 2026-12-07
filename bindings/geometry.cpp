// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree
// Python bindings: geometric types, the intersection table and helpers.

#include "common.hpp"

namespace etpy {

namespace {

template <class A, class B>
void def_intersects( py::module_& m )
{
    m.def("intersects", []( const A& a, const B& b, double tau ) { return intersects(a, b, tau); },
          "a"_a, "b"_a, "tau"_a = 1.0);
}

template <class A>
void def_intersects_with_all( py::module_& m )
{
    def_intersects<A, Point>(m);
    def_intersects<A, AABB>(m);
    def_intersects<A, Ball>(m);
    def_intersects<A, Ellipsoid>(m);
    def_intersects<A, Simplex>(m);
    if constexpr ( !std::is_same<A, Segment>::value && !std::is_same<A, Halfspace>::value )
    {
        def_intersects<A, Segment>(m);
        def_intersects<A, Halfspace>(m);
    }
}

} // end anonymous namespace

void bind_geometry( py::module_& m )
{
    py::class_<Point>(m, "Point", "A point in R^d.")
        .def(py::init<Eigen::VectorXd>(), "x"_a)
        .def_readonly("x", &Point::x)
        .def("__repr__", []( const Point& p ) { return "Point(dim=" + std::to_string(p.x.size()) + ")"; });

    py::class_<AABB>(m, "AABB", "Axis-aligned box {x : lo <= x <= hi}.")
        .def(py::init<Eigen::VectorXd, Eigen::VectorXd>(), "lo"_a, "hi"_a)
        .def_readonly("lo", &AABB::lo)
        .def_readonly("hi", &AABB::hi)
        .def("__repr__", []( const AABB& b ) { return "AABB(dim=" + std::to_string(b.lo.size()) + ")"; });

    py::class_<Ball>(m, "Ball", "Ball {x : ||x - center|| <= radius}.")
        .def(py::init<Eigen::VectorXd, double>(), "center"_a, "radius"_a)
        .def_readonly("center", &Ball::center)
        .def_readonly("radius", &Ball::radius)
        .def("__repr__", []( const Ball& b )
             { return "Ball(dim=" + std::to_string(b.center.size()) + ", radius=" + std::to_string(b.radius) + ")"; });

    py::class_<Ellipsoid>(m, "Ellipsoid", "Ellipsoid {x : (x - mu)^T Sigma^{-1} (x - mu) <= 1}.")
        .def(py::init<Eigen::VectorXd, Eigen::MatrixXd>(), "mu"_a, "Sigma"_a)
        .def_readonly("mu", &Ellipsoid::mu)
        .def_readonly("Sigma", &Ellipsoid::Sigma)
        .def("__repr__", []( const Ellipsoid& e ) { return "Ellipsoid(dim=" + std::to_string(e.mu.size()) + ")"; });

    py::class_<Simplex>(m, "Simplex", "Convex hull of K <= d+1 vertices.")
        .def(py::init([]( const RowsXd& vertices ) { return Simplex{cols_from_rows(vertices)}; }),
             "vertices"_a, "Vertices as rows: shape (K, d), K <= d + 1.")
        .def_property_readonly("vertices", []( const Simplex& s ) { return Eigen::MatrixXd(s.V.transpose()); })
        .def("__repr__", []( const Simplex& s )
             { return "Simplex(dim=" + std::to_string(s.V.rows()) + ", num_vertices=" + std::to_string(s.V.cols()) + ")"; });

    py::class_<Segment>(m, "Segment", "Line segment from a to b (query only).")
        .def(py::init<Eigen::VectorXd, Eigen::VectorXd>(), "a"_a, "b"_a)
        .def_readonly("a", &Segment::a)
        .def_readonly("b", &Segment::b);

    py::class_<Halfspace>(m, "Halfspace", "The set {x : normal . x <= offset} (query only).")
        .def(py::init<Eigen::VectorXd, double>(), "normal"_a, "offset"_a)
        .def_readonly("normal", &Halfspace::normal)
        .def_readonly("offset", &Halfspace::offset);

    m.def("bounding_box", []( const Point& o ) { return bounding_box(o); }, "obj"_a);
    m.def("bounding_box", []( const AABB& o ) { return bounding_box(o); }, "obj"_a);
    m.def("bounding_box", []( const Ball& o ) { return bounding_box(o); }, "obj"_a);
    m.def("bounding_box", []( const Ellipsoid& o, double tau ) { return bounding_box(o, tau); }, "obj"_a, "tau"_a = 1.0);
    m.def("bounding_box", []( const Simplex& o ) { return bounding_box(o); }, "obj"_a);
    m.def("bounding_box", []( const Segment& o ) { return bounding_box(o); }, "obj"_a);

    m.def("center", []( const Point& o ) { return center(o); }, "obj"_a);
    m.def("center", []( const AABB& o ) { return center(o); }, "obj"_a);
    m.def("center", []( const Ball& o ) { return center(o); }, "obj"_a);
    m.def("center", []( const Ellipsoid& o ) { return center(o); }, "obj"_a);
    m.def("center", []( const Simplex& o ) { return center(o); }, "obj"_a);

    m.def("scaled", []( const Ellipsoid& e, double tau ) { return scaled(e, tau); }, "ellipsoid"_a, "tau"_a,
          "The ellipsoid scaled about its center: Sigma <- tau^2 Sigma.");
    m.def("scaled", []( const Ball& b, double tau ) { return scaled(b, tau); }, "ball"_a, "tau"_a,
          "The ball scaled about its center: radius <- tau * radius.");

    def_intersects_with_all<Point>(m);
    def_intersects_with_all<AABB>(m);
    def_intersects_with_all<Ball>(m);
    def_intersects_with_all<Ellipsoid>(m);
    def_intersects_with_all<Simplex>(m);
    def_intersects_with_all<Segment>(m);
    def_intersects_with_all<Halfspace>(m);

    m.def("closest_point_in_simplex",
          []( const Eigen::VectorXd& p, const RowsXd& vertices )
          {
              ClosestPointResult r = closest_point_in_simplex(p, cols_from_rows(vertices));
              return py::make_tuple(r.point, r.distance_squared);
          },
          "point"_a, "vertices"_a,
          "Closest point in conv(vertices) (rows) to `point`; returns (point, dist_sq).");
    m.def("closest_point_in_simplex",
          []( const Eigen::VectorXd& p, const RowsXd& vertices, const Eigen::MatrixXd& M )
          {
              ClosestPointResult r = closest_point_in_simplex(p, cols_from_rows(vertices), M);
              return py::make_tuple(r.point, r.distance_squared);
          },
          "point"_a, "vertices"_a, "M"_a,
          "Closest point in the metric ||y||^2 = y^T M y; returns (point, dist_sq).");

    // Object lists from arrays (used by the from_* constructors of the tree classes)
    m.def("_boxes_from_rows", []( const RowsXd& lo, const RowsXd& hi )
          { return boxes_from_columns(cols_from_rows(lo), cols_from_rows(hi)); });
    m.def("_balls_from_rows", []( const RowsXd& centers, const Eigen::VectorXd& radii )
          { return balls_from_columns(cols_from_rows(centers), radii); });
    m.def("_ellipsoids_from_arrays", &ellipsoids_from_arrays);
    m.def("_simplices_from_mesh", []( const RowsXd& vertices, const RowsXi& cells )
          { return simplices_from_mesh(cols_from_rows(vertices), icols_from_rows(cells)); });
}

} // end namespace etpy
