// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree
// Python bindings: SimplexMesh, KDTree, geometric_sort and 2D visualization.

#include <cstring>

#include "common.hpp"

namespace etpy {

namespace {

py::array_t<unsigned char> image_to_numpy( const RenderedImage& im )
{
    py::array_t<unsigned char> arr({im.height, im.width, 3});
    std::memcpy(arr.mutable_data(), im.rgb.data(), im.rgb.size());
    return arr;
}

} // end anonymous namespace

void bind_misc( py::module_& m )
{
    // ------------------------------------------------------------------
    //  SimplexMesh
    // ------------------------------------------------------------------
    py::class_<SimplexMesh>(m, "SimplexMesh")
        .def(py::init([]( const RowsXd& vertices, const RowsXi& cells, int num_threads )
             { return SimplexMesh(cols_from_rows(vertices), icols_from_rows(cells), num_threads); }),
             "vertices"_a, "cells"_a, "num_threads"_a = 0,
             "Vertices as rows (nv, d); cells as rows of vertex indices (nc, d+1).")
        .def_property_readonly("num_vertices", &SimplexMesh::num_vertices)
        .def_property_readonly("num_cells", &SimplexMesh::num_cells)
        .def_property_readonly("num_boundary_faces", &SimplexMesh::num_boundary_faces)
        .def_property_readonly("dim", &SimplexMesh::dim)
        .def_property_readonly("vertices",
             []( const SimplexMesh& mesh ) { return Eigen::MatrixXd(mesh.vertices().transpose()); })
        .def_property_readonly("cells",
             []( const SimplexMesh& mesh ) { return Eigen::MatrixXi(mesh.cells().transpose()); })
        .def_property_readonly("boundary_faces",
             []( const SimplexMesh& mesh ) { return Eigen::MatrixXi(mesh.boundary_faces().transpose()); })
        .def_property_readonly("cell_tree",
             []( const SimplexMesh& mesh ) -> const ObjectTree<Simplex, AABB>& { return mesh.cell_tree(); },
             py::return_value_policy::reference_internal)
        .def_property_readonly("boundary_face_tree",
             []( const SimplexMesh& mesh ) -> const ObjectTree<Simplex, AABB>& { return mesh.boundary_face_tree(); },
             py::return_value_policy::reference_internal)
        .def("locate_points",
             []( const SimplexMesh& mesh, const RowsXd& points, int num_threads )
             {
                 std::pair<Eigen::VectorXi, Eigen::MatrixXd> res;
                 {
                     py::gil_scoped_release release; // GIL back before making Python objects
                     res = mesh.locate_points(cols_from_rows(points), num_threads);
                 }
                 return py::make_tuple(res.first, Eigen::MatrixXd(res.second.transpose()));
             },
             "points"_a, "num_threads"_a = 0,
             "Returns (cell_indices (m,), barycentric_coords (m, d+1)); index -1 = outside.")
        .def("point_is_in_mesh",
             []( const SimplexMesh& mesh, const RowsXd& points, int num_threads )
             {
                 auto flags = mesh.point_is_in_mesh(cols_from_rows(points), num_threads);
                 std::vector<bool> out(flags.size());
                 for ( int ii = 0; ii < flags.size(); ++ii ) { out[ii] = flags(ii); }
                 return out;
             },
             "points"_a, "num_threads"_a = 0, py::call_guard<py::gil_scoped_release>())
        .def("closest_points",
             []( const SimplexMesh& mesh, const RowsXd& points, int num_threads )
             { return Eigen::MatrixXd(mesh.closest_points(cols_from_rows(points), num_threads).transpose()); },
             "points"_a, "num_threads"_a = 0, py::call_guard<py::gil_scoped_release>())
        .def("eval_cg1",
             []( const SimplexMesh& mesh, const Eigen::VectorXd& f, const RowsXd& points,
                 bool reflect_exterior, int num_threads )
             {
                 Eigen::MatrixXd F = f.transpose(); // one function, one row
                 Eigen::MatrixXd vals = mesh.eval_cg1(F, cols_from_rows(points),
                                                      reflect_exterior, num_threads);
                 return Eigen::VectorXd(vals.row(0).transpose());
             },
             "vertex_values"_a, "points"_a, "reflect_exterior"_a = false, "num_threads"_a = 0,
             py::call_guard<py::gil_scoped_release>(),
             "Evaluate one CG1 function (values per vertex, shape (nv,)) at points (m, d).")
        .def("eval_cg1",
             []( const SimplexMesh& mesh, const RowsXd& F, const RowsXd& points,
                 bool reflect_exterior, int num_threads )
             {
                 Eigen::MatrixXd vals = mesh.eval_cg1(F, cols_from_rows(points),
                                                      reflect_exterior, num_threads);
                 return Eigen::MatrixXd(vals.transpose()); // (m, num_functions)
             },
             "vertex_values"_a, "points"_a, "reflect_exterior"_a = false, "num_threads"_a = 0,
             py::call_guard<py::gil_scoped_release>(),
             "Evaluate several functions ((nf, nv), one per row) at points; returns (m, nf).")
        .def("cells_intersecting",
             []( const SimplexMesh& mesh, const Ellipsoid& e ) { return mesh.cells_intersecting(e); },
             "ellipsoid"_a)
        .def("cell_ellipsoid_pairs",
             []( const SimplexMesh& mesh, const ObjectTree<Ellipsoid, AABB>& t ) { return mesh.cell_ellipsoid_pairs(t); },
             "ellipsoids"_a, py::call_guard<py::gil_scoped_release>())
        .def("cell_ellipsoid_pairs",
             []( const SimplexMesh& mesh, const ObjectTree<Ellipsoid, Ball>& t ) { return mesh.cell_ellipsoid_pairs(t); },
             "ellipsoids"_a, py::call_guard<py::gil_scoped_release>())
        .def("cell_ellipsoid_pairs",
             []( const SimplexMesh& mesh, const ObjectTree<Ellipsoid, Ellipsoid>& t ) { return mesh.cell_ellipsoid_pairs(t); },
             "ellipsoids"_a, py::call_guard<py::gil_scoped_release>())
        .def("cell_pairs", &SimplexMesh::cell_pairs, "other"_a,
             py::call_guard<py::gil_scoped_release>())
        .def("closest_point",
             []( const SimplexMesh& mesh, const Eigen::VectorXd& p )
             { return mesh.closest_point(p); }, "point"_a);

    // ------------------------------------------------------------------
    //  KDTree and geometric sort
    // ------------------------------------------------------------------
    py::class_<KDTree>(m, "KDTree")
        .def(py::init([]( const RowsXd& points, int block_size )
             {
                 KDTree t;
                 t.block_size = block_size;
                 t.build(cols_from_rows(points));
                 return t;
             }),
             "points"_a, "block_size"_a = 32, "Points as rows: shape (n, d).")
        .def("__len__", &KDTree::size)
        .def_property_readonly("size", &KDTree::size)
        .def_property_readonly("dim", &KDTree::dim)
        .def("query",
             []( const KDTree& t, const Eigen::VectorXd& point, int k )
             {
                 auto res = t.query(point, k, 1);
                 return py::make_tuple(Eigen::VectorXi(res.first.col(0)),
                                       Eigen::VectorXd(res.second.col(0)));
             },
             "point"_a, "k"_a,
             "k nearest neighbors of one point; returns (indices (k,), sq_distances (k,)).")
        .def("query",
             []( const KDTree& t, const RowsXd& points, int k, int num_threads )
             {
                 std::pair<Eigen::MatrixXi, Eigen::MatrixXd> res;
                 {
                     py::gil_scoped_release release; // GIL back before making Python objects
                     res = t.query(cols_from_rows(points), k, num_threads);
                 }
                 return py::make_tuple(Eigen::MatrixXi(res.first.transpose()),
                                       Eigen::MatrixXd(res.second.transpose()));
             },
             "points"_a, "k"_a, "num_threads"_a = 0,
             "Batched k-NN; points (m, d) -> (indices (m, k), sq_distances (m, k)).");

    m.def("geometric_sort",
          []( const RowsXd& points ) { return geometric_sort(cols_from_rows(points).eval()); },
          "points"_a, "Axis-alternating geometric ordering of points (rows).");

    // ------------------------------------------------------------------
    //  2D visualization
    // ------------------------------------------------------------------
    py::class_<Color>(m, "Color")
        .def(py::init<double, double, double, double>(), "r"_a, "g"_a, "b"_a, "a"_a = 1.0)
        .def_readwrite("r", &Color::r)
        .def_readwrite("g", &Color::g)
        .def_readwrite("b", &Color::b)
        .def_readwrite("a", &Color::a);

    py::class_<Style>(m, "Style")
        .def(py::init([]( const Color& stroke, double stroke_width, const Color& fill )
             { return Style{stroke, stroke_width, fill}; }),
             "stroke"_a = colors::black(), "stroke_width"_a = 1.3,
             "fill"_a = colors::transparent())
        .def_readwrite("stroke", &Style::stroke)
        .def_readwrite("stroke_width", &Style::stroke_width)
        .def_readwrite("fill", &Style::fill);

    m.def("palette_color", &palette_color, "index"_a);
    m.def("with_alpha", &with_alpha, "color"_a, "alpha"_a);
    m.def("colormap_viridis", &colormap_viridis, "t"_a);

    py::class_<DrawTreeOptions>(m, "DrawTreeOptions")
        .def(py::init<>())
        .def_readwrite("objects", &DrawTreeOptions::objects)
        .def_readwrite("leaf_volumes", &DrawTreeOptions::leaf_volumes)
        .def_readwrite("node_volumes", &DrawTreeOptions::node_volumes)
        .def_readwrite("node_boxes", &DrawTreeOptions::node_boxes)
        .def_readwrite("max_depth", &DrawTreeOptions::max_depth)
        .def_readwrite("color_nodes_by_depth", &DrawTreeOptions::color_nodes_by_depth)
        .def_readwrite("object_style", &DrawTreeOptions::object_style)
        .def_readwrite("leaf_volume_style", &DrawTreeOptions::leaf_volume_style)
        .def_readwrite("node_volume_style", &DrawTreeOptions::node_volume_style)
        .def_readwrite("node_box_style", &DrawTreeOptions::node_box_style);

    py::class_<DrawKDTreeOptions>(m, "DrawKDTreeOptions")
        .def(py::init<>())
        .def_readwrite("points", &DrawKDTreeOptions::points)
        .def_readwrite("splits", &DrawKDTreeOptions::splits)
        .def_readwrite("max_depth", &DrawKDTreeOptions::max_depth)
        .def_readwrite("marker_radius_px", &DrawKDTreeOptions::marker_radius_px)
        .def_readwrite("color_splits_by_depth", &DrawKDTreeOptions::color_splits_by_depth)
        .def_readwrite("point_style", &DrawKDTreeOptions::point_style)
        .def_readwrite("split_style", &DrawKDTreeOptions::split_style);

    py::class_<FieldOptions>(m, "FieldOptions")
        .def(py::init<>())
        .def_readwrite("vmin", &FieldOptions::vmin)
        .def_readwrite("vmax", &FieldOptions::vmax)
        .def_readwrite("wireframe", &FieldOptions::wireframe)
        .def_readwrite("wire_style", &FieldOptions::wire_style);

    py::class_<Plot2D>(m, "Figure")
        .def(py::init<>())
        .def("add", []( Plot2D& f, const Ellipsoid& e, const Style& s ) { f.add(e, s); },
             "ellipsoid"_a, "style"_a = Style{})
        .def("add", []( Plot2D& f, const AABB& b, const Style& s ) { f.add(b, s); },
             "box"_a, "style"_a = Style{})
        .def("add", []( Plot2D& f, const Point& p, const Style& s ) { f.add(p, s); },
             "point"_a, "style"_a = Style{})
        .def("add", []( Plot2D& f, const Ball& b, const Style& s ) { f.add(b, s); },
             "ball"_a, "style"_a = Style{})
        .def("add", []( Plot2D& f, const Simplex& sx, const Style& s ) { f.add(sx, s); },
             "simplex"_a, "style"_a = Style{})
        .def("add", []( Plot2D& f, const Segment& g, const Style& s ) { f.add(g, s); },
             "segment"_a, "style"_a = Style{})
        .def("add", []( Plot2D& f, const Halfspace& h, const Style& s ) { f.add(h, s); },
             "halfspace"_a, "style"_a = Style{})
        .def("add_marker", []( Plot2D& f, const Eigen::Vector2d& p, double r, const Style& s )
             { f.add_marker(p, r, s); }, "point"_a, "radius_px"_a = 3.0, "style"_a = Style{})
        .def("add_polyline", []( Plot2D& f, const RowsXd& pts, const Style& s, bool closed )
             { f.add_polyline(cols_from_rows(pts), s, closed); },
             "points"_a, "style"_a = Style{}, "closed"_a = false)
        .def("add_text", []( Plot2D& f, const Eigen::Vector2d& p, const std::string& text,
                             double size_px, const Color& c )
             { f.add_text(p, text, size_px, c); },
             "point"_a, "text"_a, "size_px"_a = 12.0, "color"_a = colors::black())
        .def("axes", &Plot2D::axes, "on"_a)
        .def("set_bounds", &Plot2D::set_bounds, "bounds"_a)
        .def("to_svg", &Plot2D::to_svg, "width_px"_a = 900)
        .def("save_svg", &Plot2D::save_svg, "path"_a, "width_px"_a = 900)
        .def("save_png", &Plot2D::save_png, "path"_a, "width_px"_a = 900)
        .def("render_rgb", []( const Plot2D& f, int w ) { return image_to_numpy(f.render_rgb(w)); },
             "width_px"_a = 900, "Rasterize to a (height, width, 3) uint8 array.")
        .def("_repr_svg_", []( const Plot2D& f ) { return f.to_svg(700); });

    m.def("draw_kdtree", &draw_kdtree, "figure"_a, "tree"_a, "options"_a = DrawKDTreeOptions{});
    m.def("draw_cg1_field", []( Plot2D& f, const SimplexMesh& mesh, const Eigen::VectorXd& v,
                                const FieldOptions& o )
          { draw_cg1_field(f, mesh, v, o); },
          "figure"_a, "mesh"_a, "vertex_values"_a, "options"_a = FieldOptions{});
}

} // end namespace etpy
