// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree
//
// Shared declarations for the Python bindings, which are split across
// translation units (one per node family, one per pair of node families)
// so the many tree-type combinations compile in parallel.
//
// Array-layout convention at the Python boundary: POINTS ARE ROWS, matching
// numpy/scipy practice — point sets are (n, d), simplex vertices are (K, d),
// mesh cells are (num_cells, d+1), k-NN results are (num_queries, k).
// Internally ellipsoid_tree stores points as columns; the transpose happens
// here, once, at the boundary.

#pragma once

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "ellipsoid_tree/ellipsoid_tree.hpp"
#include "ellipsoid_tree/plot2d.hpp"

namespace py = pybind11;
using namespace pybind11::literals;

namespace etpy {

using namespace ellipsoid_tree;

using RowsXd = Eigen::Ref<const Eigen::MatrixXd>;
using RowsXi = Eigen::Ref<const Eigen::MatrixXi>;

inline Eigen::MatrixXd cols_from_rows( const RowsXd& rows ) { return rows.transpose(); }
inline Eigen::MatrixXi icols_from_rows( const RowsXi& rows ) { return rows.transpose(); }

inline std::vector<Ellipsoid> ellipsoids_from_arrays( const RowsXd& mus, const py::array_t<double>& Sigmas )
{
    const int n = static_cast<int>(mus.rows());
    const int d = static_cast<int>(mus.cols());
    if ( Sigmas.ndim() != 3 || Sigmas.shape(0) != n || Sigmas.shape(1) != d || Sigmas.shape(2) != d )
    {
        throw std::invalid_argument("Sigmas must have shape (n, d, d) matching mus (n, d)");
    }
    auto S = Sigmas.unchecked<3>();
    std::vector<Ellipsoid> out(n);
    for ( int ii = 0; ii < n; ++ii )
    {
        Eigen::MatrixXd Sig(d, d);
        for ( int rr = 0; rr < d; ++rr )
        {
            for ( int cc = 0; cc < d; ++cc )
            {
                Sig(rr, cc) = S(ii, rr, cc);
            }
        }
        out[ii] = Ellipsoid{mus.row(ii).transpose(), std::move(Sig)};
    }
    return out;
}

// Python-visible names.
template <class T> struct Name;
template <> struct Name<Point>     { static const char* get() { return "Point"; } };
template <> struct Name<AABB>      { static const char* get() { return "AABB"; } };
template <> struct Name<Ball>      { static const char* get() { return "Ball"; } };
template <> struct Name<Ellipsoid> { static const char* get() { return "Ellipsoid"; } };
template <> struct Name<Simplex>   { static const char* get() { return "Simplex"; } };

template <class Volume> struct FamilyName;
template <> struct FamilyName<AABB>      { static const char* get() { return "AABBTree"; } };
template <> struct FamilyName<Ball>      { static const char* get() { return "BallTree"; } };
template <> struct FamilyName<Ellipsoid> { static const char* get() { return "EllipsoidTree"; } };

// Name of the compiled class for a (leaf type, node family) combination, e.g. _EllipsoidTree_Simplex.
template <class Leaf, class Volume>
std::string concrete_name()
{
    return std::string("_") + FamilyName<Volume>::get() + "_" + Name<Leaf>::get();
}

inline BuildOptions make_options( const std::string& fit, double relative_padding, bool precompute,
                                  double tau, double shape_regularization, int shape_iterations,
                                  int num_threads, int leaf_size )
{
    BuildOptions opts;
    if ( fit == "from_leaves" )
    {
        opts.fit = FitMode::from_leaves;
    }
    else if ( fit == "from_children" )
    {
        opts.fit = FitMode::from_children;
    }
    else
    {
        throw std::invalid_argument("fit must be 'from_leaves' or 'from_children'");
    }
    opts.relative_padding     = relative_padding;
    opts.precompute           = precompute;
    opts.tau                  = tau;
    opts.shape_regularization = shape_regularization;
    opts.shape_iterations     = shape_iterations;
    opts.num_threads          = num_threads;
    opts.leaf_size            = leaf_size;
    return opts;
}

inline double default_padding() { return std::sqrt(std::numeric_limits<double>::epsilon()); }

inline DistanceOptions make_distance_options( double tolerance, int max_iterations, bool polish, int num_threads )
{
    DistanceOptions opts;
    opts.tolerance      = tolerance;
    opts.max_iterations = max_iterations;
    opts.polish         = polish;
    opts.num_threads    = num_threads;
    return opts;
}

// Keyword arguments of every distance routine, after the positional ones.
#define ETPY_DISTANCE_KWARGS py::kw_only(), "tolerance"_a = DistanceOptions{}.tolerance, \
    "max_iterations"_a = DistanceOptions{}.max_iterations, "polish"_a = true, "num_threads"_a = 0

// Batched distance results as arrays (points as rows).
struct DistanceBatch
{
    Eigen::VectorXi index;
    Eigen::VectorXd distance;
    Eigen::VectorXd bound;
    Eigen::MatrixXd query_point;
    Eigen::MatrixXd object_point;
};

inline DistanceBatch to_batch( const std::vector<ObjectDistance>& v, int d )
{
    const int n = static_cast<int>(v.size());
    DistanceBatch b;
    b.index.resize(n);
    b.distance.resize(n);
    b.bound.resize(n);
    b.query_point  = Eigen::MatrixXd::Constant(n, d, std::numeric_limits<double>::quiet_NaN());
    b.object_point = b.query_point;
    for ( int i = 0; i < n; ++i )
    {
        b.index(i)    = v[i].index;
        b.distance(i) = v[i].distance;
        b.bound(i)    = v[i].bound;
        if ( v[i].index >= 0 )
        {
            b.query_point.row(i)  = v[i].query_point.transpose();
            b.object_point.row(i) = v[i].object_point.transpose();
        }
    }
    return b;
}

// Calls fn(Leaf{}) for each leaf type.
template <class Fn>
void for_each_leaf( Fn&& fn )
{
    fn(Point{});
    fn(AABB{});
    fn(Ball{});
    fn(Ellipsoid{});
    fn(Simplex{});
}

void bind_geometry( py::module_& m );
void bind_misc( py::module_& m );
void bind_aabb_trees( py::module_& m );
void bind_ball_trees( py::module_& m );
void bind_ellipsoid_trees( py::module_& m );
void bind_pairs_aabb_aabb( py::module_& m );
void bind_pairs_aabb_ball( py::module_& m );
void bind_pairs_aabb_ellipsoid( py::module_& m );
void bind_pairs_ball_aabb( py::module_& m );
void bind_pairs_ball_ball( py::module_& m );
void bind_pairs_ball_ellipsoid( py::module_& m );
void bind_pairs_ellipsoid_aabb( py::module_& m );
void bind_pairs_ellipsoid_ball( py::module_& m );
void bind_pairs_ellipsoid_ellipsoid( py::module_& m );

} // end namespace etpy
