#pragma once
// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree

/// @file
/// @brief The basic geometric object types, their bounding boxes and centers.
///
/// All objects are solid (filled) and closed: boundary points count as
/// belonging to the object, and tangency counts as intersecting.
///
/// Leaf types (objects a tree can index): Point, AABB, Ball, Ellipsoid,
/// Simplex. Query-only types: Segment, Halfspace.

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

namespace ellipsoid_tree {

/// A point in R^d.
struct Point
{
    Eigen::VectorXd x; ///< Coordinates.
};

/// Axis-aligned box {x : lo <= x <= hi componentwise}.
struct AABB
{
    Eigen::VectorXd lo; ///< Lower corner (componentwise minimum).
    Eigen::VectorXd hi; ///< Upper corner (componentwise maximum).
};

/// Ball {x : ||x - center|| <= radius}.
struct Ball
{
    Eigen::VectorXd center; ///< Center point.
    double          radius; ///< Radius (>= 0).
};

/// Ellipsoid {x : (x - mu)^T Sigma^{-1} (x - mu) <= 1}.
///
/// Sigma must be symmetric positive definite. An Ellipsoid is the set
/// itself: it carries no separate scale. Functions that take an optional
/// `tau` treat it as the scaled set {x : (x - mu)^T Sigma^{-1} (x - mu) <= tau^2},
/// i.e. the ellipsoid returned by scaled(E, tau).
struct Ellipsoid
{
    Eigen::VectorXd mu;    ///< Center (mean).
    Eigen::MatrixXd Sigma; ///< Symmetric positive-definite shape (covariance) matrix.
};

/// Simplex conv(V.col(0), ..., V.col(K-1)): K vertices in R^dim, K <= dim+1.
///
/// K == dim+1 gives a full-dimensional simplex; smaller K gives a
/// lower-dimensional simplex (point, segment, triangle, ...) embedded in R^dim.
struct Simplex
{
    Eigen::MatrixXd V; ///< Vertices, shape (dim, K); columns are the vertices.
};

/// Line segment from a to b (query object only; not a tree leaf type).
struct Segment
{
    Eigen::VectorXd a; ///< Start point.
    Eigen::VectorXd b; ///< End point.
};

/// Halfspace {x : normal . x <= offset} (query object only; not a tree leaf type).
struct Halfspace
{
    Eigen::VectorXd normal; ///< Boundary normal (points out of the halfspace).
    double          offset; ///< Signed offset of the boundary along the normal.
};


// ------------------------------------------------------------------
//  Scaling about the center
// ------------------------------------------------------------------

/// The ellipsoid scaled by tau about its center: Sigma <- tau^2 Sigma.
inline Ellipsoid scaled( const Ellipsoid& E, double tau )
{
    return Ellipsoid{E.mu, (tau * tau) * E.Sigma};
}

/// The ball scaled by tau about its center: radius <- tau * radius.
inline Ball scaled( const Ball& B, double tau )
{
    return Ball{B.center, tau * B.radius};
}


// ------------------------------------------------------------------
//  Bounding boxes
// ------------------------------------------------------------------

/// Degenerate bounding box of a single point (lo == hi == point).
inline AABB bounding_box( const Eigen::Ref<const Eigen::VectorXd>& point )
{
    return AABB{point, point};
}

/// Degenerate bounding box of a single point (lo == hi == point).
inline AABB bounding_box( const Point& P )
{
    return AABB{P.x, P.x};
}

/// Bounding box of a box (the box itself).
inline AABB bounding_box( const AABB& B )
{
    return B;
}

/// Axis-aligned bounding box of a ball.
inline AABB bounding_box( const Ball& B )
{
    Eigen::VectorXd w = Eigen::VectorXd::Constant(B.center.size(), B.radius);
    return AABB{B.center - w, B.center + w};
}

/// Tight axis-aligned bounding box of an ellipsoid (scaled by tau):
/// half-width tau * sqrt(Sigma_kk) along axis k.
inline AABB bounding_box( const Ellipsoid& E, double tau = 1.0 )
{
    Eigen::VectorXd w = (E.Sigma.diagonal().array().sqrt() * tau).matrix();
    return AABB{E.mu - w, E.mu + w};
}

/// Axis-aligned bounding box of a simplex (componentwise min/max of its vertices).
inline AABB bounding_box( const Simplex& S )
{
    return AABB{S.V.rowwise().minCoeff(), S.V.rowwise().maxCoeff()};
}

/// Axis-aligned bounding box of a segment.
inline AABB bounding_box( const Segment& S )
{
    return AABB{S.a.cwiseMin(S.b), S.a.cwiseMax(S.b)};
}


// ------------------------------------------------------------------
//  Centers
// ------------------------------------------------------------------

/// Center of a point: the point itself.
inline Eigen::VectorXd center( const Point& P )     { return P.x; }
/// Center of a box: the midpoint of its corners.
inline Eigen::VectorXd center( const AABB& B )      { return 0.5 * (B.lo + B.hi); }
/// Center of a ball.
inline Eigen::VectorXd center( const Ball& B )      { return B.center; }
/// Center of an ellipsoid: mu.
inline Eigen::VectorXd center( const Ellipsoid& E ) { return E.mu; }
/// Center of a simplex: the centroid of its vertices.
inline Eigen::VectorXd center( const Simplex& S )   { return S.V.rowwise().mean(); }


// ------------------------------------------------------------------
//  Building object collections from arrays
// ------------------------------------------------------------------

/// Points from the columns of a (dim, n) matrix.
inline std::vector<Point> points_from_columns( const Eigen::Ref<const Eigen::MatrixXd>& X )
{
    std::vector<Point> out(X.cols());
    for ( int ii = 0; ii < X.cols(); ++ii )
    {
        out[ii] = Point{X.col(ii)};
    }
    return out;
}

/// Boxes from corner matrices lo, hi of shape (dim, n), one box per column.
inline std::vector<AABB> boxes_from_columns( const Eigen::Ref<const Eigen::MatrixXd>& lo,
                                             const Eigen::Ref<const Eigen::MatrixXd>& hi )
{
    if ( lo.rows() != hi.rows() || lo.cols() != hi.cols() )
    {
        throw std::invalid_argument("ellipsoid_tree::boxes_from_columns: lo and hi shapes differ");
    }
    std::vector<AABB> out(lo.cols());
    for ( int ii = 0; ii < lo.cols(); ++ii )
    {
        out[ii] = AABB{lo.col(ii), hi.col(ii)};
    }
    return out;
}

/// Balls from centers (dim, n) and radii (n); zero radii are allowed.
inline std::vector<Ball> balls_from_columns( const Eigen::Ref<const Eigen::MatrixXd>& centers,
                                             const Eigen::Ref<const Eigen::VectorXd>& radii )
{
    if ( centers.cols() != radii.size() )
    {
        throw std::invalid_argument("ellipsoid_tree::balls_from_columns: centers/radii count mismatch");
    }
    std::vector<Ball> out(centers.cols());
    for ( int ii = 0; ii < centers.cols(); ++ii )
    {
        out[ii] = Ball{centers.col(ii), radii(ii)};
    }
    return out;
}

/// Ellipsoids from centers (dim, n) and one shape matrix per center.
inline std::vector<Ellipsoid> ellipsoids_from_columns( const Eigen::Ref<const Eigen::MatrixXd>& mus,
                                                       const std::vector<Eigen::MatrixXd>& Sigmas )
{
    if ( static_cast<std::size_t>(mus.cols()) != Sigmas.size() )
    {
        throw std::invalid_argument("ellipsoid_tree::ellipsoids_from_columns: mus/Sigmas count mismatch");
    }
    std::vector<Ellipsoid> out(mus.cols());
    for ( int ii = 0; ii < mus.cols(); ++ii )
    {
        out[ii] = Ellipsoid{mus.col(ii), Sigmas[ii]};
    }
    return out;
}

/// One simplex per mesh cell: vertices (dim, num_vertices), cells (K, num_cells) of vertex indices.
inline std::vector<Simplex> simplices_from_mesh( const Eigen::Ref<const Eigen::MatrixXd>& vertices,
                                                 const Eigen::Ref<const Eigen::MatrixXi>& cells )
{
    if ( cells.size() > 0 && (cells.minCoeff() < 0 || cells.maxCoeff() >= vertices.cols()) )
    {
        throw std::invalid_argument("ellipsoid_tree::simplices_from_mesh: cell vertex index out of range");
    }
    std::vector<Simplex> out(cells.cols());
    for ( int cc = 0; cc < cells.cols(); ++cc )
    {
        Eigen::MatrixXd V(vertices.rows(), cells.rows());
        for ( int kk = 0; kk < cells.rows(); ++kk )
        {
            V.col(kk) = vertices.col(cells(kk, cc));
        }
        out[cc] = Simplex{std::move(V)};
    }
    return out;
}


// ------------------------------------------------------------------
//  Simplex affine coordinates
// ------------------------------------------------------------------

/// Affine (barycentric) coordinate operator of a simplex.
///
/// Returns (A, b) such that alpha = A x + b are the affine coordinates of x,
/// i.e. x = V alpha with sum(alpha) = 1 whenever x lies in the affine hull of
/// the vertices. For a lower-dimensional simplex the coordinates are those of
/// the orthogonal projection of x onto the affine hull.
inline std::pair<Eigen::MatrixXd, Eigen::VectorXd>
simplex_transform( const Eigen::Ref<const Eigen::MatrixXd>& V )
{
    const int dim = V.rows();
    const int K   = V.cols();
    if ( K < 1 )
    {
        throw std::invalid_argument("ellipsoid_tree::simplex_transform: simplex has no vertices");
    }

    Eigen::MatrixXd A(K, dim);
    Eigen::VectorXd b(K);

    if ( K == 1 )
    {
        A.setZero();
        b.setOnes();
    }
    else
    {
        Eigen::MatrixXd dV(dim, K - 1);
        for ( int jj = 1; jj < K; ++jj )
        {
            dV.col(jj - 1) = V.col(jj) - V.col(0);
        }
        // Pseudo-inverse of dV: reduced coordinates of x are A_reduced (x - v_0).
        Eigen::MatrixXd A_reduced =
            dV.colPivHouseholderQr().solve(Eigen::MatrixXd::Identity(dim, dim));

        A.bottomRows(K - 1) = A_reduced;
        A.row(0) = -Eigen::RowVectorXd::Ones(K - 1) * A_reduced;
        b.setZero();
        b(0) = 1.0;
        b -= A * V.col(0);
    }
    return std::make_pair(A, b);
}


// ------------------------------------------------------------------
//  Symmetric eigendecomposition (the canonical ellipsoid representation)
// ------------------------------------------------------------------

/// Eigendecomposition Sigma = Q diag(lambda) Q^T of a symmetric positive-definite matrix.
struct SymmetricEigen
{
    Eigen::MatrixXd Q;      ///< Orthonormal eigenvectors, one per column.
    Eigen::VectorXd lambda; ///< Eigenvalues, ascending, all positive.
};

/// Eigendecomposition of an ellipsoid's Sigma. Every ellipsoid computation in
/// the library (public intersects and tree precomputation alike) goes through
/// this one routine, so results agree bit for bit.
inline SymmetricEigen symmetric_eigen( const Eigen::Ref<const Eigen::MatrixXd>& Sigma )
{
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Sigma);
    if ( es.info() != Eigen::Success || Sigma.rows() == 0 || !(es.eigenvalues()(0) > 0.0) )
    {
        throw std::invalid_argument(
            "ellipsoid_tree::symmetric_eigen: Sigma is not symmetric positive definite");
    }
    return SymmetricEigen{es.eigenvectors(), es.eigenvalues()};
}

} // end namespace ellipsoid_tree
