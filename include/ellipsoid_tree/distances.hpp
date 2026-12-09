// SPDX-License-Identifier: MIT
/// @file distances.hpp
/// @brief Closest and farthest distances between pairs of objects, with
/// witness points and certified bounds.
///
/// closest_points(a, b) returns the closest distance between two objects, a
/// pair of points realizing it, and a certified lower bound; farthest_points
/// the same for the farthest distance (with an upper bound). See
/// dev/DESIGN_distance_queries.md for the algorithms.
///
/// Closest distances are exactly 0 whenever intersects(a, b) is true, and
/// positive otherwise, so the two never disagree.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "ellipsoid_tree/geometry.hpp"
#include "ellipsoid_tree/intersections.hpp"
#include "ellipsoid_tree/bvh.hpp"
#include "ellipsoid_tree/detail/bounding_geometry.hpp"
#include "ellipsoid_tree/detail/query_order.hpp"

namespace ellipsoid_tree {

/// Options for every distance routine. They never change the result type.
struct DistanceOptions
{
    /// Iterative solves stop when the certified bracket on the distance is at
    /// most tolerance * (the scale of the two objects: their extents and the
    /// magnitudes of their coordinates).
    double tolerance      = 1e-12;
    int    max_iterations = 200;  ///< Iteration cap; the certified bracket is reported either way.
    bool   polish         = true; ///< Newton pass on the final witness pair (curved objects).
    int    num_threads    = 0;    ///< Batch tree queries only; 0 = all hardware threads.
    QueryOrder order      = QueryOrder::automatic; ///< Batch tree queries only: processing order (speed only).
};

/// Distance between two objects and a pair of points realizing it.
struct DistanceResult
{
    double          distance; ///< ||a_point - b_point||.
    double          bound;    ///< Certified bound on the true value: lower (closest) or upper (farthest).
    Eigen::VectorXd a_point;  ///< A point of the first object.
    Eigen::VectorXd b_point;  ///< A point of the second object.
};

/// Result of a closest or farthest query against a tree.
struct ObjectDistance
{
    int             index;        ///< The object in the tree; -1 if the tree is empty.
    double          distance;     ///< ||query_point - object_point||; +inf (closest) or -inf (farthest) if empty.
    double          bound;        ///< Certified bound: lower (closest) or upper (farthest).
    Eigen::VectorXd query_point;  ///< A point of the query.
    Eigen::VectorXd object_point; ///< A point of object(index).
};

/// Result of a closest or farthest pair query between two trees (or within one).
struct PairDistance
{
    int             index_a;  ///< Object of the first tree; -1 if a tree is empty (or has fewer than two objects, for self queries).
    int             index_b;  ///< Object of the second tree.
    double          distance; ///< ||point_a - point_b||.
    double          bound;    ///< Certified bound: lower (closest) or upper (farthest).
    Eigen::VectorXd point_a;  ///< A point of object index_a.
    Eigen::VectorXd point_b;  ///< A point of object index_b.
};

namespace detail {

// ---- support functions: argmax over the object of u . x ----

inline Eigen::VectorXd support_point( const SegmentRef& S, const Eigen::Ref<const Eigen::VectorXd>& u )
{
    return (u.dot(S.b) > u.dot(S.a)) ? Eigen::VectorXd(S.b) : Eigen::VectorXd(S.a);
}

template <class R>
inline double support_value( const R& r, const Eigen::Ref<const Eigen::VectorXd>& u )
{
    return u.dot(support_point(r, u));
}

// Allocation-free support values (max over the object of u . x); these are
// evaluated for every node a distance search touches.
inline double support_value( const PointRef& P, const Eigen::Ref<const Eigen::VectorXd>& u ) { return u.dot(P.x); }

inline double support_value( const AABBRef& B, const Eigen::Ref<const Eigen::VectorXd>& u )
{
    double acc = 0.0;
    for ( Eigen::Index k = 0; k < u.size(); ++k )
    {
        acc += (u(k) >= 0.0) ? u(k) * B.hi(k) : u(k) * B.lo(k);
    }
    return acc;
}

inline double support_value( const BallRef& B, const Eigen::Ref<const Eigen::VectorXd>& u )
{
    return u.dot(B.c) + B.r * u.norm();
}

inline double support_value( const EllipsoidRef& E, const Eigen::Ref<const Eigen::VectorXd>& u )
{
    double quad = 0.0;
    for ( Eigen::Index k = 0; k < E.lambda.size(); ++k )
    {
        const double t = E.Q.col(k).dot(u);
        quad += std::max(E.lambda(k), 0.0) * t * t;
    }
    return u.dot(E.mu) + std::sqrt(std::max(quad, 0.0));
}

inline double support_value( const SimplexRef& S, const Eigen::Ref<const Eigen::VectorXd>& u )
{
    double best = -std::numeric_limits<double>::infinity();
    for ( Eigen::Index j = 0; j < S.V.cols(); ++j )
    {
        best = std::max(best, S.V.col(j).dot(u));
    }
    return best;
}

inline double support_value( const SegmentRef& S, const Eigen::Ref<const Eigen::VectorXd>& u )
{
    return std::max(u.dot(S.a), u.dot(S.b));
}

// Support points written into caller storage (no allocation; used by GJK).
inline void support_into( const PointRef& P, const Eigen::Ref<const Eigen::VectorXd>&, Eigen::Ref<Eigen::VectorXd> out )
{
    out = P.x;
}

inline void support_into( const AABBRef& B, const Eigen::Ref<const Eigen::VectorXd>& u, Eigen::Ref<Eigen::VectorXd> out )
{
    for ( Eigen::Index k = 0; k < u.size(); ++k )
    {
        out(k) = (u(k) >= 0.0) ? B.hi(k) : B.lo(k);
    }
}

inline void support_into( const BallRef& B, const Eigen::Ref<const Eigen::VectorXd>& u, Eigen::Ref<Eigen::VectorXd> out )
{
    const double un = u.norm();
    out = B.c;
    if ( un > 0.0 )
    {
        out += (B.r / un) * u;
    }
}

// mu + Sigma u / sqrt(u^T Sigma u), Sigma = Q diag(lambda) Q^T.
inline void support_into( const EllipsoidRef& E, const Eigen::Ref<const Eigen::VectorXd>& u, Eigen::Ref<Eigen::VectorXd> out )
{
    const Eigen::Index d = u.size();
    double quad = 0.0;
    out = E.mu;
    // First pass: quad = sum_k lambda_k (q_k . u)^2.
    for ( Eigen::Index k = 0; k < d; ++k )
    {
        const double t = E.Q.col(k).dot(u);
        quad += std::max(E.lambda(k), 0.0) * t * t;
    }
    const double nn = std::sqrt(std::max(quad, 0.0));
    if ( !(nn > 0.0) )
    {
        return;
    }
    for ( Eigen::Index k = 0; k < d; ++k )
    {
        const double t = E.Q.col(k).dot(u);
        out += (std::max(E.lambda(k), 0.0) * t / nn) * E.Q.col(k);
    }
}

inline void support_into( const SimplexRef& S, const Eigen::Ref<const Eigen::VectorXd>& u, Eigen::Ref<Eigen::VectorXd> out )
{
    Eigen::Index best = 0;
    double       bv   = -std::numeric_limits<double>::infinity();
    for ( Eigen::Index j = 0; j < S.V.cols(); ++j )
    {
        const double v = S.V.col(j).dot(u);
        if ( v > bv )
        {
            bv = v;
            best = j;
        }
    }
    out = S.V.col(best);
}

inline void support_into( const SegmentRef& S, const Eigen::Ref<const Eigen::VectorXd>& u, Eigen::Ref<Eigen::VectorXd> out )
{
    out = (u.dot(S.b) > u.dot(S.a)) ? S.b : S.a;
}

inline Eigen::VectorXd ref_center( const SegmentRef& S ) { return 0.5 * (S.a + S.b); }
inline void ref_center_into( const SegmentRef& S, Eigen::Ref<Eigen::VectorXd> c ) { c = 0.5 * (S.a + S.b); }

inline void ref_box( const SegmentRef& S, Eigen::Ref<Eigen::VectorXd> lo, Eigen::Ref<Eigen::VectorXd> hi )
{
    lo = S.a.cwiseMin(S.b);
    hi = S.a.cwiseMax(S.b);
}

inline int ref_dim( const PointRef& r )     { return static_cast<int>(r.x.size()); }
inline int ref_dim( const AABBRef& r )      { return static_cast<int>(r.lo.size()); }
inline int ref_dim( const BallRef& r )      { return static_cast<int>(r.c.size()); }
inline int ref_dim( const EllipsoidRef& r ) { return static_cast<int>(r.mu.size()); }
inline int ref_dim( const SimplexRef& r )   { return static_cast<int>(r.V.rows()); }
inline int ref_dim( const SegmentRef& r )   { return static_cast<int>(r.a.size()); }
inline int ref_dim( const HalfspaceRef& r ) { return static_cast<int>(r.normal.size()); }

// Size of an object for relative tolerances: its extent plus the magnitude of its coordinates.
template <class R>
inline double ref_scale( const R& r )
{
    const int d = ref_dim(r);
    Eigen::VectorXd lo(d), hi(d);
    ref_box(r, lo, hi);
    return std::max(lo.cwiseAbs().maxCoeff(), hi.cwiseAbs().maxCoeff()) + (hi - lo).maxCoeff();
}
inline double ref_scale( const HalfspaceRef& H )
{
    const double nn = H.normal.norm();
    return (nn > 0.0) ? std::abs(H.offset) / nn : 0.0;
}

// Certified lower bound on the closest distance from the separating
// direction of a candidate pair: for unit u (from x in A toward y in B),
// d(A, B) >= min_B u.y - max_A u.x = -h_B(-u) - h_A(u).
template <class RA, class RB>
inline double separation_bound( const RA& A, const RB& B, const Eigen::Ref<const Eigen::VectorXd>& x,
                                const Eigen::Ref<const Eigen::VectorXd>& y )
{
    const Eigen::VectorXd diff = y - x;
    const double dn = diff.norm();
    if ( !(dn > 0.0) )
    {
        return 0.0;
    }
    const Eigen::VectorXd u = diff / dn;
    return std::max(0.0, -support_value(B, Eigen::VectorXd(-u)) - support_value(A, u));
}

// Does a pairwise intersection kernel exist for the pair?
template <class RA, class RB, class = void>
struct has_kernel : std::false_type {};
template <class RA, class RB>
struct has_kernel<RA, RB, std::void_t<decltype(kernel(std::declval<const RA&>(), std::declval<const RB&>()))>>
    : std::true_type {};

// ---- closest points: exact closed forms and one-dimensional solves ----
//
// Each returns (a, b) with a in the first object and b in the second.

struct PointPair
{
    Eigen::VectorXd a;
    Eigen::VectorXd b;
};

// ||a - b|| by a plain loop: no temporaries, and the same rounding whether or
// not the inputs are aligned (so fast paths and full results agree exactly).
inline double diff_norm( const Eigen::Ref<const Eigen::VectorXd>& a, const Eigen::Ref<const Eigen::VectorXd>& b )
{
    double acc = 0.0;
    for ( Eigen::Index k = 0; k < a.size(); ++k )
    {
        const double t = a(k) - b(k);
        acc += t * t;
    }
    return std::sqrt(acc);
}

inline PointPair exact_closest( const PointRef& P, const PointRef& Q ) { return {P.x, Q.x}; }

inline PointPair exact_closest( const PointRef& P, const AABBRef& B )
{
    return {P.x, P.x.cwiseMax(B.lo).cwiseMin(B.hi)};
}

inline PointPair exact_closest( const PointRef& P, const BallRef& B )
{
    const Eigen::VectorXd diff = P.x - B.c;
    const double dn = diff_norm(P.x, B.c); // plain loop: the ranking fast path repeats it exactly
    if ( dn <= B.r )
    {
        return {P.x, P.x};
    }
    return {P.x, B.c + (B.r / dn) * diff};
}

// Projection onto the ellipsoid: in its eigenbasis, z = Q^T (p - mu) and
// x_k = lambda_k z_k / (lambda_k + t), where t >= 0 is the root of the
// decreasing convex secular function F(t) = sum lambda_k z_k^2 / (lambda_k + t)^2 - 1.
// Newton from t = 0 approaches the root monotonically from the left;
// bisection on [0, sqrt(lambda_max) ||z||] safeguards it.
inline PointPair exact_closest( const PointRef& P, const EllipsoidRef& E )
{
    if ( kernel(P, E) )
    {
        return {P.x, P.x};
    }
    const Eigen::VectorXd z   = E.Q.transpose() * (P.x - E.mu);
    const Eigen::VectorXd lam = E.lambda.cwiseMax(0.0);
    auto F = [&]( double t, double& dF )
    {
        double f = -1.0;
        dF = 0.0;
        for ( int k = 0; k < z.size(); ++k )
        {
            const double den = lam(k) + t;
            if ( den > 0.0 )
            {
                const double q = lam(k) * z(k) * z(k) / (den * den);
                f  += q;
                dF -= 2.0 * q / den;
            }
        }
        return f;
    };
    double lo = 0.0;
    double hi = std::sqrt(lam.maxCoeff()) * z.norm();
    double t  = 0.0;
    for ( int it = 0; it < 200; ++it )
    {
        double dF = 0.0;
        const double f = F(t, dF);
        if ( f > 0.0 )
        {
            lo = t;
        }
        else
        {
            hi = t;
        }
        if ( f == 0.0 || !(hi > lo) )
        {
            break;
        }
        double tn = (dF < 0.0) ? t - f / dF : 0.5 * (lo + hi);
        if ( !(tn > lo && tn < hi) )
        {
            tn = 0.5 * (lo + hi);
        }
        if ( tn == t )
        {
            break;
        }
        t = tn;
    }
    Eigen::VectorXd w(z.size());
    for ( int k = 0; k < z.size(); ++k )
    {
        const double den = lam(k) + t;
        w(k) = (den > 0.0) ? lam(k) * z(k) / den : 0.0;
    }
    return {P.x, E.mu + E.Q * w};
}

inline PointPair exact_closest( const PointRef& P, const SimplexRef& S )
{
    if ( kernel(P, S) )
    {
        return {P.x, P.x};
    }
    return {P.x, closest_point_in_simplex(P.x, S.V).point};
}

inline PointPair exact_closest( const PointRef& P, const SegmentRef& S )
{
    const Eigen::VectorXd u = S.b - S.a;
    const double uu = u.squaredNorm();
    const double t  = (uu > 0.0) ? std::min(1.0, std::max(0.0, u.dot(P.x - S.a) / uu)) : 0.0;
    return {P.x, S.a + t * u};
}

inline PointPair exact_closest( const AABBRef& A, const AABBRef& B )
{
    const int d = static_cast<int>(A.lo.size());
    Eigen::VectorXd x(d), y(d);
    for ( int k = 0; k < d; ++k )
    {
        if ( A.hi(k) < B.lo(k) )
        {
            x(k) = A.hi(k);
            y(k) = B.lo(k);
        }
        else if ( B.hi(k) < A.lo(k) )
        {
            x(k) = A.lo(k);
            y(k) = B.hi(k);
        }
        else
        {
            x(k) = std::max(A.lo(k), B.lo(k)); // any point of the overlap
            y(k) = x(k);
        }
    }
    return {x, y};
}

// Halfspace {n . x <= offset} against anything: the point of the object
// lowest along n, and its projection onto the boundary.
template <class R>
inline PointPair exact_closest( const HalfspaceRef& H, const R& r )
{
    const double nn = H.normal.norm();
    const Eigen::VectorXd n = H.normal / nn;
    const Eigen::VectorXd y = support_point(r, Eigen::VectorXd(-n));
    const double s = n.dot(y) - H.offset / nn;
    if ( s <= 0.0 )
    {
        return {y, y};
    }
    return {y - s * n, y};
}

// ---- GJK on the Minkowski difference A - B ----
//
// The state is a set of at most d + 1 points w_i = a_i - b_i of A - B with
// convex weights; the iterate v = sum lambda_i w_i is the minimum-norm point
// of their hull, kept by Wolfe's minor cycles (affine minimizer, then a step
// back into the hull dropping a point whenever a weight would go negative).
// Each step adds the support point of A - B in direction -v. The certified
// lower bound is n . s for n = v / ||v|| and s that support point.
struct GJKResult
{
    Eigen::VectorXd x;      // in A
    Eigen::VectorXd y;      // in B
    double          upper;  // ||x - y||
    double          lower;  // certified lower bound
    std::vector<Eigen::VectorXd> pa, pb; // the final simplex, for the polish pass
    std::vector<double> lambda;
};

// Affine minimizer: argmin ||sum alpha_i w_i|| over sum alpha_i = 1, for the
// first k columns of W, written into alpha(0..k-1). Solves the normal
// equations of the edge form by an in-place Cholesky in caller workspace;
// a nearly singular Gram matrix falls back to a complete orthogonal
// decomposition (rare: GJK keeps its simplex affinely independent).
inline void affine_minimizer( const Eigen::MatrixXd& W, int k, Eigen::Ref<Eigen::VectorXd> alpha,
                              Eigen::MatrixXd& G, Eigen::VectorXd& rhs )
{
    if ( k == 1 )
    {
        alpha(0) = 1.0;
        return;
    }
    const int m = k - 1;
    double gmax = 0.0;
    for ( int i = 0; i < m; ++i )
    {
        const auto ei = W.col(i + 1) - W.col(0);
        rhs(i) = -ei.dot(W.col(0));
        for ( int j = 0; j <= i; ++j )
        {
            G(i, j) = ei.dot(W.col(j + 1) - W.col(0));
        }
        gmax = std::max(gmax, G(i, i));
    }
    bool ok = gmax > 0.0;
    for ( int j = 0; j < m && ok; ++j )
    {
        double v = G(j, j);
        for ( int q = 0; q < j; ++q )
        {
            v -= G(j, q) * G(j, q);
        }
        if ( !(v > 1e-10 * gmax) )
        {
            ok = false;
            break;
        }
        v = std::sqrt(v);
        G(j, j) = v;
        for ( int i = j + 1; i < m; ++i )
        {
            double w = G(i, j);
            for ( int q = 0; q < j; ++q )
            {
                w -= G(i, q) * G(j, q);
            }
            G(i, j) = w / v;
        }
    }
    if ( ok )
    {
        for ( int i = 0; i < m; ++i ) // forward: L y = rhs
        {
            double w = rhs(i);
            for ( int q = 0; q < i; ++q )
            {
                w -= G(i, q) * rhs(q);
            }
            rhs(i) = w / G(i, i);
        }
        for ( int i = m - 1; i >= 0; --i ) // backward: L^T beta = y
        {
            double w = rhs(i);
            for ( int q = i + 1; q < m; ++q )
            {
                w -= G(q, i) * rhs(q);
            }
            rhs(i) = w / G(i, i);
        }
    }
    else
    {
        Eigen::MatrixXd D(W.rows(), m);
        for ( int i = 0; i < m; ++i )
        {
            D.col(i) = W.col(i + 1) - W.col(0);
        }
        rhs.head(m) = D.completeOrthogonalDecomposition().solve(-W.col(0));
    }
    double sum = 0.0;
    for ( int i = 0; i < m; ++i )
    {
        alpha(i + 1) = rhs(i);
        sum += rhs(i);
    }
    alpha(0) = 1.0 - sum;
}

// GJK on the Minkowski difference A - B, with Wolfe's minor cycles for the
// simplex step. Simplex storage is allocated once per call (columns of
// fixed-capacity matrices) and updated in place. Stops once the certified
// lower bound exceeds stop_above (the caller then only needs to know that).
template <class RA, class RB>
inline GJKResult gjk_closest( const RA& A, const RB& B, double tol_abs, int max_iterations,
                              double stop_above = std::numeric_limits<double>::infinity() )
{
    const int d   = ref_dim(A);
    const int cap = d + 2;
    Eigen::MatrixXd PA(d, cap), PB(d, cap), W(d, cap), PA2(d, cap), PB2(d, cap), W2(d, cap);
    Eigen::VectorXd lam(cap), lam2(cap), alpha(cap), rhs(cap);
    Eigen::MatrixXd G(cap, cap);
    Eigen::VectorXd dir(d), v(d), nrm(d), a(d), b(d), s(d), v2(d);
    int m = 1;

    ref_center_into(B, dir);
    ref_center_into(A, a);
    dir -= a;
    if ( !(dir.norm() > 0.0) )
    {
        dir = Eigen::VectorXd::Unit(d, 0);
    }
    support_into(A, dir, PA.col(0));
    dir = -dir;
    support_into(B, dir, PB.col(0));
    W.col(0) = PA.col(0) - PB.col(0);
    lam(0) = 1.0;
    v = W.col(0);
    double lower = 0.0;

    for ( int it = 0; it < max_iterations; ++it )
    {
        const double vn = v.norm();
        if ( vn <= tol_abs )
        {
            break; // the objects touch (to tolerance)
        }
        nrm = -v / vn;
        support_into(A, nrm, a);
        nrm = -nrm;
        support_into(B, nrm, b);
        s = a - b;
        lower = std::max(lower, nrm.dot(s));
        if ( vn - lower <= tol_abs || lower > stop_above )
        {
            break;
        }
        bool duplicate = false;
        for ( int i = 0; i < m; ++i )
        {
            duplicate = duplicate || (W.col(i) == s);
        }
        if ( duplicate )
        {
            break;
        }

        // Add s with weight 0, then minor cycles.
        int m2 = m + 1;
        PA2.leftCols(m) = PA.leftCols(m);
        PB2.leftCols(m) = PB.leftCols(m);
        W2.leftCols(m)  = W.leftCols(m);
        lam2.head(m)    = lam.head(m);
        PA2.col(m) = a;
        PB2.col(m) = b;
        W2.col(m)  = s;
        lam2(m)    = 0.0;
        for ( int minor = 0; minor < 2 * (d + 3); ++minor )
        {
            affine_minimizer(W2, m2, alpha, G, rhs);
            if ( (alpha.head(m2).array() > 0.0).all() )
            {
                lam2.head(m2) = alpha.head(m2);
                break;
            }
            double theta = 1.0;
            int    drop  = -1;
            for ( int i = 0; i < m2; ++i )
            {
                if ( alpha(i) <= 0.0 )
                {
                    const double den = lam2(i) - alpha(i);
                    const double th  = (den > 0.0) ? lam2(i) / den : 0.0;
                    if ( drop < 0 || th < theta )
                    {
                        theta = th;
                        drop  = i;
                    }
                }
            }
            for ( int i = 0; i < m2; ++i )
            {
                lam2(i) += theta * (alpha(i) - lam2(i));
            }
            lam2(drop) = 0.0;
            int keep = 0;
            double sum = 0.0;
            for ( int i = 0; i < m2; ++i )
            {
                if ( lam2(i) > 0.0 )
                {
                    if ( keep != i )
                    {
                        PA2.col(keep) = PA2.col(i);
                        PB2.col(keep) = PB2.col(i);
                        W2.col(keep)  = W2.col(i);
                    }
                    lam2(keep) = lam2(i);
                    sum += lam2(keep);
                    ++keep;
                }
            }
            m2 = keep;
            lam2.head(m2) /= sum;
        }
        v2.setZero();
        for ( int i = 0; i < m2; ++i )
        {
            v2 += lam2(i) * W2.col(i);
        }
        if ( !(v2.norm() < vn) )
        {
            break; // no progress: converged to rounding
        }
        PA.leftCols(m2) = PA2.leftCols(m2);
        PB.leftCols(m2) = PB2.leftCols(m2);
        W.leftCols(m2)  = W2.leftCols(m2);
        lam.head(m2)    = lam2.head(m2);
        m = m2;
        v = v2;
    }

    GJKResult out;
    out.x = Eigen::VectorXd::Zero(d);
    out.y = Eigen::VectorXd::Zero(d);
    out.pa.reserve(m);
    out.pb.reserve(m);
    out.lambda.reserve(m);
    for ( int i = 0; i < m; ++i )
    {
        out.x += lam(i) * PA.col(i);
        out.y += lam(i) * PB.col(i);
        out.pa.emplace_back(PA.col(i));
        out.pb.emplace_back(PB.col(i));
        out.lambda.push_back(lam(i));
    }
    out.upper = (out.x - out.y).norm();
    out.lower = std::min(lower, out.upper);
    return out;
}

// ---- Newton polish of a GJK pair ----
//
// Near the optimum the distance is flat along the contact, so GJK's points
// are accurate only to about sqrt(tolerance * curvature radius) when an
// ellipsoid is involved. The polish solves the KKT conditions of the reduced
// problem by Newton's method: each side is either an ellipsoid boundary,
// x = c + L u with ||u|| = 1 (L = Q diag(sqrt(lambda))), or the affine hull of
// the polytope face GJK ended on, x = x0 + B t with B orthonormal. With
// r = x_A - x_B, the equations are
//     M_A^T r + mu_A u_A = 0,   -M_B^T r + mu_B u_B = 0   (mu = 0 for flat sides),
//     (||u||^2 - 1) / 2 = 0 for each ellipsoid side,
// free of Sigma^{-1}, so thin ellipsoids stay well conditioned. Ellipsoid
// sides start at the support point along the GJK separating direction. The
// result is kept only if it lies in both objects and does not leave the GJK
// bracket.
struct PolishSide
{
    Eigen::VectorXd p;      // x = p + M z
    Eigen::MatrixXd M;
    Eigen::VectorXd z;
    bool            sphere; // ||z|| = 1, with a multiplier
};

// toward: unit direction from this side toward the other.
inline PolishSide polish_side( const EllipsoidRef& E, const std::vector<Eigen::VectorXd>&, const std::vector<double>&,
                               const Eigen::VectorXd&, const Eigen::VectorXd& toward )
{
    PolishSide s;
    s.p = E.mu;
    s.M = E.Q * E.lambda.cwiseMax(0.0).cwiseSqrt().asDiagonal();
    Eigen::VectorXd z = s.M.transpose() * toward;
    const double zn = z.norm();
    s.z = (zn > 0.0) ? Eigen::VectorXd(z / zn) : Eigen::VectorXd::Unit(z.size(), 0);
    s.sphere = true;
    return s;
}

template <class R>
inline PolishSide polish_side( const R&, const std::vector<Eigen::VectorXd>& pts, const std::vector<double>& lam,
                               const Eigen::VectorXd& x, const Eigen::VectorXd& )
{
    std::vector<Eigen::VectorXd> act;
    for ( std::size_t i = 0; i < pts.size(); ++i )
    {
        bool dup = false;
        for ( const Eigen::VectorXd& q : act )
        {
            dup = dup || (q == pts[i]);
        }
        if ( lam[i] > 0.0 && !dup )
        {
            act.push_back(pts[i]);
        }
    }
    PolishSide s;
    s.p = act.empty() ? x : act[0];
    s.sphere = false;
    const int d = static_cast<int>(x.size());
    if ( act.size() <= 1 )
    {
        s.M.resize(d, 0);
        s.z.resize(0);
        return s;
    }
    Eigen::MatrixXd D(d, static_cast<int>(act.size()) - 1);
    for ( std::size_t i = 1; i < act.size(); ++i )
    {
        D.col(static_cast<int>(i) - 1) = act[i] - act[0];
    }
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(D);
    qr.setThreshold(1e-10);
    const int rank = static_cast<int>(qr.rank());
    Eigen::MatrixXd Qfull = qr.householderQ();
    s.M = Qfull.leftCols(rank);
    s.z = s.M.transpose() * (x - s.p);
    return s;
}

template <class RA, class RB>
inline bool polish_closest( const RA& A, const RB& B, GJKResult& g, double scale )
{
    const double dist0 = g.upper;
    if ( !(dist0 > 0.0) )
    {
        return false;
    }
    const Eigen::VectorXd n = (g.y - g.x) / dist0; // from A toward B
    PolishSide sa = polish_side(A, g.pa, g.lambda, g.x, n);
    PolishSide sb = polish_side(B, g.pb, g.lambda, g.y, Eigen::VectorXd(-n));
    const int ka = static_cast<int>(sa.z.size());
    const int kb = static_cast<int>(sb.z.size());
    const int na = ka + (sa.sphere ? 1 : 0);
    const int N  = na + kb + (sb.sphere ? 1 : 0);
    Eigen::VectorXd xa = sa.p + sa.M * sa.z;
    Eigen::VectorXd xb = sb.p + sb.M * sb.z;
    Eigen::VectorXd r  = xa - xb;
    double mua = sa.sphere ? -sa.z.dot(sa.M.transpose() * r) : 0.0;
    double mub = sb.sphere ? sb.z.dot(sb.M.transpose() * r) : 0.0;

    auto residual = [&]( Eigen::VectorXd& F )
    {
        F.resize(N);
        F.head(ka) = sa.M.transpose() * r + (sa.sphere ? Eigen::VectorXd(mua * sa.z) : Eigen::VectorXd::Zero(ka));
        if ( sa.sphere )
        {
            F(ka) = 0.5 * (sa.z.squaredNorm() - 1.0);
        }
        F.segment(na, kb) = -sb.M.transpose() * r + (sb.sphere ? Eigen::VectorXd(mub * sb.z) : Eigen::VectorXd::Zero(kb));
        if ( sb.sphere )
        {
            F(na + kb) = 0.5 * (sb.z.squaredNorm() - 1.0);
        }
    };
    Eigen::VectorXd F;
    for ( int it = 0; it < 30; ++it )
    {
        residual(F);
        Eigen::MatrixXd J = Eigen::MatrixXd::Zero(N, N);
        J.block(0, 0, ka, ka) = sa.M.transpose() * sa.M;
        J.block(0, na, ka, kb) = -sa.M.transpose() * sb.M;
        J.block(na, 0, kb, ka) = -sb.M.transpose() * sa.M;
        J.block(na, na, kb, kb) = sb.M.transpose() * sb.M;
        if ( sa.sphere )
        {
            J.block(0, 0, ka, ka).diagonal().array() += mua;
            J.block(0, ka, ka, 1) = sa.z;
            J.block(ka, 0, 1, ka) = sa.z.transpose();
        }
        if ( sb.sphere )
        {
            J.block(na, na, kb, kb).diagonal().array() += mub;
            J.block(na, na + kb, kb, 1) = sb.z;
            J.block(na + kb, na, 1, kb) = sb.z.transpose();
        }
        const Eigen::VectorXd step = J.fullPivLu().solve(-F);
        if ( !step.allFinite() )
        {
            return false;
        }
        sa.z += step.head(ka);
        if ( sa.sphere )
        {
            mua += step(ka);
        }
        sb.z += step.segment(na, kb);
        if ( sb.sphere )
        {
            mub += step(na + kb);
        }
        if ( sa.sphere )
        {
            sa.z.normalize();
        }
        if ( sb.sphere )
        {
            sb.z.normalize();
        }
        xa = sa.p + sa.M * sa.z;
        xb = sb.p + sb.M * sb.z;
        r  = xa - xb;
        if ( step.norm() <= 1e-15 * (1.0 + sa.z.norm() + sb.z.norm()) )
        {
            break;
        }
    }
    if ( (sa.sphere && !(mua > 0.0)) || (sb.sphere && !(mub > 0.0)) )
    {
        return false;
    }
    const double dist = r.norm();
    const double slack = 1e-13 * scale;
    if ( !(dist <= dist0 + slack) || !(dist >= g.lower - slack) )
    {
        return false;
    }
    // Both points must lie in their objects (ellipsoid sides do by construction).
    auto inside = [&]( const auto& R, const Eigen::VectorXd& x, bool on_sphere )
    {
        if ( on_sphere )
        {
            return true;
        }
        const PointPair pp = exact_closest(PointRef{x}, R);
        return (pp.a - pp.b).norm() <= 1e-12 * scale;
    };
    if ( !inside(A, xa, sa.sphere) || !inside(B, xb, sb.sphere) )
    {
        return false;
    }
    g.x     = xa;
    g.y     = xb;
    g.upper = dist;
    g.lower = std::min(dist, std::max(g.lower, separation_bound(A, B, xa, xb)));
    return true;
}

template <class R> struct is_ellipsoid_ref : std::false_type {};
template <> struct is_ellipsoid_ref<EllipsoidRef> : std::true_type {};

// Which pairs have an exact closed form (in this order)?
template <class RA, class RB, class = void>
struct has_exact_closest : std::false_type {};
template <class RA, class RB>
struct has_exact_closest<RA, RB, std::void_t<decltype(exact_closest(std::declval<const RA&>(), std::declval<const RB&>()))>>
    : std::true_type {};

template <class R> struct is_ball_ref : std::false_type {};
template <> struct is_ball_ref<BallRef> : std::true_type {};
template <class R> struct is_halfspace_ref : std::false_type {};
template <> struct is_halfspace_ref<HalfspaceRef> : std::true_type {};

template <class RA, class RB>
inline DistanceResult closest_unpolished( const RA& A, const RB& B, const DistanceOptions& opts, bool& exact,
                                          double stop_above = std::numeric_limits<double>::infinity() );

// A ball is its center grown by r: closest points from the center, then step in by r.
template <class RB>
inline DistanceResult closest_from_ball( const BallRef& Bl, const RB& B, const DistanceOptions& opts, bool& exact,
                                         double stop_above = std::numeric_limits<double>::infinity() )
{
    const PointRef c{Bl.c};
    DistanceResult r = closest_unpolished(c, B, opts, exact, stop_above + Bl.r);
    if ( !std::isfinite(r.distance) )
    {
        return r; // stopped: farther than stop_above
    }
    if ( r.distance <= Bl.r )
    {
        r.a_point  = r.b_point; // a point of B within the ball
        r.distance = 0.0;
        r.bound    = 0.0;
        return r;
    }
    r.a_point  = Bl.c + (Bl.r / r.distance) * (r.b_point - Bl.c);
    r.bound    = std::max(0.0, r.bound - Bl.r);
    r.distance = (r.b_point - r.a_point).norm();
    return r;
}

//
// stop_above: the caller only needs distances up to this value; an iterative
// solve that proves the distance is larger may stop and return +infinity.
template <class RA, class RB>
inline DistanceResult closest_unpolished( const RA& A, const RB& B, const DistanceOptions& opts, bool& exact,
                                          double stop_above )
{
    exact = true;
    auto from_pair = [&]( PointPair pp )
    {
        DistanceResult r;
        r.distance = diff_norm(pp.a, pp.b);
        r.bound    = r.distance;
        r.a_point  = std::move(pp.a);
        r.b_point  = std::move(pp.b);
        return r;
    };
    if constexpr ( has_exact_closest<RA, RB>::value )
    {
        return from_pair(exact_closest(A, B));
    }
    else if constexpr ( has_exact_closest<RB, RA>::value )
    {
        PointPair pp = exact_closest(B, A);
        std::swap(pp.a, pp.b);
        return from_pair(std::move(pp));
    }
    else if constexpr ( is_ball_ref<RA>::value )
    {
        return closest_from_ball(A, B, opts, exact, stop_above);
    }
    else if constexpr ( is_ball_ref<RB>::value )
    {
        DistanceResult r = closest_from_ball(B, A, opts, exact, stop_above);
        std::swap(r.a_point, r.b_point);
        return r;
    }
    else
    {
        exact = false;
        const double scale = std::max(ref_scale(A), ref_scale(B));
        GJKResult g = gjk_closest(A, B, opts.tolerance * scale, opts.max_iterations, stop_above);
        if ( g.lower > stop_above )
        {
            return DistanceResult{std::numeric_limits<double>::infinity(), g.lower, g.x, g.y};
        }
        if constexpr ( is_ellipsoid_ref<RA>::value || is_ellipsoid_ref<RB>::value )
        {
            if ( opts.polish )
            {
                polish_closest(A, B, g, scale);
            }
        }
        return DistanceResult{g.upper, g.lower, g.x, g.y};
    }
}

// Closest distance and points between two views (see closest_points).
template <class RA, class RB>
inline DistanceResult closest( const RA& A, const RB& B, const DistanceOptions& opts = DistanceOptions() )
{
    bool exact = true;
    DistanceResult r = closest_unpolished(A, B, opts, exact);

    // Agree exactly with the intersection kernels.
    bool meet = r.distance == 0.0;
    if constexpr ( has_kernel<RA, RB>::value )
    {
        meet = kernel(A, B);
    }
    if ( meet )
    {
        r.distance = 0.0;
        r.bound    = 0.0;
        return r;
    }
    if ( !(r.distance > 0.0) )
    {
        r.distance = std::numeric_limits<double>::denorm_min(); // disjoint by the exact kernel
    }
    if constexpr ( !is_halfspace_ref<RA>::value && !is_halfspace_ref<RB>::value )
    {
        r.bound = std::min(r.distance, std::max(r.bound, separation_bound(A, B, r.a_point, r.b_point)));
    }
    r.bound = std::min(r.bound, r.distance);
    (void)exact;
    return r;
}

// Closest distance used to rank leaves in tree searches: the same value as
// closest(A, B, raw).distance with raw.polish == false, computed more cheaply.
// The intersection kernel runs first, so objects that meet cost one kernel
// call (closest() runs the same kernel after its solve to agree with it).
// The witness points are not formed; searches recompute them for winners.
// cap: the caller's threshold. An iterative solve that proves the distance
// exceeds it stops early and returns +infinity, which never ranks.
template <class RA, class RB>
inline double rank_closest( const RA& A, const RB& B, const DistanceOptions& raw,
                            double cap = std::numeric_limits<double>::infinity() )
{
    // Allocation-free closed forms with the same arithmetic as closest().
    if constexpr ( std::is_same<RA, PointRef>::value && std::is_same<RB, PointRef>::value )
    {
        return diff_norm(A.x, B.x);
    }
    else if constexpr ( std::is_same<RA, PointRef>::value && std::is_same<RB, AABBRef>::value )
    {
        double acc = 0.0;
        for ( Eigen::Index k = 0; k < A.x.size(); ++k )
        {
            const double t = A.x(k) - std::min(std::max(A.x(k), B.lo(k)), B.hi(k));
            acc += t * t;
        }
        return std::sqrt(acc); // 0 exactly when the point is in the box (the kernel's verdict)
    }
    else if constexpr ( std::is_same<RA, PointRef>::value && std::is_same<RB, BallRef>::value )
    {
        if ( kernel(A, B) )
        {
            return 0.0;
        }
        // exact_closest's arithmetic: b = c + (r / |x - c|) (x - c), distance |x - b|
        const double s = B.r / diff_norm(A.x, B.c);
        double acc = 0.0;
        for ( Eigen::Index k = 0; k < A.x.size(); ++k )
        {
            const double t = A.x(k) - (B.c(k) + s * (A.x(k) - B.c(k)));
            acc += t * t;
        }
        const double d = std::sqrt(acc);
        return (d > 0.0) ? d : std::numeric_limits<double>::denorm_min(); // disjoint by the exact kernel
    }
    else if constexpr ( has_kernel<RA, RB>::value )
    {
        if ( kernel(A, B) )
        {
            return 0.0;
        }
        bool exact = true;
        const double d = closest_unpolished(A, B, raw, exact, cap).distance;
        return (d > 0.0) ? d : std::numeric_limits<double>::denorm_min(); // disjoint by the exact kernel
    }
    else
    {
        return closest(A, B, raw).distance;
    }
}

// ---- farthest points ----
//
// Distance is convex, so its maximum over a polytope is attained at a
// vertex; every supported pair reduces to farthest points from a point.

struct FarthestFrom
{
    double          value; // squared distance attained at x
    double          bound; // certified upper bound on the squared maximum
    Eigen::VectorXd x;
};

template <class R>
inline FarthestFrom farthest_from( const Eigen::Ref<const Eigen::VectorXd>& c, const R& r )
{
    FarthestPoint fp = farthest_point(r, c); // exact for points, boxes, balls and simplices
    return FarthestFrom{fp.value, fp.value, std::move(fp.x)};
}

inline FarthestFrom farthest_from( const Eigen::Ref<const Eigen::VectorXd>& c, const SegmentRef& S )
{
    const double va = (S.a - c).squaredNorm();
    const double vb = (S.b - c).squaredNorm();
    return (vb > va) ? FarthestFrom{vb, vb, S.b} : FarthestFrom{va, va, S.a};
}

// The trust-region problem max ||(mu - c) + Q diag(sqrt(lambda)) u||^2 over ||u|| <= 1,
// with its certified dual bound and a Newton-refined maximizer.
inline FarthestFrom farthest_from( const Eigen::Ref<const Eigen::VectorXd>& c, const EllipsoidRef& E, bool refine )
{
    const Eigen::VectorXd b  = E.mu - c;
    const Eigen::VectorXd sq = E.lambda.cwiseMax(0.0).cwiseSqrt();
    const Eigen::VectorXd g  = sq.cwiseProduct(E.Q.transpose() * b);
    const TrustRegionSolution sol = trust_region_solve(b.squaredNorm(), g, E.lambda.cwiseMax(0.0), refine);
    Eigen::VectorXd x = E.mu + E.Q * sq.cwiseProduct(sol.w);
    const double value = (x - c).squaredNorm();
    return FarthestFrom{value, std::max(sol.bound, value), std::move(x)};
}

template <class R>
inline FarthestFrom farthest_from( const Eigen::Ref<const Eigen::VectorXd>& c, const R& r, bool )
{
    return farthest_from(c, r);
}

template <class R> struct is_point_ref : std::false_type {};
template <> struct is_point_ref<PointRef> : std::true_type {};
template <class R> struct is_polytope_ref : std::false_type {};
template <> struct is_polytope_ref<SimplexRef> : std::true_type {};
template <> struct is_polytope_ref<SegmentRef> : std::true_type {};

inline int num_vertices( const SimplexRef& S ) { return static_cast<int>(S.V.cols()); }
inline int num_vertices( const SegmentRef& )   { return 2; }
inline Eigen::VectorXd vertex( const SimplexRef& S, int k ) { return S.V.col(k); }
inline Eigen::VectorXd vertex( const SegmentRef& S, int k ) { return (k == 0) ? Eigen::VectorXd(S.a) : Eigen::VectorXd(S.b); }

// Farthest pair (a in A, b in B) with the squared distance attained and a certified squared upper bound.
struct FarthestPair
{
    double          value;
    double          bound;
    Eigen::VectorXd a;
    Eigen::VectorXd b;
};

template <class RA, class RB>
inline FarthestPair farthest_witness( const RA& A, const RB& B, bool refine )
{
    if constexpr ( is_point_ref<RA>::value )
    {
        FarthestFrom f = farthest_from(A.x, B, refine);
        return FarthestPair{f.value, f.bound, A.x, std::move(f.x)};
    }
    else if constexpr ( is_point_ref<RB>::value || (is_ball_ref<RB>::value && !is_ball_ref<RA>::value)
                        || (is_polytope_ref<RB>::value && !is_ball_ref<RA>::value && !is_polytope_ref<RA>::value) )
    {
        FarthestPair p = farthest_witness(B, A, refine);
        std::swap(p.a, p.b);
        return p;
    }
    else if constexpr ( is_ball_ref<RA>::value )
    {
        // The farthest point of B from the center, and the ball point opposite it.
        FarthestFrom f = farthest_from(A.c, B, refine);
        const double dn = std::sqrt(f.value);
        Eigen::VectorXd a = (dn > 0.0) ? Eigen::VectorXd(A.c - (A.r / dn) * (f.x - A.c))
                                       : Eigen::VectorXd(A.c + A.r * Eigen::VectorXd::Unit(A.c.size(), 0));
        const double value = (a - f.x).squaredNorm();
        const double ub = std::sqrt(f.bound) + A.r;
        return FarthestPair{value, std::max(ub * ub, value), std::move(a), std::move(f.x)};
    }
    else if constexpr ( is_polytope_ref<RA>::value )
    {
        FarthestPair best{-1.0, 0.0, Eigen::VectorXd(), Eigen::VectorXd()};
        for ( int k = 0; k < num_vertices(A); ++k )
        {
            Eigen::VectorXd v = vertex(A, k);
            FarthestFrom f = farthest_from(v, B, refine);
            best.bound = std::max(best.bound, f.bound);
            if ( f.value > best.value )
            {
                best.value = f.value;
                best.a     = std::move(v);
                best.b     = std::move(f.x);
            }
        }
        best.bound = std::max(best.bound, best.value);
        return best;
    }
    else // two boxes: per coordinate, the farther pair of interval ends
    {
        static_assert(std::is_same<RA, AABBRef>::value && std::is_same<RB, AABBRef>::value,
                      "unsupported farthest pair");
        const int d = static_cast<int>(A.lo.size());
        Eigen::VectorXd a(d), b(d);
        for ( int k = 0; k < d; ++k )
        {
            if ( std::abs(A.hi(k) - B.lo(k)) >= std::abs(B.hi(k) - A.lo(k)) )
            {
                a(k) = A.hi(k);
                b(k) = B.lo(k);
            }
            else
            {
                a(k) = A.lo(k);
                b(k) = B.hi(k);
            }
        }
        const double value = (a - b).squaredNorm();
        return FarthestPair{value, value, std::move(a), std::move(b)};
    }
}

template <class RA, class RB>
inline DistanceResult farthest( const RA& A, const RB& B, const DistanceOptions& opts = DistanceOptions() )
{
    FarthestPair p = farthest_witness(A, B, opts.polish);
    const double dist = (p.a - p.b).norm();
    return DistanceResult{dist, std::max(std::sqrt(p.bound), dist), std::move(p.a), std::move(p.b)};
}

template <class A, class B>
struct is_distance_pair : std::integral_constant<bool, is_shape<A>::value && is_shape<B>::value
    && !(std::is_same<A, Halfspace>::value && std::is_same<B, Halfspace>::value)> {};

template <class A, class B>
struct is_farthest_pair : std::integral_constant<bool, is_shape<A>::value && is_shape<B>::value
    && !std::is_same<A, Halfspace>::value && !std::is_same<B, Halfspace>::value
    && !(std::is_same<A, Ellipsoid>::value && std::is_same<B, Ellipsoid>::value)
    && !(std::is_same<A, AABB>::value && std::is_same<B, Ellipsoid>::value)
    && !(std::is_same<A, Ellipsoid>::value && std::is_same<B, AABB>::value)> {};

} // end namespace detail

/// Closest distance between a and b, a pair of points realizing it (a_point
/// in a, b_point in b) and a certified lower bound.
///
/// a and b may be any of Point, AABB, Ball, Ellipsoid, Simplex, Segment,
/// Halfspace (not two halfspaces), in either order. The distance is exactly 0
/// when intersects(a, b) is true, and then both points are (to tolerance) a
/// point of both objects. Closest pairs need not be unique; one is returned.
template <class A, class B, std::enable_if_t<detail::is_distance_pair<A, B>::value, int> = 0>
inline DistanceResult closest_points( const A& a, const B& b, const DistanceOptions& opts = DistanceOptions() )
{
    return detail::with_ref(a, 1.0, [&]( const auto& ra )
    {
        return detail::with_ref(b, 1.0, [&]( const auto& rb ) { return detail::closest(ra, rb, opts); });
    });
}

/// Closest distance between a and b (see closest_points).
template <class A, class B, std::enable_if_t<detail::is_distance_pair<A, B>::value, int> = 0>
inline double closest_distance( const A& a, const B& b, const DistanceOptions& opts = DistanceOptions() )
{
    return closest_points(a, b, opts).distance;
}

/// Farthest distance between a and b — the largest ||x - y|| over x in a and
/// y in b — with a pair of points realizing it and a certified upper bound.
///
/// Supported for every pair of Point, AABB, Ball, Ellipsoid, Simplex and
/// Segment except AABB-Ellipsoid (choosing the box corner is NP-hard in
/// general dimension) and Ellipsoid-Ellipsoid (a nonconvex problem with no
/// known robust exact method); halfspaces are unbounded. Unsupported pairs
/// do not compile.
template <class A, class B, std::enable_if_t<detail::is_shape<A>::value && detail::is_shape<B>::value, int> = 0>
inline DistanceResult farthest_points( const A& a, const B& b, const DistanceOptions& opts = DistanceOptions() )
{
    static_assert(detail::is_farthest_pair<A, B>::value,
                  "farthest_points: unsupported pair (AABB-Ellipsoid, Ellipsoid-Ellipsoid, or a Halfspace)");
    return detail::with_ref(a, 1.0, [&]( const auto& ra )
    {
        return detail::with_ref(b, 1.0, [&]( const auto& rb ) { return detail::farthest(ra, rb, opts); });
    });
}

/// Farthest distance between a and b (see farthest_points).
template <class A, class B, std::enable_if_t<detail::is_shape<A>::value && detail::is_shape<B>::value, int> = 0>
inline double farthest_distance( const A& a, const B& b, const DistanceOptions& opts = DistanceOptions() )
{
    return farthest_points(a, b, opts).distance;
}

} // end namespace ellipsoid_tree
