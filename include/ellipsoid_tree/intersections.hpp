#pragma once
// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree

/// @file
/// @brief The pairwise intersection table: intersects(A, B [, tau]) for every
/// pair of {Point, AABB, Ball, Ellipsoid, Simplex} plus the query-only
/// objects {Segment, Halfspace}, and the closest-point machinery behind the
/// solver-backed cells.
///
/// Each cell is implemented once, as a kernel on lightweight views
/// (detail::PointRef, AABBRef, BallRef, EllipsoidRef, SimplexRef, ...). The
/// public intersects() overloads are thin wrappers that build views (and an
/// ellipsoid's eigendecomposition) and call the kernel; the trees call the
/// same kernels on their packed storage, so a tree query and a brute-force
/// loop over intersects() give the same verdicts bit for bit. Both argument
/// orders call the same kernel, except for two objects of the same type.
///
/// Semantics (see geometry.hpp): all objects are solid and closed, so touching
/// counts as intersecting. The optional trailing tau scales every Ellipsoid
/// argument about its center (Sigma <- tau^2 Sigma) and leaves other objects
/// unchanged. Cells backed by iterative solvers (ellipsoid-ellipsoid,
/// ball-ellipsoid, ellipsoid-box) are exact up to solver tolerance: verdicts
/// may go either way for configurations within ~1e-8 of exact tangency.
///
/// Ellipsoids enter every kernel in principal axes, Sigma = Q diag(lambda) Q^T
/// (see symmetric_eigen in geometry.hpp).
///
/// The ellipsoid-ellipsoid test uses the overlap criterion of:
///   I. Gilitschenski and U. D. Hanebeck, "A Direct Method for Checking
///   Overlap of Two Hyperellipsoids", Proc. 2014 Sensor Data Fusion: Trends,
///   Solutions, Applications (SDF), 2014,
/// decided numerically (eigendecomposition and a scalar minimization) rather
/// than by their Sturm-sequence root count.
/// The simplex-simplex and box-simplex cells are decided by a small phase-I
/// LP (detail/linear_feasibility.hpp): do the two convex hulls share a point.

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include "ellipsoid_tree/geometry.hpp"
#include "ellipsoid_tree/detail/minimize_scalar.hpp"
#include "ellipsoid_tree/detail/linear_feasibility.hpp"

namespace ellipsoid_tree {

// ------------------------------------------------------------------
//  Closest-point machinery (the solver-backed narrow phase)
// ------------------------------------------------------------------

/// Result of a closest-point query: the closest point and its squared distance.
struct ClosestPointResult
{
    Eigen::VectorXd point;            ///< The closest point found.
    double          distance_squared; ///< Squared distance to that point: an achieved value, an upper bound on the minimum.
    double          lower_bound;      ///< Certified lower bound on the minimum (equal to distance_squared for exact solves).
};

namespace detail {

// Face-enumeration fallback for closest_point_in_simplex (below), in the metric
// ||y||_M^2 = y^T M y with M symmetric positive definite.
//
// Exact up to roundoff: enumerates all faces (vertex subsets), M-projects p
// onto each face's affine hull, and returns the best projection that lands
// inside its face. The minimizer lies in the relative interior of some face,
// where the projection onto that face's hull is both feasible and optimal, so
// the scan always finds it; affinely-degenerate vertex configurations are
// covered by their nondegenerate subsets. Cost is O(2^K) small solves for K
// vertices — intended for K <= ~10.
inline ClosestPointResult
closest_point_in_simplex_enumerate( const Eigen::Ref<const Eigen::VectorXd>& p,
                          const Eigen::Ref<const Eigen::MatrixXd>& V,
                          const Eigen::Ref<const Eigen::MatrixXd>& M )
{
    const int dim = V.rows();
    const int K   = V.cols();
    if ( K < 1 )
    {
        throw std::invalid_argument("ellipsoid_tree::closest_point_in_simplex: simplex has no vertices");
    }
    if ( K > 30 )
    {
        throw std::invalid_argument("ellipsoid_tree::closest_point_in_simplex: too many vertices (cost is 2^K)");
    }

    // Center the vertices at p: for affine coordinates alpha (sum = 1),
    // x - p = (V - p 1^T) alpha, so the squared M-distance is alpha^T Gc alpha
    // with the centered Gram matrix Gc below. This avoids cancellation.
    Eigen::MatrixXd Vc = V.colwise() - p;
    Eigen::MatrixXd Gc = Vc.transpose() * (M * Vc); // (K, K), positive semidefinite

    double           best_dsq = std::numeric_limits<double>::infinity();
    Eigen::VectorXd  best_alpha;
    std::vector<int> best_idx;

    std::vector<int> idx;
    idx.reserve(K);
    for ( unsigned int mask = 1; mask < (1u << K); ++mask )
    {
        idx.clear();
        for ( int jj = 0; jj < K; ++jj )
        {
            if ( mask & (1u << jj) )
            {
                idx.push_back(jj);
            }
        }
        const int j0 = idx[0];
        const int m  = static_cast<int>(idx.size()) - 1;

        double          dsq;
        Eigen::VectorXd alpha(m + 1);
        if ( m == 0 )
        {
            alpha(0) = 1.0;
            dsq = Gc(j0, j0);
        }
        else
        {
            // Unconstrained M-projection onto the affine hull of the subset:
            // solve H a = rhs, where H is the M-Gram matrix of the edge
            // vectors v_ji - v_j0 and rhs_i = -<v_ji - v_j0, v_j0 - p>_M.
            Eigen::MatrixXd H(m, m);
            Eigen::VectorXd rhs(m);
            for ( int ii = 0; ii < m; ++ii )
            {
                const int ji = idx[ii + 1];
                rhs(ii) = Gc(j0, j0) - Gc(ji, j0);
                for ( int kk = 0; kk < m; ++kk )
                {
                    const int jk = idx[kk + 1];
                    H(ii, kk) = Gc(ji, jk) - Gc(ji, j0) - Gc(j0, jk) + Gc(j0, j0);
                }
            }
            Eigen::VectorXd a = H.ldlt().solve(rhs);

            const double a_sum = a.sum();
            if ( !(a.array() >= 0.0).all() || !(a_sum <= 1.0) )
            {
                continue; // lands outside this face; a subface covers the optimum
            }
            alpha(0) = 1.0 - a_sum;
            alpha.tail(m) = a;
            dsq = Gc(j0, j0) - rhs.dot(a);
        }

        if ( dsq < best_dsq )
        {
            best_dsq   = dsq;
            best_alpha = alpha;
            best_idx   = idx;
        }
    }

    Eigen::VectorXd point = Eigen::VectorXd::Zero(dim);
    for ( int ii = 0; ii < static_cast<int>(best_idx.size()); ++ii )
    {
        point += best_alpha(ii) * V.col(best_idx[ii]);
    }
    // Recompute the distance from the reconstructed point: the Gram-form value
    // best_dsq suffers big-minus-big cancellation (~1e-16 absolute noise),
    // which would swamp tiny distances; the direct form is accurate near zero.
    Eigen::VectorXd y = point - p;
    const double dsq = y.dot(M * y);
    return ClosestPointResult{point, dsq, dsq};
}

} // end namespace detail

namespace detail {

// Wolfe's minimum-norm point over conv of the K centered vertices, given only
// their Gram matrix Gc. Returns false if it does not settle (caller falls back).
inline bool min_norm_point_gram( const Eigen::MatrixXd& Gc, std::vector<int>& S, Eigen::VectorXd& lam )
{
    const int K = static_cast<int>(Gc.rows());
    double gmax = 0.0;
    int    j0   = 0;
    for ( int j = 0; j < K; ++j )
    {
        gmax = std::max(gmax, Gc(j, j));
        if ( Gc(j, j) < Gc(j0, j0) )
        {
            j0 = j;
        }
    }
    S.assign(1, j0);
    lam = Eigen::VectorXd::Ones(1);
    if ( !(gmax > 0.0) )
    {
        return true; // all vertices at p
    }
    const double eps = 1e-14 * gmax;
    Eigen::VectorXd g(K), alpha, lam2;
    Eigen::MatrixXd H;
    Eigen::VectorXd rhs;
    for ( int major = 0; major < 4 * K + 8; ++major )
    {
        // g_j = <x, v_j> with x = sum lam_i v_{S_i}; xx = <x, x>.
        for ( int j = 0; j < K; ++j )
        {
            double acc = 0.0;
            for ( int i = 0; i < static_cast<int>(S.size()); ++i )
            {
                acc += Gc(j, S[i]) * lam(i);
            }
            g(j) = acc;
        }
        double xx = 0.0;
        for ( int i = 0; i < static_cast<int>(S.size()); ++i )
        {
            xx += lam(i) * g(S[i]);
        }
        int jmin = 0;
        for ( int j = 1; j < K; ++j )
        {
            if ( g(j) < g(jmin) )
            {
                jmin = j;
            }
        }
        if ( xx - g(jmin) <= eps || std::find(S.begin(), S.end(), jmin) != S.end() )
        {
            return true; // optimal (Wolfe's criterion), or no improving vertex left
        }
        S.push_back(jmin);
        lam2 = Eigen::VectorXd::Zero(static_cast<int>(S.size()));
        lam2.head(lam.size()) = lam;
        lam = lam2;
        for ( int minor = 0; minor < K + 2; ++minor )
        {
            // Affine minimizer over S: base S[0], edges to S[1..m].
            const int m = static_cast<int>(S.size()) - 1;
            alpha.resize(m + 1);
            if ( m == 0 )
            {
                alpha(0) = 1.0;
            }
            else
            {
                const int b0 = S[0];
                H.resize(m, m);
                rhs.resize(m);
                for ( int a = 0; a < m; ++a )
                {
                    const int ja = S[a + 1];
                    rhs(a) = Gc(b0, b0) - Gc(ja, b0);
                    for ( int c = 0; c < m; ++c )
                    {
                        const int jc = S[c + 1];
                        H(a, c) = Gc(ja, jc) - Gc(ja, b0) - Gc(b0, jc) + Gc(b0, b0);
                    }
                }
                const Eigen::VectorXd beta = H.ldlt().solve(rhs);
                alpha(0) = 1.0 - beta.sum();
                alpha.tail(m) = beta;
            }
            if ( (alpha.array() > 0.0).all() )
            {
                lam = alpha;
                break;
            }
            // Step from lam toward alpha until a weight reaches zero; drop it.
            double theta = 1.0;
            int    drop  = -1;
            for ( int i = 0; i <= m; ++i )
            {
                if ( alpha(i) <= 0.0 )
                {
                    const double den = lam(i) - alpha(i);
                    const double th  = (den > 0.0) ? lam(i) / den : 0.0;
                    if ( drop < 0 || th < theta )
                    {
                        theta = th;
                        drop  = i;
                    }
                }
            }
            lam += theta * (alpha - lam);
            lam(drop) = 0.0;
            std::vector<int> S2;
            Eigen::VectorXd  l2(m + 1);
            int keep = 0;
            for ( int i = 0; i <= m; ++i )
            {
                if ( lam(i) > 0.0 )
                {
                    S2.push_back(S[i]);
                    l2(keep++) = lam(i);
                }
            }
            if ( keep == 0 )
            {
                return false;
            }
            S = S2;
            lam = l2.head(keep) / l2.head(keep).sum();
            if ( minor == K + 1 )
            {
                return false;
            }
        }
    }
    return false;
}

inline ClosestPointResult closest_point_in_simplex_wolfe( const Eigen::Ref<const Eigen::VectorXd>& p,
                                                          const Eigen::Ref<const Eigen::MatrixXd>& V,
                                                          const Eigen::Ref<const Eigen::MatrixXd>& M,
                                                          const Eigen::MatrixXd& Gc )
{
    std::vector<int> S;
    Eigen::VectorXd  lam;
    if ( !min_norm_point_gram(Gc, S, lam) )
    {
        return closest_point_in_simplex_enumerate(p, V, M);
    }
    Eigen::VectorXd point = Eigen::VectorXd::Zero(V.rows());
    for ( int i = 0; i < static_cast<int>(S.size()); ++i )
    {
        point += lam(i) * V.col(S[i]);
    }
    // Distance from the reconstructed point (accurate near zero; see the fallback).
    const Eigen::VectorXd y = point - p;
    const double dsq = y.dot(M * y);
    return ClosestPointResult{point, dsq, dsq};
}

} // end namespace detail

/// Closest point to p in the solid simplex conv(V), in the metric
/// ||y||_M^2 = y^T M y with M symmetric positive definite.
///
/// Wolfe's minimum-norm-point algorithm on the vertices centered at p,
/// carried out entirely on the centered Gram matrix Gc = (V - p)^T M (V - p):
/// a vertex is added while it improves the point, and minor cycles drop
/// vertices until the affine minimizer of the active face has positive
/// weights. It terminates in finitely many steps at the exact minimizer (up
/// to roundoff), typically in a few small solves instead of the 2^K of face
/// enumeration. If it ever fails to settle, face enumeration takes over.
inline ClosestPointResult
closest_point_in_simplex( const Eigen::Ref<const Eigen::VectorXd>& p,
                          const Eigen::Ref<const Eigen::MatrixXd>& V,
                          const Eigen::Ref<const Eigen::MatrixXd>& M )
{
    const int K = static_cast<int>(V.cols());
    if ( K < 1 )
    {
        throw std::invalid_argument("ellipsoid_tree::closest_point_in_simplex: simplex has no vertices");
    }
    if ( K > 30 )
    {
        throw std::invalid_argument("ellipsoid_tree::closest_point_in_simplex: too many vertices (cost is 2^K)");
    }
    const Eigen::MatrixXd Vc = V.colwise() - p;
    const Eigen::MatrixXd Gc = Vc.transpose() * (M * Vc); // (K, K), positive semidefinite
    return detail::closest_point_in_simplex_wolfe(p, V, M, Gc);
}

/// Euclidean special case (M = I).
inline ClosestPointResult
closest_point_in_simplex( const Eigen::Ref<const Eigen::VectorXd>& p,
                          const Eigen::Ref<const Eigen::MatrixXd>& V )
{
    return closest_point_in_simplex(p, V, Eigen::MatrixXd::Identity(V.rows(), V.rows()));
}

/// Options controlling the iterative (M-metric) closest_point_in_box solve.
struct BoxClosestPointOptions
{
    double tol        = 1.0e-12; ///< convergence: max coordinate step, relative to box size
    int    max_sweeps = 256; ///< Maximum number of coordinate-descent sweeps.
    double stop_below = -std::numeric_limits<double>::infinity();
    ///< Early exit: return once distance_squared <= stop_below. The reported
    ///< distance is always an achieved (upper-bound) value, so early "close
    ///< enough" verdicts are certificates.
    double stop_above = std::numeric_limits<double>::infinity();
    ///< Early exit: return once lower_bound > stop_above (a certificate that
    ///< the minimum exceeds it).
};

/// Closest point to p in the box, Euclidean metric: clamping, exact.
inline ClosestPointResult
closest_point_in_box( const Eigen::Ref<const Eigen::VectorXd>& p,
                      const Eigen::Ref<const Eigen::VectorXd>& lo,
                      const Eigen::Ref<const Eigen::VectorXd>& hi )
{
    Eigen::VectorXd x = p.cwiseMax(lo).cwiseMin(hi);
    const double dsq = (x - p).squaredNorm();
    return ClosestPointResult{x, dsq, dsq};
}

/// Closest point to p in the box, Euclidean metric: clamping, exact.
inline ClosestPointResult
closest_point_in_box( const Eigen::Ref<const Eigen::VectorXd>& p, const AABB& B )
{
    return closest_point_in_box(p, B.lo, B.hi);
}

namespace detail {

// Exact minimizer of (x - p)^T M (x - p) over the box, for small dimension:
// the minimizer is the unconstrained minimizer on the affine hull of the
// face whose relative interior contains it, so enumerating the 3^d faces
// (each coordinate free, at lo, or at hi) and keeping the best feasible
// face minimizer finds it. Cost: 3^d solves of size <= d.
inline ClosestPointResult
closest_point_in_box_by_faces( const Eigen::Ref<const Eigen::VectorXd>& p,
                               const Eigen::Ref<const Eigen::VectorXd>& lo,
                               const Eigen::Ref<const Eigen::VectorXd>& hi,
                               const Eigen::Ref<const Eigen::MatrixXd>& M )
{
    const int d = static_cast<int>(p.size());
    int num_faces = 1;
    for ( int kk = 0; kk < d; ++kk )
    {
        num_faces *= 3;
    }
    Eigen::VectorXd best_x = p.cwiseMax(lo).cwiseMin(hi);
    Eigen::VectorXd y      = best_x - p;
    double          best_f = y.dot(M * y);

    std::vector<int> free_idx;
    free_idx.reserve(d);
    Eigen::VectorXd x(d);
    for ( int code = 0; code < num_faces; ++code )
    {
        free_idx.clear();
        int c = code;
        for ( int kk = 0; kk < d; ++kk, c /= 3 )
        {
            const int state = c % 3; // 0: free, 1: at lo, 2: at hi
            if ( state == 0 )
            {
                free_idx.push_back(kk);
                x(kk) = p(kk);
            }
            else
            {
                x(kk) = (state == 1) ? lo(kk) : hi(kk);
            }
        }
        const int nf = static_cast<int>(free_idx.size());
        if ( nf > 0 )
        {
            // Minimize over the free coordinates: M_FF y_F = -M_FB y_B, y = x - p.
            Eigen::MatrixXd MFF(nf, nf);
            Eigen::VectorXd rhs = Eigen::VectorXd::Zero(nf);
            for ( int ii = 0; ii < nf; ++ii )
            {
                for ( int jj = 0; jj < nf; ++jj )
                {
                    MFF(ii, jj) = M(free_idx[ii], free_idx[jj]);
                }
                for ( int kk = 0; kk < d; ++kk )
                {
                    rhs(ii) -= M(free_idx[ii], kk) * (x(kk) - p(kk)); // free coords contribute 0 here
                }
            }
            const Eigen::VectorXd yF = MFF.ldlt().solve(rhs);
            bool feasible = true;
            for ( int ii = 0; ii < nf; ++ii )
            {
                const int kk = free_idx[ii];
                x(kk) = p(kk) + yF(ii);
                feasible = feasible && (lo(kk) <= x(kk)) && (x(kk) <= hi(kk));
            }
            if ( !feasible )
            {
                continue; // lands outside this face; another face covers the optimum
            }
        }
        y = x - p;
        const double f = y.dot(M * y);
        if ( f < best_f )
        {
            best_f = f;
            best_x = x;
        }
    }
    best_f = std::max(best_f, 0.0);
    return ClosestPointResult{best_x, best_f, best_f};
}

} // end namespace detail

/// Closest point to p in the box [lo, hi], in the metric ||y||_M^2 = y^T M y
/// with M symmetric positive definite.
///
/// Projected cyclic coordinate descent, which converges to the unique
/// minimizer for box constraints. distance_squared is an achieved value (an
/// upper bound on the minimum) and lower_bound a certified Frank-Wolfe lower
/// bound, so the pair brackets the minimum even when the descent stalls
/// (ill-conditioned M). The solve stops as soon as the bracket answers the
/// caller's thresholds (stop_below / stop_above); if it ends undecided and
/// the dimension is at most 4, the exact minimum is found by enumerating
/// the 3^d faces of the box.
inline ClosestPointResult
closest_point_in_box( const Eigen::Ref<const Eigen::VectorXd>& p,
                      const Eigen::Ref<const Eigen::VectorXd>& lo,
                      const Eigen::Ref<const Eigen::VectorXd>& hi,
                      const Eigen::Ref<const Eigen::MatrixXd>& M,
                      BoxClosestPointOptions                   opts = BoxClosestPointOptions() )
{
    const int dim = p.size();

    Eigen::VectorXd x = p.cwiseMax(lo).cwiseMin(hi); // warm start
    Eigen::VectorXd r = M * (x - p);                 // half-gradient
    double          f = (x - p).dot(r);

    // By convexity f(y) >= f(x) + 2 r^T (y - x) for every y in the box; the
    // minimum of the right side over the box is a certified lower bound.
    auto frank_wolfe_bound = [&]()
    {
        double acc = f;
        for ( int kk = 0; kk < dim; ++kk )
        {
            acc += 2.0 * std::min(r(kk) * (lo(kk) - x(kk)), r(kk) * (hi(kk) - x(kk)));
        }
        return acc;
    };
    double lower = frank_wolfe_bound();

    const double step_scale = 1.0 + (hi - lo).cwiseAbs().maxCoeff();

    for ( int sweep = 0; sweep < opts.max_sweeps; ++sweep )
    {
        if ( f <= opts.stop_below || lower > opts.stop_above )
        {
            break;
        }

        double max_step = 0.0;
        for ( int kk = 0; kk < dim; ++kk )
        {
            const double mkk = M(kk, kk);
            if ( mkk <= 0.0 )
            {
                continue; // cannot happen for SPD M
            }
            double x_new = x(kk) - r(kk) / mkk;
            x_new = std::min(std::max(x_new, lo(kk)), hi(kk));
            const double step = x_new - x(kk);
            if ( step != 0.0 )
            {
                r += step * M.col(kk);
                x(kk) = x_new;
                max_step = std::max(max_step, std::abs(step));
            }
        }

        r = M * (x - p); // refresh to prevent incremental drift
        f = (x - p).dot(r);
        lower = std::max(lower, frank_wolfe_bound());

        if ( max_step <= opts.tol * step_scale )
        {
            break;
        }
    }
    f = std::max(f, 0.0);
    lower = std::min(std::max(lower, 0.0), f);
    const bool decided = (f <= opts.stop_below) || (lower > opts.stop_above)
                         || (f - lower <= 1e-10 * (1.0 + f));
    if ( !decided && dim <= 4 )
    {
        return detail::closest_point_in_box_by_faces(p, lo, hi, M);
    }
    return ClosestPointResult{x, f, lower};
}

/// Closest point to p in the box, in the metric ||y||_M^2 = y^T M y; see the (lo, hi) overload.
inline ClosestPointResult
closest_point_in_box( const Eigen::Ref<const Eigen::VectorXd>& p,
                      const AABB&                              B,
                      const Eigen::Ref<const Eigen::MatrixXd>& M,
                      BoxClosestPointOptions                   opts = BoxClosestPointOptions() )
{
    return closest_point_in_box(p, B.lo, B.hi, M, opts);
}


// ------------------------------------------------------------------
//  Views and kernels (one implementation per cell)
// ------------------------------------------------------------------

namespace detail {

using VecRef = Eigen::Ref<const Eigen::VectorXd>;
using MatRef = Eigen::Ref<const Eigen::MatrixXd>;

/// View of a point.
struct PointRef     { VecRef x; };
/// View of an axis-aligned box.
struct AABBRef      { VecRef lo; VecRef hi; };
/// View of a ball.
struct BallRef      { VecRef c; double r; };
/// View of an ellipsoid in principal axes: {x : sum_k (Q^T (x - mu))_k^2 / lambda_k <= 1}.
struct EllipsoidRef { VecRef mu; MatRef Q; VecRef lambda; };
/// View of a simplex; A/b optionally point at its precomputed affine-coordinate map
/// ((K, d) column-major and K entries, for K vertices).
struct SimplexRef   { MatRef V; const double* A; const double* b; };
/// View of a segment.
struct SegmentRef   { VecRef a; VecRef b; };
/// View of a halfspace.
struct HalfspaceRef { VecRef normal; double offset; };

// Calls fn(A, b) with the simplex's affine-coordinate map, computing it when
// it was not precomputed. Same routine either way, so results agree.
template <class Fn>
inline auto with_affine_map( const SimplexRef& S, Fn&& fn )
{
    if ( S.A != nullptr && S.b != nullptr )
    {
        const Eigen::Index K = S.V.cols(), d = S.V.rows();
        return fn(Eigen::Map<const Eigen::MatrixXd>(S.A, K, d), Eigen::Map<const Eigen::VectorXd>(S.b, K));
    }
    std::pair<Eigen::MatrixXd, Eigen::VectorXd> Ab = simplex_transform(S.V);
    return fn(Ab.first, Ab.second);
}

// Containment tolerance for measure-zero membership questions (a point lying
// on a lower-dimensional simplex), relative to the data scale.
inline double membership_tolerance( const Eigen::Ref<const Eigen::MatrixXd>& V,
                                    const Eigen::Ref<const Eigen::VectorXd>& p )
{
    return 1.0e-9 * (1.0 + V.cwiseAbs().maxCoeff() + p.cwiseAbs().maxCoeff());
}

// Is alpha_a + t * alpha_u componentwise nonnegative for some t in [0, 1]?
// (Affine coordinates along a segment are linear in t; membership in a
// full-dimensional simplex is an interval intersection.)
inline bool segment_affine_feasible( const Eigen::Ref<const Eigen::VectorXd>& alpha_a,
                                     const Eigen::Ref<const Eigen::VectorXd>& alpha_u )
{
    double t_lo = 0.0;
    double t_hi = 1.0;
    for ( int ii = 0; ii < alpha_a.size(); ++ii )
    {
        const double c = alpha_a(ii);
        const double u = alpha_u(ii);
        if ( u == 0.0 )
        {
            if ( c < 0.0 )
            {
                return false;
            }
        }
        else if ( u > 0.0 )
        {
            t_lo = std::max(t_lo, -c / u);
        }
        else
        {
            t_hi = std::min(t_hi, -c / u);
        }
        if ( t_lo > t_hi )
        {
            return false;
        }
    }
    return true;
}

// min over t in [0, 1] of c0 + 2 c1 t + c2 t^2 (a convex quadratic).
inline double min_quadratic_on_unit_interval( double c0, double c1, double c2 )
{
    double t = 0.0;
    if ( c2 > 0.0 )
    {
        t = std::min(1.0, std::max(0.0, -c1 / c2));
    }
    return c0 + 2.0 * c1 * t + c2 * t * t;
}

// Shape matrix Sigma = Q diag(lambda) Q^T, symmetrized.
inline Eigen::MatrixXd ellipsoid_sigma( const EllipsoidRef& E )
{
    Eigen::MatrixXd S = E.Q * E.lambda.asDiagonal() * E.Q.transpose();
    return 0.5 * (S + S.transpose());
}

// Inverse shape matrix Sigma^{-1} = Q diag(1/lambda) Q^T, symmetrized.
inline Eigen::MatrixXd ellipsoid_sigma_inverse( const EllipsoidRef& E )
{
    Eigen::MatrixXd S = E.Q * E.lambda.cwiseInverse().asDiagonal() * E.Q.transpose();
    return 0.5 * (S + S.transpose());
}

// Half-widths of the ellipsoid's tight bounding box: sqrt(Sigma_kk).
inline Eigen::VectorXd ellipsoid_half_widths( const EllipsoidRef& E )
{
    return (E.Q.array().square().matrix() * E.lambda).cwiseMax(0.0).cwiseSqrt();
}

// Support value sqrt(u^T Sigma u) = max over the centered ellipsoid of u . x.
inline double ellipsoid_support( const EllipsoidRef& E, const Eigen::Ref<const Eigen::VectorXd>& u )
{
    Eigen::VectorXd z = E.Q.transpose() * u;
    return std::sqrt(std::max(z.dot(E.lambda.cwiseProduct(z)), 0.0));
}

inline bool boxes_overlap( const VecRef& alo, const VecRef& ahi, const VecRef& blo, const VecRef& bhi )
{
    return (alo.array() <= bhi.array()).all() && (blo.array() <= ahi.array()).all();
}

// ---- point cells ----

inline bool kernel( const PointRef& P, const PointRef& Q ) { return (P.x.array() == Q.x.array()).all(); }

inline bool kernel( const PointRef& P, const AABBRef& B )
{
    return (B.lo.array() <= P.x.array()).all() && (P.x.array() <= B.hi.array()).all();
}

inline bool kernel( const PointRef& P, const BallRef& B )
{
    return (P.x - B.c).squaredNorm() <= B.r * B.r;
}

inline bool kernel( const PointRef& P, const EllipsoidRef& E )
{
    Eigen::VectorXd z = E.Q.transpose() * (P.x - E.mu);
    return z.cwiseAbs2().cwiseQuotient(E.lambda).sum() <= 1.0;
}

// Point in simplex. Full-dimensional (dim+1 vertices): affine coordinates
// all nonnegative. Lower-dimensional: membership is a measure-zero question,
// decided within a small relative tolerance.
inline bool kernel( const PointRef& P, const SimplexRef& S )
{
    const int dim = static_cast<int>(S.V.rows());
    if ( S.V.cols() == dim + 1 )
    {
        return with_affine_map(S, [&]( const auto& A, const auto& b )
        {
            for ( Eigen::Index r = 0; r < A.rows(); ++r ) // no temporaries
            {
                if ( !(A.row(r).dot(P.x) + b(r) >= 0.0) )
                {
                    return false;
                }
            }
            return true;
        });
    }
    const double tol = membership_tolerance(S.V, P.x);
    return closest_point_in_simplex(P.x, S.V).distance_squared <= tol * tol;
}

// Point on segment: membership within a small relative tolerance.
inline bool kernel( const PointRef& P, const SegmentRef& S )
{
    Eigen::MatrixXd V(S.a.size(), 2);
    V.col(0) = S.a;
    V.col(1) = S.b;
    const double tol = membership_tolerance(V, P.x);
    return closest_point_in_simplex(P.x, V).distance_squared <= tol * tol;
}

inline bool kernel( const PointRef& P, const HalfspaceRef& H ) { return H.normal.dot(P.x) <= H.offset; }

// ---- box cells ----

inline bool kernel( const AABBRef& A, const AABBRef& B ) { return boxes_overlap(A.lo, A.hi, B.lo, B.hi); }

inline bool kernel( const AABBRef& A, const BallRef& B )
{
    Eigen::VectorXd closest = B.c.cwiseMax(A.lo).cwiseMin(A.hi);
    return (closest - B.c).squaredNorm() <= B.r * B.r;
}

// Closest point to mu in the box under the Sigma^{-1} metric vs 1;
// bounding-box reject first. The solve brackets the minimum, and "disjoint"
// is reported only when its certified lower bound exceeds 1, so the test
// stays sound for thin ellipsoids (an undecided bracket is resolved exactly
// for d <= 4, and counts as touching above).
inline bool kernel( const AABBRef& A, const EllipsoidRef& E )
{
    Eigen::VectorXd w = ellipsoid_half_widths(E);
    Eigen::VectorXd elo = E.mu - w;
    Eigen::VectorXd ehi = E.mu + w;
    if ( !boxes_overlap(A.lo, A.hi, elo, ehi) )
    {
        return false;
    }
    BoxClosestPointOptions opts;
    opts.stop_below = 1.0;
    opts.stop_above = 1.0;
    const ClosestPointResult res = closest_point_in_box(E.mu, A.lo, A.hi, ellipsoid_sigma_inverse(E), opts);
    return res.distance_squared <= 1.0 || !(res.lower_bound > 1.0);
}

// Box and simplex intersect iff exists alpha >= 0, sum(alpha) = 1, with
// lo <= V alpha <= hi; the two-sided bound becomes equalities with slack
// variables s, t >= 0: V alpha - s = lo, s + t = hi - lo.
inline bool kernel( const AABBRef& A, const SimplexRef& S )
{
    Eigen::VectorXd slo = S.V.rowwise().minCoeff();
    Eigen::VectorXd shi = S.V.rowwise().maxCoeff();
    if ( !boxes_overlap(A.lo, A.hi, slo, shi) )
    {
        return false; // cheap certificate of separation
    }
    const int d = static_cast<int>(A.lo.size());
    const int K = static_cast<int>(S.V.cols());

    Eigen::MatrixXd M = Eigen::MatrixXd::Zero(2 * d + 1, K + 2 * d);
    Eigen::VectorXd rhs(2 * d + 1);
    M.topLeftCorner(d, K)          = S.V;
    M.block(0, K, d, d)            = -Eigen::MatrixXd::Identity(d, d);
    M.block(d, K, d, d)            = Eigen::MatrixXd::Identity(d, d);
    M.block(d, K + d, d, d)        = Eigen::MatrixXd::Identity(d, d);
    M.row(2 * d).head(K).setOnes();
    rhs.head(d)       = A.lo;
    rhs.segment(d, d) = A.hi - A.lo;
    rhs(2 * d)        = 1.0;
    return linear_feasibility(M, rhs);
}

// Slab method on x(t) = a + t (b - a), t in [0, 1].
inline bool kernel( const AABBRef& B, const SegmentRef& S )
{
    double t_lo = 0.0;
    double t_hi = 1.0;
    for ( int kk = 0; kk < S.a.size(); ++kk )
    {
        const double u = S.b(kk) - S.a(kk);
        if ( u == 0.0 )
        {
            if ( S.a(kk) < B.lo(kk) || S.a(kk) > B.hi(kk) )
            {
                return false;
            }
        }
        else
        {
            double t0 = (B.lo(kk) - S.a(kk)) / u;
            double t1 = (B.hi(kk) - S.a(kk)) / u;
            if ( t0 > t1 )
            {
                std::swap(t0, t1);
            }
            t_lo = std::max(t_lo, t0);
            t_hi = std::min(t_hi, t1);
            if ( t_lo > t_hi )
            {
                return false;
            }
        }
    }
    return true;
}

// Support function: min of normal . x over the box vs offset.
inline bool kernel( const AABBRef& A, const HalfspaceRef& H )
{
    double support = 0.0;
    for ( int kk = 0; kk < A.lo.size(); ++kk )
    {
        support += std::min(H.normal(kk) * A.lo(kk), H.normal(kk) * A.hi(kk));
    }
    return support <= H.offset;
}

// ---- ball cells ----

inline bool kernel( const BallRef& A, const BallRef& B )
{
    const double r = A.r + B.r;
    return (A.c - B.c).squaredNorm() <= r * r;
}

// Euclidean distance from the ball center to the ellipsoid vs the radius.
// In the ellipsoid's principal axes, with y = Q^T (c - mu), the Lagrangian
// dual of min ||x - y||^2 s.t. sum x_k^2 / lambda_k <= 1 is
//   g(t) = sum_k y_k^2 t / (lambda_k + t) - t,   t >= 0,
// concave, with max g = squared distance. Any t with g(t) > r^2 certifies
// separation; the maximizer satisfies t* <= sqrt(lambda_max) ||y||.
inline bool kernel( const BallRef& B, const EllipsoidRef& E )
{
    Eigen::VectorXd y = E.Q.transpose() * (B.c - E.mu);
    if ( y.cwiseAbs2().cwiseQuotient(E.lambda).sum() <= 1.0 )
    {
        return true; // center inside
    }
    if ( B.r <= 0.0 )
    {
        return false;
    }
    const double r2    = B.r * B.r;
    const double t_max = std::sqrt(E.lambda.maxCoeff()) * y.norm();
    auto neg_g = [&]( double s ) // t = s * t_max, s in [0, 1]: scale-free search
    {
        const double t = s * t_max;
        double acc = -t;
        for ( int kk = 0; kk < y.size(); ++kk )
        {
            acc += y(kk) * y(kk) * t / (E.lambda(kk) + t);
        }
        return -acc;
    };
    MinimizeScalarOptions opts;
    opts.stop_below = -r2;
    return -minimize_scalar(neg_g, 0.0, 1.0, opts).f <= r2;
}

// Euclidean distance from the center to the simplex, via face enumeration, vs radius.
inline bool kernel( const BallRef& B, const SimplexRef& S )
{
    return closest_point_in_simplex(B.c, S.V).distance_squared <= B.r * B.r;
}

// Distance from the segment's closest point to the center vs radius.
inline bool kernel( const BallRef& B, const SegmentRef& S )
{
    const Eigen::VectorXd u  = S.b - S.a;
    const double          uu = u.squaredNorm();
    double t = 0.0;
    if ( uu > 0.0 )
    {
        t = std::min(1.0, std::max(0.0, u.dot(B.c - S.a) / uu));
    }
    return (S.a + t * u - B.c).squaredNorm() <= B.r * B.r;
}

inline bool kernel( const BallRef& A, const HalfspaceRef& H )
{
    return H.normal.dot(A.c) - A.r * H.normal.norm() <= H.offset;
}

// ---- ellipsoid cells ----

// One-point separation certificate for two ellipsoids (Gilitschenski &
// Hanebeck 2014). In the form
//   K(s) = 1 - d^T [ Sigma_A / (1-s) + Sigma_B / s ]^{-1} d,   d = mu_B - mu_A,
// (the same function as the s(1-s) form in kernel() below), K(s) < 0 for any
// s in (0,1) proves the ellipsoids are disjoint. This evaluates K once, at
// s0 = h_B / (h_A + h_B) with h = sqrt(d^T Sigma d): by Cauchy-Schwarz the
// certificate is never weaker than the separating plane normal to d. Cost is
// one d x d Cholesky solve, with no allocation (falls back to "no
// certificate" above kMaxCertDim). Returns true only when separation is proved.
inline constexpr int kMaxCertDim = 8;
inline bool ellipsoids_certified_disjoint( const EllipsoidRef& A, const EllipsoidRef& B )
{
    const int d = static_cast<int>(A.mu.size());
    if ( d == 0 || d > kMaxCertDim )
    {
        return false;
    }
    double SA[kMaxCertDim * kMaxCertDim], SB[kMaxCertDim * kMaxCertDim], dm[kMaxCertDim], y[kMaxCertDim];
    for ( int i = 0; i < d; ++i )
    {
        dm[i] = B.mu(i) - A.mu(i);
        for ( int j = 0; j <= i; ++j )
        {
            double va = 0.0, vb = 0.0;
            for ( int k = 0; k < d; ++k )
            {
                va += A.Q(i, k) * A.lambda(k) * A.Q(j, k);
                vb += B.Q(i, k) * B.lambda(k) * B.Q(j, k);
            }
            SA[i * d + j] = va;  SA[j * d + i] = va;
            SB[i * d + j] = vb;  SB[j * d + i] = vb;
        }
    }
    double ha = 0.0, hb = 0.0;
    for ( int i = 0; i < d; ++i )
    {
        for ( int j = 0; j < d; ++j )
        {
            ha += dm[i] * SA[i * d + j] * dm[j];
            hb += dm[i] * SB[i * d + j] * dm[j];
        }
    }
    ha = std::sqrt(std::max(ha, 0.0));
    hb = std::sqrt(std::max(hb, 0.0));
    if ( !(ha + hb > 0.0) )
    {
        return false;
    }
    const double s = std::min(std::max(hb / (ha + hb), 1e-12), 1.0 - 1e-12);
    // M = Sigma_A / (1-s) + Sigma_B / s, Cholesky in place (lower triangle of SA).
    double* M = SA;
    for ( int i = 0; i < d * d; ++i )
    {
        M[i] = M[i] / (1.0 - s) + SB[i] / s;
    }
    double q = 0.0;
    for ( int j = 0; j < d; ++j )
    {
        double v = M[j * d + j];
        for ( int k = 0; k < j; ++k )
        {
            v -= M[j * d + k] * M[j * d + k];
        }
        if ( !(v > 0.0) )
        {
            return false; // degenerate: no certificate
        }
        v = std::sqrt(v);
        M[j * d + j] = v;
        for ( int i = j + 1; i < d; ++i )
        {
            double w = M[i * d + j];
            for ( int k = 0; k < j; ++k )
            {
                w -= M[i * d + k] * M[j * d + k];
            }
            M[i * d + j] = w / v;
        }
    }
    for ( int i = 0; i < d; ++i )
    {
        double w = dm[i];
        for ( int k = 0; k < i; ++k )
        {
            w -= M[i * d + k] * y[k];
        }
        y[i] = w / M[i * d + i];
        q += y[i] * y[i];
    }
    return q > 1.0; // K(s0) = 1 - q < 0
}

// Exact ellipsoid-ellipsoid overlap (criterion of Gilitschenski & Hanebeck 2014;
// K is convex on (0, 1); cf. the concave contact function of Perram & Wertheim 1985). With
// S = Sigma_B^{-1/2}, the symmetric eigendecomposition S Sigma_A S = P diag(l) P^T
// gives the generalized eigenpairs, v = P^T S (mu_A - mu_B), and the
// ellipsoids overlap iff min over s in [0,1] of
//   K(s) = 1 - s(1-s) * sum_i v_i^2 / (1 + s (l_i - 1))
// is nonnegative. Any s with K(s) < 0 certifies separation, so the
// minimization exits early on that evidence. Two cheap certificates run
// first: disjoint bounding boxes, and one evaluation of K at s0
// (ellipsoids_certified_disjoint). The eigenpairs are closed form for d = 2, 3,
// and K is minimized by a safeguarded Newton iteration (see overlap_from_eig).
namespace detail_ee {

// Generalized eigenpairs for the overlap function: with S = Sigma_B^{-1/2},
// l = eig(S Sigma_A S) and v = P^T S (mu_A - mu_B). Closed form for d = 2, 3
// (fixed-size computeDirect), dynamic otherwise.
template <int D>
inline void gen_eig_fixed( const EllipsoidRef& A, const EllipsoidRef& B, double* l, double* v )
{
    using Mat = Eigen::Matrix<double, D, D>;
    using Vec = Eigen::Matrix<double, D, 1>;
    const Mat QB = B.Q;
    const Mat QA = A.Q;
    const Vec lb = B.lambda.cwiseMax(0.0), la = A.lambda.cwiseMax(0.0);
    const Mat S  = QB * lb.cwiseSqrt().cwiseInverse().asDiagonal() * QB.transpose();
    Mat M = S * (QA * la.asDiagonal() * QA.transpose()) * S;
    M = 0.5 * (M + M.transpose());
    Eigen::SelfAdjointEigenSolver<Mat> es;
    es.computeDirect(M);
    const Vec dm = A.mu - B.mu;
    const Vec vv = es.eigenvectors().transpose() * (S * dm);
    for ( int i = 0; i < D; ++i )
    {
        l[i] = es.eigenvalues()(i);
        v[i] = vv(i);
    }
}

inline void gen_eig_dynamic( const EllipsoidRef& A, const EllipsoidRef& B, Eigen::VectorXd& l, Eigen::VectorXd& v )
{
    Eigen::MatrixXd S = B.Q * B.lambda.cwiseMax(0.0).cwiseSqrt().cwiseInverse().asDiagonal() * B.Q.transpose();
    Eigen::MatrixXd M = S * ellipsoid_sigma(A) * S;
    M = 0.5 * (M + M.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(M);
    if ( es.info() != Eigen::Success )
    {
        throw std::runtime_error("ellipsoid_tree::intersects(Ellipsoid, Ellipsoid): eigensolve failed");
    }
    l = es.eigenvalues();
    v = es.eigenvectors().transpose() * (S * (A.mu - B.mu));
}

// min over s in [0, 1] of K(s) = 1 - s(1-s) sum_i v_i^2 / (1 + s (l_i - 1)) >= 0 ?
// K is convex with K(0) = K(1) = 1, so a safeguarded Newton iteration on K'
// keeps a bracket [a, b] around the minimizer. It stops as soon as K(s) < 0
// (separated) or the tangent lower bound K(s) + min_{t in [a,b]} K'(s)(t - s)
// is nonnegative (overlap).
inline bool overlap_from_eig( const double* l, const double* v, int d )
{
    auto eval = [&]( double s, double& K, double& K1, double& K2 )
    {
        double f = 0.0, f1 = 0.0, f2 = 0.0;
        for ( int i = 0; i < d; ++i )
        {
            const double c   = l[i] - 1.0;
            const double den = 1.0 + s * c;
            const double t   = v[i] * v[i] / den;
            f  += t;
            f1 -= t * c / den;
            f2 += 2.0 * t * c * c / (den * den);
        }
        const double g = s * (1.0 - s), g1 = 1.0 - 2.0 * s;
        K  = 1.0 - g * f;
        K1 = -(g1 * f + g * f1);
        K2 = -(-2.0 * f + 2.0 * g1 * f1 + g * f2);
    };
    double a = 0.0, b = 1.0, s = 0.5, K = 1.0, K1 = 0.0, K2 = 0.0;
    for ( int it = 0; it < 100; ++it )
    {
        eval(s, K, K1, K2);
        if ( K < 0.0 )
        {
            return false;
        }
        if ( K + std::min(K1 * (a - s), K1 * (b - s)) >= 0.0 )
        {
            return true;
        }
        if ( K1 > 0.0 )
        {
            b = s;
        }
        else
        {
            a = s;
        }
        const double newton = (K2 > 0.0) ? s - K1 / K2 : -1.0;
        s = (newton > a && newton < b) ? newton : 0.5 * (a + b);
        if ( !(b - a > 1e-15) )
        {
            break;
        }
    }
    return K >= 0.0;
}

} // end namespace detail_ee

inline bool kernel( const EllipsoidRef& A, const EllipsoidRef& B )
{
    const int d = static_cast<int>(A.mu.size());
    // Disjoint bounding boxes (half-widths sqrt(sum_k Q_ik^2 lambda_k)), no allocation.
    for ( int i = 0; i < d; ++i )
    {
        double wa = 0.0, wb = 0.0;
        for ( int k = 0; k < d; ++k )
        {
            wa += A.Q(i, k) * A.Q(i, k) * std::max(A.lambda(k), 0.0);
            wb += B.Q(i, k) * B.Q(i, k) * std::max(B.lambda(k), 0.0);
        }
        if ( std::abs(A.mu(i) - B.mu(i)) > std::sqrt(wa) + std::sqrt(wb) )
        {
            return false;
        }
    }
    if ( d == 1 )
    {
        return true; // intervals: the box test is exact
    }
    if ( ellipsoids_certified_disjoint(A, B) )
    {
        return false;
    }
    if ( d > kMaxCertDim )
    {
        const Eigen::VectorXd u = B.mu - A.mu;
        if ( u.squaredNorm() > ellipsoid_support(A, u) + ellipsoid_support(B, u) )
        {
            return false;
        }
    }
    double l[3], v[3];
    if ( d == 2 )
    {
        detail_ee::gen_eig_fixed<2>(A, B, l, v);
        return detail_ee::overlap_from_eig(l, v, 2);
    }
    if ( d == 3 )
    {
        detail_ee::gen_eig_fixed<3>(A, B, l, v);
        return detail_ee::overlap_from_eig(l, v, 3);
    }
    Eigen::VectorXd ld, vd;
    detail_ee::gen_eig_dynamic(A, B, ld, vd);
    return detail_ee::overlap_from_eig(ld.data(), vd.data(), d);
}

// Closest point to mu in the simplex under the Sigma^{-1} metric, by face
// enumeration, vs 1; bounding-box reject first.
inline bool kernel( const EllipsoidRef& E, const SimplexRef& S )
{
    Eigen::VectorXd w = ellipsoid_half_widths(E);
    Eigen::VectorXd elo = E.mu - w;
    Eigen::VectorXd ehi = E.mu + w;
    Eigen::VectorXd slo = S.V.rowwise().minCoeff();
    Eigen::VectorXd shi = S.V.rowwise().maxCoeff();
    if ( !boxes_overlap(elo, ehi, slo, shi) )
    {
        return false;
    }
    return closest_point_in_simplex(E.mu, S.V, ellipsoid_sigma_inverse(E)).distance_squared <= 1.0;
}

// In whitened coordinates z = diag(lambda)^{-1/2} Q^T (x - mu) the ellipsoid
// is the unit ball; minimize ||z(t)||^2 over the segment in closed form.
inline bool kernel( const EllipsoidRef& E, const SegmentRef& S )
{
    const Eigen::VectorXd iw = E.lambda.cwiseSqrt().cwiseInverse();
    const Eigen::VectorXd w  = iw.cwiseProduct(E.Q.transpose() * (S.a - E.mu));
    const Eigen::VectorXd u  = iw.cwiseProduct(E.Q.transpose() * (S.b - S.a));
    return min_quadratic_on_unit_interval(w.squaredNorm(), u.dot(w), u.squaredNorm()) <= 1.0;
}

// min over the ellipsoid of normal . x = normal . mu - sqrt(normal^T Sigma normal).
inline bool kernel( const EllipsoidRef& E, const HalfspaceRef& H )
{
    return H.normal.dot(E.mu) - ellipsoid_support(E, H.normal) <= H.offset;
}

// ---- simplex cells ----

// Simplices A and B intersect iff some point is a convex combination of both
// vertex sets: exists alpha, beta >= 0 with sum(alpha) = sum(beta) = 1 and
// V_A alpha = V_B beta — a linear feasibility problem. Works for any vertex
// counts (arbitrary convex hulls of point sets), including lower-dimensional
// simplices, with the LP's epsilon-tolerance semantics.
inline bool kernel( const SimplexRef& A, const SimplexRef& B )
{
    Eigen::VectorXd alo = A.V.rowwise().minCoeff(), ahi = A.V.rowwise().maxCoeff();
    Eigen::VectorXd blo = B.V.rowwise().minCoeff(), bhi = B.V.rowwise().maxCoeff();
    if ( !boxes_overlap(alo, ahi, blo, bhi) )
    {
        return false; // cheap certificate of separation
    }
    const int d  = static_cast<int>(A.V.rows());
    const int KA = static_cast<int>(A.V.cols());
    const int KB = static_cast<int>(B.V.cols());

    Eigen::MatrixXd M = Eigen::MatrixXd::Zero(d + 2, KA + KB);
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(d + 2);
    M.topLeftCorner(d, KA)  = A.V;
    M.topRightCorner(d, KB) = -B.V;
    M.row(d).head(KA).setOnes();
    M.row(d + 1).tail(KB).setOnes();
    rhs(d)     = 1.0;
    rhs(d + 1) = 1.0;
    return linear_feasibility(M, rhs);
}

// Coordinate-interval feasibility for a full-dimensional simplex, else a
// tolerance-based 1D distance minimization.
inline bool kernel( const SimplexRef& S, const SegmentRef& seg )
{
    const int dim = static_cast<int>(S.V.rows());
    if ( S.V.cols() == dim + 1 )
    {
        // Affine coords along the segment are linear in t: intersect the
        // intervals where each coordinate is nonnegative.
        return with_affine_map(S, [&]( const auto& A, const auto& b )
        {
            return segment_affine_feasible(A * seg.a + b, A * (seg.b - seg.a));
        });
    }

    // Lower-dimensional simplex: distance from the segment to the simplex is
    // convex in t (distance to a convex set composed with an affine map), so
    // a 1D minimization is globally correct; membership within tolerance.
    const double tol  = membership_tolerance(S.V, seg.a);
    const double tol2 = tol * tol;
    auto dist2 = [&](double t)
    {
        Eigen::VectorXd x = seg.a + t * (seg.b - seg.a);
        return closest_point_in_simplex(x, S.V).distance_squared;
    };
    MinimizeScalarOptions opts;
    opts.stop_below = tol2;
    return minimize_scalar(dist2, 0.0, 1.0, opts).f <= tol2;
}

inline bool kernel( const SimplexRef& S, const HalfspaceRef& H )
{
    return (H.normal.transpose() * S.V).minCoeff() <= H.offset;
}

// ---- reversed argument orders (same kernel, so the verdict is identical) ----

inline bool kernel( const AABBRef& a, const PointRef& b )         { return kernel(b, a); }
inline bool kernel( const BallRef& a, const PointRef& b )         { return kernel(b, a); }
inline bool kernel( const EllipsoidRef& a, const PointRef& b )    { return kernel(b, a); }
inline bool kernel( const SimplexRef& a, const PointRef& b )      { return kernel(b, a); }
inline bool kernel( const SegmentRef& a, const PointRef& b )      { return kernel(b, a); }
inline bool kernel( const HalfspaceRef& a, const PointRef& b )    { return kernel(b, a); }
inline bool kernel( const BallRef& a, const AABBRef& b )          { return kernel(b, a); }
inline bool kernel( const EllipsoidRef& a, const AABBRef& b )     { return kernel(b, a); }
inline bool kernel( const SimplexRef& a, const AABBRef& b )       { return kernel(b, a); }
inline bool kernel( const SegmentRef& a, const AABBRef& b )       { return kernel(b, a); }
inline bool kernel( const HalfspaceRef& a, const AABBRef& b )     { return kernel(b, a); }
inline bool kernel( const EllipsoidRef& a, const BallRef& b )     { return kernel(b, a); }
inline bool kernel( const SimplexRef& a, const BallRef& b )       { return kernel(b, a); }
inline bool kernel( const SegmentRef& a, const BallRef& b )       { return kernel(b, a); }
inline bool kernel( const HalfspaceRef& a, const BallRef& b )     { return kernel(b, a); }
inline bool kernel( const SimplexRef& a, const EllipsoidRef& b )  { return kernel(b, a); }
inline bool kernel( const SegmentRef& a, const EllipsoidRef& b )  { return kernel(b, a); }
inline bool kernel( const HalfspaceRef& a, const EllipsoidRef& b ){ return kernel(b, a); }
inline bool kernel( const SegmentRef& a, const SimplexRef& b )    { return kernel(b, a); }
inline bool kernel( const HalfspaceRef& a, const SimplexRef& b )  { return kernel(b, a); }


// ---- building views from the public object types ----

/// An ellipsoid in principal axes, owning its data (built once per object or query).
struct EllipsoidEigen
{
    Eigen::VectorXd mu;     ///< Center.
    Eigen::MatrixXd Q;      ///< Eigenvectors of Sigma.
    Eigen::VectorXd lambda; ///< Eigenvalues of Sigma (scale included).
    EllipsoidRef ref() const { return EllipsoidRef{mu, Q, lambda}; }
};

/// Principal-axes form of E scaled by tau (Sigma <- tau^2 Sigma).
inline EllipsoidEigen ellipsoid_eigen( const Ellipsoid& E, double tau = 1.0 )
{
    SymmetricEigen es = symmetric_eigen(E.Sigma);
    if ( tau != 1.0 )
    {
        es.lambda *= tau * tau;
    }
    return EllipsoidEigen{E.mu, std::move(es.Q), std::move(es.lambda)};
}

template <class Fn> inline auto with_ref( const Point& P, double, Fn&& fn )     { return fn(PointRef{P.x}); }
template <class Fn> inline auto with_ref( const AABB& B, double, Fn&& fn )      { return fn(AABBRef{B.lo, B.hi}); }
template <class Fn> inline auto with_ref( const Ball& B, double, Fn&& fn )      { return fn(BallRef{B.center, B.radius}); }
template <class Fn> inline auto with_ref( const Simplex& S, double, Fn&& fn )   { return fn(SimplexRef{S.V, nullptr, nullptr}); }
template <class Fn> inline auto with_ref( const Segment& S, double, Fn&& fn )   { return fn(SegmentRef{S.a, S.b}); }
template <class Fn> inline auto with_ref( const Halfspace& H, double, Fn&& fn ) { return fn(HalfspaceRef{H.normal, H.offset}); }
template <class Fn> inline auto with_ref( const Ellipsoid& E, double tau, Fn&& fn )
{
    const EllipsoidEigen ee = ellipsoid_eigen(E, tau);
    return fn(ee.ref());
}

template <class T> struct is_shape : std::false_type {};
template <> struct is_shape<Point>     : std::true_type {};
template <> struct is_shape<AABB>      : std::true_type {};
template <> struct is_shape<Ball>      : std::true_type {};
template <> struct is_shape<Ellipsoid> : std::true_type {};
template <> struct is_shape<Simplex>   : std::true_type {};
template <> struct is_shape<Segment>   : std::true_type {};
template <> struct is_shape<Halfspace> : std::true_type {};

template <class A, class B>
struct is_shape_pair : std::integral_constant<bool, is_shape<A>::value && is_shape<B>::value
    && !(std::is_same<A, Segment>::value   && std::is_same<B, Segment>::value)
    && !(std::is_same<A, Halfspace>::value && std::is_same<B, Halfspace>::value)
    && !(std::is_same<A, Segment>::value   && std::is_same<B, Halfspace>::value)
    && !(std::is_same<A, Halfspace>::value && std::is_same<B, Segment>::value)> {};

} // end namespace detail


// ------------------------------------------------------------------
//  The public intersection table
// ------------------------------------------------------------------

/// Whether the closed sets A and B share a point.
///
/// A and B may be any of Point, AABB, Ball, Ellipsoid, Simplex, Segment,
/// Halfspace (a pair of query-only types is excluded), in either order. tau
/// scales every Ellipsoid argument about its center (Sigma <- tau^2 Sigma)
/// and does not affect other objects. The algorithm for each pair is listed
/// in the README's intersection table.
template <class A, class B,
          std::enable_if_t<detail::is_shape_pair<A, B>::value, int> = 0>
inline bool intersects( const A& a, const B& b, double tau = 1.0 )
{
    return detail::with_ref(a, tau, [&]( const auto& ra )
    {
        return detail::with_ref(b, tau, [&]( const auto& rb ) { return detail::kernel(ra, rb); });
    });
}

} // end namespace ellipsoid_tree
