#pragma once
// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree

// Geometry for fitting bounding volumes to leaf objects: farthest-point
// (containment) oracles in the Euclidean metric for ball nodes, and in an
// ellipsoid's metric for ellipsoid nodes, plus first and second moments for
// moment-matched ellipsoid shapes.
//
// The convex-maximization oracles reduce to the trust-region problem
//   max_{||u|| <= 1} ||b + G u||^2 .
// With G^T G = P diag(D) P^T and g = P^T G^T b, its Lagrangian dual is
//   phi(nu) = nu + ||b||^2 + sum_k g_k^2 / (nu - D_k),   nu > max D,
// convex in nu. Every nu gives an upper bound (weak duality) and the minimum
// equals the maximum (strong duality holds for this problem), so a 1D search
// that stops early still returns a valid containment radius — never too small.

#include <algorithm>
#include <cmath>
#include <limits>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include "ellipsoid_tree/intersections.hpp"
#include "ellipsoid_tree/detail/minimize_scalar.hpp"

namespace ellipsoid_tree {
namespace detail {

// max_{||u|| <= 1} ||b + G u||^2 from b2 = ||b||^2, g = P^T G^T b and the
// eigenvalues D of G^T G (an upper bound; tight up to the 1D search).
inline double trust_region_max( double b2, const Eigen::Ref<const Eigen::VectorXd>& g,
                                const Eigen::Ref<const Eigen::VectorXd>& D )
{
    const double dmax = std::max(D.maxCoeff(), 0.0);
    const double gn   = g.norm();
    if ( gn == 0.0 )
    {
        return dmax + b2;
    }
    // The minimizer satisfies sum g^2 / (nu - D)^2 = 1, so nu* - dmax <= ||g||:
    // search nu = dmax + s ||g||, s in (0, 1] (scale-free).
    auto phi = [&]( double s )
    {
        const double nu = dmax + s * gn;
        double acc = nu + b2;
        for ( int kk = 0; kk < g.size(); ++kk )
        {
            const double gap = nu - D(kk);
            if ( !(gap > 0.0) )
            {
                return std::numeric_limits<double>::infinity();
            }
            acc += g(kk) * g(kk) / gap;
        }
        return acc;
    };
    const double best = minimize_scalar(phi, 0.0, 1.0).f;
    return std::min(best, phi(1.0));
}

// ---- Euclidean farthest distance squared from c (ball nodes) ----

inline double farthest_squared( const PointRef& P, const Eigen::Ref<const Eigen::VectorXd>& c )
{
    return (P.x - c).squaredNorm();
}

inline double farthest_squared( const AABBRef& B, const Eigen::Ref<const Eigen::VectorXd>& c )
{
    return (B.lo - c).cwiseAbs().cwiseMax((B.hi - c).cwiseAbs()).squaredNorm();
}

inline double farthest_squared( const BallRef& B, const Eigen::Ref<const Eigen::VectorXd>& c )
{
    const double r = (B.c - c).norm() + B.r;
    return r * r;
}

// x = mu + Q diag(lambda)^{1/2} u: b = mu - c, G = Q diag(lambda)^{1/2},
// G^T G = diag(lambda) (P = I), g = diag(lambda)^{1/2} Q^T (mu - c).
inline double farthest_squared( const EllipsoidRef& E, const Eigen::Ref<const Eigen::VectorXd>& c )
{
    const Eigen::VectorXd b = E.mu - c;
    const Eigen::VectorXd g = E.lambda.cwiseMax(0.0).cwiseSqrt().cwiseProduct(E.Q.transpose() * b);
    return trust_region_max(b.squaredNorm(), g, E.lambda);
}

inline double farthest_squared( const SimplexRef& S, const Eigen::Ref<const Eigen::VectorXd>& c )
{
    return (S.V.colwise() - c).colwise().squaredNorm().maxCoeff();
}

} // end namespace detail
} // end namespace ellipsoid_tree
