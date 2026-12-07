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

// ---- First and second moments (uniform distribution on the set) ----

// Mean m and covariance S of each leaf type.
inline void moments( const PointRef& P, Eigen::VectorXd& m, Eigen::MatrixXd& S )
{
    m = P.x;
    S.setZero(P.x.size(), P.x.size());
}

inline void moments( const AABBRef& B, Eigen::VectorXd& m, Eigen::MatrixXd& S )
{
    m = 0.5 * (B.lo + B.hi);
    S = ((B.hi - B.lo).array().square() / 12.0).matrix().asDiagonal();
}

inline void moments( const BallRef& B, Eigen::VectorXd& m, Eigen::MatrixXd& S )
{
    const int d = static_cast<int>(B.c.size());
    m = B.c;
    S = (B.r * B.r / (d + 2.0)) * Eigen::MatrixXd::Identity(d, d);
}

inline void moments( const EllipsoidRef& E, Eigen::VectorXd& m, Eigen::MatrixXd& S )
{
    const int d = static_cast<int>(E.mu.size());
    m = E.mu;
    S = ellipsoid_sigma(E) / (d + 2.0);
}

// Uniform measure on the K-vertex simplex: E[x x^T] = (sum v v^T + s s^T) / (K (K+1)).
inline void moments( const SimplexRef& S_, Eigen::VectorXd& m, Eigen::MatrixXd& S )
{
    const double K = static_cast<double>(S_.V.cols());
    m = S_.V.rowwise().mean();
    // Centered at m for accuracy: with W = V - m 1^T, sum_k w_k = 0, so
    // Cov = W W^T / (K (K+1)).
    const Eigen::MatrixXd W = S_.V.colwise() - m;
    S = (W * W.transpose()) / (K * (K + 1.0));
}

// ---- Farthest point in an ellipsoid's metric (ellipsoid nodes) ----
//
// max over the leaf of (x - c)^T C^{-1} (x - c) with C = Qc diag(gamma) Qc^T;
// in whitened coordinates w(v) = gamma^{-1/2} .* (Qc^T v) this is ||w(x - c)||^2.

struct Whitening
{
    Eigen::Ref<const Eigen::VectorXd> c;
    Eigen::Ref<const Eigen::MatrixXd> Q;
    Eigen::VectorXd                   inv_sqrt_gamma;

    Eigen::VectorXd apply( const Eigen::Ref<const Eigen::VectorXd>& v ) const
    {
        return inv_sqrt_gamma.cwiseProduct(Q.transpose() * v);
    }
};

inline double farthest_metric( const PointRef& P, const Whitening& W )
{
    return W.apply(P.x - W.c).squaredNorm();
}

inline double farthest_metric( const SimplexRef& S, const Whitening& W )
{
    double best = 0.0;
    for ( int kk = 0; kk < S.V.cols(); ++kk )
    {
        best = std::max(best, W.apply(S.V.col(kk) - W.c).squaredNorm());
    }
    return best;
}

// A convex function is maximized at a corner: exact by enumeration in low
// dimension; above that, the triangle-inequality bound
// (||w(m - c)|| + sum_k h_k ||w(e_k)||)^2.
inline double farthest_metric( const AABBRef& B, const Whitening& W )
{
    const int d = static_cast<int>(B.lo.size());
    if ( d <= 8 )
    {
        double best = 0.0;
        Eigen::VectorXd x(d);
        for ( int mask = 0; mask < (1 << d); ++mask )
        {
            for ( int kk = 0; kk < d; ++kk )
            {
                x(kk) = (mask & (1 << kk)) ? B.hi(kk) : B.lo(kk);
            }
            best = std::max(best, W.apply(x - W.c).squaredNorm());
        }
        return best;
    }
    double r = W.apply(0.5 * (B.lo + B.hi) - W.c).norm();
    for ( int kk = 0; kk < d; ++kk )
    {
        r += 0.5 * (B.hi(kk) - B.lo(kk)) * W.inv_sqrt_gamma.cwiseProduct(W.Q.row(kk).transpose()).norm();
    }
    return r * r;
}

// x = c_i + r u, ||u|| <= 1: b = w(c_i - c), G = r W, G^T G = Qc diag(r^2 / gamma) Qc^T,
// so P = Qc, D = r^2 / gamma, g = r gamma^{-1/2} .* b.
inline double farthest_metric( const BallRef& B, const Whitening& W )
{
    const Eigen::VectorXd b = W.apply(B.c - W.c);
    if ( B.r <= 0.0 )
    {
        return b.squaredNorm();
    }
    const Eigen::VectorXd g = B.r * W.inv_sqrt_gamma.cwiseProduct(b);
    const Eigen::VectorXd D = (B.r * B.r) * W.inv_sqrt_gamma.cwiseAbs2();
    return trust_region_max(b.squaredNorm(), g, D);
}

// x = mu + Q_i diag(lambda_i)^{1/2} u: b = w(mu - c), G = W Q_i diag(lambda_i)^{1/2};
// one d x d symmetric eigensolve of G^T G.
inline double farthest_metric( const EllipsoidRef& E, const Whitening& W )
{
    const int d = static_cast<int>(E.mu.size());
    const Eigen::VectorXd b = W.apply(E.mu - W.c);
    Eigen::MatrixXd G(d, d);
    for ( int kk = 0; kk < d; ++kk )
    {
        G.col(kk) = std::sqrt(std::max(E.lambda(kk), 0.0)) * W.apply(E.Q.col(kk));
    }
    Eigen::MatrixXd M = G.transpose() * G;
    M = 0.5 * (M + M.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(M);
    const Eigen::VectorXd g = es.eigenvectors().transpose() * (G.transpose() * b);
    return trust_region_max(b.squaredNorm(), g, es.eigenvalues());
}

} // end namespace detail
} // end namespace ellipsoid_tree
