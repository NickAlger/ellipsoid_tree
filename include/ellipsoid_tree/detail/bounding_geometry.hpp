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
#include <type_traits>
#include <Eigen/Eigenvalues>

#include "ellipsoid_tree/intersections.hpp"
#include "ellipsoid_tree/detail/minimize_scalar.hpp"

namespace ellipsoid_tree {
namespace detail {

// Solution of max_{||u|| <= 1} ||b + G u||^2 in the eigenbasis P of G^T G.
struct TrustRegionSolution
{
    double          bound;  // dual value: a certified upper bound on the maximum
    double          value;  // primal value at w (a lower bound)
    Eigen::VectorXd w;      // feasible maximizer estimate, u = P w, ||w|| = 1
};

// From b2 = ||b||^2, g = P^T G^T b and the eigenvalues D of G^T G. With
// refine, the multiplier from the 1D dual search is then polished to full
// precision by safeguarded Newton on the secular equation (for witness points).
inline TrustRegionSolution trust_region_solve( double b2, const Eigen::Ref<const Eigen::VectorXd>& g,
                                               const Eigen::Ref<const Eigen::VectorXd>& D, bool refine = false )
{
    const int n = static_cast<int>(g.size());
    int kmax = 0;
    const double dmax = std::max(D.maxCoeff(&kmax), 0.0);
    const double gn   = g.norm();
    Eigen::VectorXd w = Eigen::VectorXd::Zero(n);
    if ( gn == 0.0 )
    {
        w(kmax) = 1.0;
        return TrustRegionSolution{dmax + b2, b2 + D(kmax), w};
    }
    if ( !(dmax + gn > dmax) )
    {
        // g is below rounding next to the top curvature (b nearly in the null
        // space of G^T, e.g. a ball centered at the metric's center): the
        // search interval collapses, so use the triangle bound (||b|| + ||G||)^2.
        w(kmax) = (g(kmax) < 0.0) ? -1.0 : 1.0;
        const double r = std::sqrt(b2) + std::sqrt(dmax);
        return TrustRegionSolution{r * r, b2 + 2.0 * g(kmax) * w(kmax) + D(kmax), w};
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
    const MinimizeScalarResult res = minimize_scalar(phi, 0.0, 1.0);
    double bound = phi(1.0);
    if ( res.f < bound )
    {
        bound = res.f;
    }
    if ( !(bound < std::numeric_limits<double>::infinity()) )
    {
        const double r = std::sqrt(b2) + std::sqrt(dmax) + std::sqrt(b2 + dmax) * 1e-15;
        bound = r * r; // rounding pinned nu to an eigenvalue: fall back to the triangle bound
    }

    // Primal recovery: w_k = g_k / (nu - D_k), completed to the unit sphere
    // along the top eigenvector (the hard case) or normalized.
    double nu = dmax + ((res.x == res.x && std::isfinite(phi(res.x))) ? res.x : 1.0) * gn;
    if ( refine )
    {
        // F(nu) = sum g^2 / (nu - D)^2 - 1 is decreasing and convex on (dmax, inf), F(dmax + ||g||) <= 0.
        double lo = dmax, hi = dmax + gn;
        for ( int it = 0; it < 200; ++it )
        {
            double F = -1.0, dF = 0.0;
            for ( int kk = 0; kk < n; ++kk )
            {
                const double gap = nu - D(kk);
                if ( gap > 0.0 )
                {
                    const double q = g(kk) * g(kk) / (gap * gap);
                    F  += q;
                    dF -= 2.0 * q / gap;
                }
            }
            if ( F > 0.0 )
            {
                lo = nu;
            }
            else
            {
                hi = nu;
            }
            if ( F == 0.0 || !(hi > lo) )
            {
                break;
            }
            double tn = (dF < 0.0) ? nu - F / dF : 0.5 * (lo + hi);
            if ( !(tn > lo && tn < hi) )
            {
                tn = 0.5 * (lo + hi);
            }
            if ( tn == nu )
            {
                break;
            }
            nu = tn;
        }
        const double pr = phi((nu - dmax) / gn);
        if ( pr < bound )
        {
            bound = pr;
        }
    }
    for ( int kk = 0; kk < n; ++kk )
    {
        const double gap = nu - D(kk);
        w(kk) = (gap > 0.0) ? g(kk) / gap : 0.0;
    }
    const double nw2 = w.squaredNorm();
    if ( nw2 < 1.0 )
    {
        const double rest = nw2 - w(kmax) * w(kmax);
        w(kmax) = ((w(kmax) < 0.0) ? -1.0 : 1.0) * std::sqrt(std::max(0.0, 1.0 - rest));
    }
    else
    {
        w /= std::sqrt(nw2);
    }
    const double value = b2 + 2.0 * g.dot(w) + w.dot(D.cwiseProduct(w));
    return TrustRegionSolution{bound, value, w};
}

// max_{||u|| <= 1} ||b + G u||^2 (an upper bound; tight up to the 1D search).
inline double trust_region_max( double b2, const Eigen::Ref<const Eigen::VectorXd>& g,
                                const Eigen::Ref<const Eigen::VectorXd>& D )
{
    return trust_region_solve(b2, g, D).bound;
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
    Eigen::MatrixXd                   Cinv; // Q diag(inv_sqrt_gamma^2) Q^T

    Whitening( const Eigen::Ref<const Eigen::VectorXd>& c_, const Eigen::Ref<const Eigen::MatrixXd>& Q_,
               const Eigen::VectorXd& inv_sqrt_gamma_ )
        : c(c_), Q(Q_), inv_sqrt_gamma(inv_sqrt_gamma_),
          Cinv(Q_ * inv_sqrt_gamma_.cwiseAbs2().asDiagonal() * Q_.transpose())
    {
    }

    // (x - c)^T C^{-1} (x - c), without temporaries.
    double metric( const Eigen::Ref<const Eigen::VectorXd>& x ) const
    {
        const int d = static_cast<int>(c.size());
        double out = 0.0;
        for ( int jj = 0; jj < d; ++jj )
        {
            const double vj = x(jj) - c(jj);
            double row = 0.0;
            for ( int ii = 0; ii < d; ++ii )
            {
                row += Cinv(ii, jj) * (x(ii) - c(ii));
            }
            out += vj * row;
        }
        return std::max(out, 0.0);
    }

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

// ---- Farthest points (maximizers), for the Frank-Wolfe fits ----
//
// Each returns the primal value at its point and the point itself. Together
// with a cheap upper bound per item, the fits evaluate the exact maximizer
// only for items whose bound can beat the best value found so far.

struct FarthestPoint
{
    double          value; // squared distance (Euclidean or in the metric) of x from the center
    Eigen::VectorXd x;
};

// Euclidean (ball nodes)

inline FarthestPoint farthest_point( const PointRef& P, const Eigen::Ref<const Eigen::VectorXd>& c )
{
    return FarthestPoint{(P.x - c).squaredNorm(), P.x};
}

inline FarthestPoint farthest_point( const AABBRef& B, const Eigen::Ref<const Eigen::VectorXd>& c )
{
    Eigen::VectorXd x(B.lo.size());
    for ( int kk = 0; kk < x.size(); ++kk )
    {
        x(kk) = (std::abs(B.lo(kk) - c(kk)) > std::abs(B.hi(kk) - c(kk))) ? B.lo(kk) : B.hi(kk);
    }
    return FarthestPoint{(x - c).squaredNorm(), x};
}

inline FarthestPoint farthest_point( const BallRef& B, const Eigen::Ref<const Eigen::VectorXd>& c )
{
    Eigen::VectorXd dir = B.c - c;
    const double dn = dir.norm();
    if ( dn > 0.0 )
    {
        dir /= dn;
    }
    else
    {
        dir.setZero();
        dir(0) = 1.0;
    }
    const Eigen::VectorXd x = B.c + B.r * dir;
    return FarthestPoint{(x - c).squaredNorm(), x};
}

inline FarthestPoint farthest_point( const EllipsoidRef& E, const Eigen::Ref<const Eigen::VectorXd>& c )
{
    const Eigen::VectorXd b  = E.mu - c;
    const Eigen::VectorXd sq = E.lambda.cwiseMax(0.0).cwiseSqrt();
    const Eigen::VectorXd g  = sq.cwiseProduct(E.Q.transpose() * b);
    const TrustRegionSolution sol = trust_region_solve(b.squaredNorm(), g, E.lambda);
    const Eigen::VectorXd x = E.mu + E.Q * sq.cwiseProduct(sol.w);
    return FarthestPoint{(x - c).squaredNorm(), x};
}

inline FarthestPoint farthest_point( const SimplexRef& S, const Eigen::Ref<const Eigen::VectorXd>& c )
{
    int kk = 0;
    const double v = (S.V.colwise() - c).colwise().squaredNorm().maxCoeff(&kk);
    return FarthestPoint{v, S.V.col(kk)};
}

// Cheap upper bounds on the Euclidean farthest distance squared.
inline double farthest_squared_cheap( const PointRef& P, const Eigen::Ref<const Eigen::VectorXd>& c )   { return farthest_squared(P, c); }
inline double farthest_squared_cheap( const AABBRef& B, const Eigen::Ref<const Eigen::VectorXd>& c )    { return farthest_squared(B, c); }
inline double farthest_squared_cheap( const BallRef& B, const Eigen::Ref<const Eigen::VectorXd>& c )    { return farthest_squared(B, c); }
inline double farthest_squared_cheap( const SimplexRef& S, const Eigen::Ref<const Eigen::VectorXd>& c ) { return farthest_squared(S, c); }
inline double farthest_squared_cheap( const EllipsoidRef& E, const Eigen::Ref<const Eigen::VectorXd>& c )
{
    const double r = (E.mu - c).norm() + std::sqrt(std::max(E.lambda.maxCoeff(), 0.0));
    return r * r;
}

// In an ellipsoid's metric (ellipsoid nodes)

inline FarthestPoint farthest_point_metric( const PointRef& P, const Whitening& W )
{
    return FarthestPoint{W.apply(P.x - W.c).squaredNorm(), P.x};
}

inline FarthestPoint farthest_point_metric( const SimplexRef& S, const Whitening& W )
{
    FarthestPoint best{-1.0, Eigen::VectorXd()};
    for ( int kk = 0; kk < S.V.cols(); ++kk )
    {
        const double v = W.apply(S.V.col(kk) - W.c).squaredNorm();
        if ( v > best.value )
        {
            best = FarthestPoint{v, S.V.col(kk)};
        }
    }
    return best;
}

// A corner maximizes the convex quadratic: enumeration for d <= 8, else
// coordinate-flip ascent from the corner farthest per coordinate (a good
// point for the fit; containment never relies on it).
inline FarthestPoint farthest_point_metric( const AABBRef& B, const Whitening& W )
{
    const int d = static_cast<int>(B.lo.size());
    Eigen::VectorXd x(d);
    for ( int kk = 0; kk < d; ++kk )
    {
        x(kk) = (std::abs(B.lo(kk) - W.c(kk)) > std::abs(B.hi(kk) - W.c(kk))) ? B.lo(kk) : B.hi(kk);
    }
    if ( d <= 8 )
    {
        FarthestPoint best{-1.0, x};
        for ( int mask = 0; mask < (1 << d); ++mask )
        {
            for ( int kk = 0; kk < d; ++kk )
            {
                x(kk) = (mask & (1 << kk)) ? B.hi(kk) : B.lo(kk);
            }
            const double v = W.apply(x - W.c).squaredNorm();
            if ( v > best.value )
            {
                best = FarthestPoint{v, x};
            }
        }
        return best;
    }
    double v = W.apply(x - W.c).squaredNorm();
    for ( bool improved = true; improved; )
    {
        improved = false;
        for ( int kk = 0; kk < d; ++kk )
        {
            const double old = x(kk);
            x(kk) = (old == B.lo(kk)) ? B.hi(kk) : B.lo(kk);
            const double v2 = W.apply(x - W.c).squaredNorm();
            if ( v2 > v )
            {
                v = v2;
                improved = true;
            }
            else
            {
                x(kk) = old;
            }
        }
    }
    return FarthestPoint{v, x};
}

inline FarthestPoint farthest_point_metric( const BallRef& B, const Whitening& W )
{
    const Eigen::VectorXd b = W.apply(B.c - W.c);
    if ( B.r <= 0.0 )
    {
        return FarthestPoint{b.squaredNorm(), B.c};
    }
    const Eigen::VectorXd g = B.r * W.inv_sqrt_gamma.cwiseProduct(b);
    const Eigen::VectorXd D = (B.r * B.r) * W.inv_sqrt_gamma.cwiseAbs2();
    const TrustRegionSolution sol = trust_region_solve(b.squaredNorm(), g, D);
    const Eigen::VectorXd x = B.c + B.r * (W.Q * sol.w); // u = P w with P = Qc
    return FarthestPoint{W.apply(x - W.c).squaredNorm(), x};
}

// Calls fn(std::integral_constant<int, N>) with N = d for d = 2, 3 and
// N = Eigen::Dynamic otherwise: fixed-size temporaries in the hot loops of
// the shape refinements avoid heap allocation.
template <class Fn>
inline auto with_small_dim( int d, Fn&& fn )
{
    if ( d == 2 )
    {
        return fn(std::integral_constant<int, 2>{});
    }
    if ( d == 3 )
    {
        return fn(std::integral_constant<int, 3>{});
    }
    return fn(std::integral_constant<int, Eigen::Dynamic>{});
}

inline FarthestPoint farthest_point_metric( const EllipsoidRef& E, const Whitening& W )
{
    const int d = static_cast<int>(E.mu.size());
    return with_small_dim(d, [&]( auto N_ )
    {
        constexpr int N = decltype(N_)::value;
        using Vec = Eigen::Matrix<double, N, 1>;
        using Mat = Eigen::Matrix<double, N, N>;
        const Vec diff = E.mu - W.c;
        const Vec b    = W.inv_sqrt_gamma.cwiseProduct(W.Q.transpose() * diff);
        const Vec sq   = E.lambda.cwiseMax(0.0).cwiseSqrt();
        const Mat G    = W.inv_sqrt_gamma.asDiagonal() * (W.Q.transpose() * E.Q) * sq.asDiagonal();
        Mat M = G.transpose() * G;
        M = 0.5 * (M + M.transpose());
        Eigen::SelfAdjointEigenSolver<Mat> es(M);
        const Vec g = es.eigenvectors().transpose() * (G.transpose() * b);
        const Vec D = es.eigenvalues();
        const TrustRegionSolution sol = trust_region_solve(b.squaredNorm(), g, D);
        const Vec w = sol.w;
        const Eigen::VectorXd x = E.mu + E.Q * sq.cwiseProduct(es.eigenvectors() * w);
        return FarthestPoint{W.metric(x), x};
    });
}

// Support points: argmax over the object of u . x.

inline Eigen::VectorXd support_point( const PointRef& P, const Eigen::Ref<const Eigen::VectorXd>& ) { return P.x; }

inline Eigen::VectorXd support_point( const AABBRef& B, const Eigen::Ref<const Eigen::VectorXd>& u )
{
    return (u.array() >= 0.0).select(B.hi, B.lo);
}

inline Eigen::VectorXd support_point( const BallRef& B, const Eigen::Ref<const Eigen::VectorXd>& u )
{
    const double un = u.norm();
    return (un > 0.0) ? Eigen::VectorXd(B.c + (B.r / un) * u) : Eigen::VectorXd(B.c);
}

// mu + Sigma u / sqrt(u^T Sigma u), Sigma = Q diag(lambda) Q^T.
inline Eigen::VectorXd support_point( const EllipsoidRef& E, const Eigen::Ref<const Eigen::VectorXd>& u )
{
    const Eigen::VectorXd v  = E.lambda.cwiseMax(0.0).cwiseProduct(E.Q.transpose() * u);
    const double          nn = std::sqrt(std::max(u.dot(E.Q * v), 0.0));
    return (nn > 0.0) ? Eigen::VectorXd(E.mu + E.Q * v / nn) : Eigen::VectorXd(E.mu);
}

inline Eigen::VectorXd support_point( const SimplexRef& S, const Eigen::Ref<const Eigen::VectorXd>& u )
{
    int kk = 0;
    (u.transpose() * S.V).maxCoeff(&kk);
    return S.V.col(kk);
}

// Cheap upper bounds in the metric (no temporaries: evaluated for every item
// at every refinement step).
inline double farthest_metric_cheap( const PointRef& P, const Whitening& W ) { return W.metric(P.x); }
inline double farthest_metric_cheap( const SimplexRef& S, const Whitening& W )
{
    double best = 0.0;
    for ( int kk = 0; kk < S.V.cols(); ++kk )
    {
        best = std::max(best, W.metric(S.V.col(kk)));
    }
    return best;
}
// ||W (x - c)|| <= ||W (center - c)|| + sum_k halfwidth_k ||W e_k||, ||W e_k||^2 = Cinv_kk
inline double farthest_metric_cheap( const AABBRef& B, const Whitening& W )
{
    const int d = static_cast<int>(B.lo.size());
    double r2c = 0.0, spread = 0.0;
    for ( int jj = 0; jj < d; ++jj )
    {
        const double vj = 0.5 * (B.lo(jj) + B.hi(jj)) - W.c(jj);
        double row = 0.0;
        for ( int ii = 0; ii < d; ++ii )
        {
            row += W.Cinv(ii, jj) * (0.5 * (B.lo(ii) + B.hi(ii)) - W.c(ii));
        }
        r2c    += vj * row;
        spread += 0.5 * (B.hi(jj) - B.lo(jj)) * std::sqrt(std::max(W.Cinv(jj, jj), 0.0));
    }
    const double r = std::sqrt(std::max(r2c, 0.0)) + spread;
    return r * r;
}
inline double farthest_metric_cheap( const BallRef& B, const Whitening& W )
{
    const double r = std::sqrt(W.metric(B.c)) + B.r * W.inv_sqrt_gamma.maxCoeff();
    return r * r;
}
// ||b + G u|| <= ||b|| + ||G||_F, ||G||_F^2 = sum_k lambda_k q_k^T Cinv q_k: near-exact
// for thin ellipsoids; also <= sqrt(lambda_max) max(inv_sqrt_gamma).
inline double farthest_metric_cheap( const EllipsoidRef& E, const Whitening& W )
{
    const int d = static_cast<int>(E.mu.size());
    double frob2 = 0.0, lmax = 0.0;
    for ( int kk = 0; kk < d; ++kk )
    {
        const double lk = std::max(E.lambda(kk), 0.0);
        lmax = std::max(lmax, lk);
        double q = 0.0;
        for ( int jj = 0; jj < d; ++jj )
        {
            double row = 0.0;
            for ( int ii = 0; ii < d; ++ii )
            {
                row += W.Cinv(ii, jj) * E.Q(ii, kk);
            }
            q += E.Q(jj, kk) * row;
        }
        frob2 += lk * q;
    }
    const double spread = std::min(std::sqrt(std::max(frob2, 0.0)), std::sqrt(lmax) * W.inv_sqrt_gamma.maxCoeff());
    const double r = std::sqrt(W.metric(E.mu)) + spread;
    return r * r;
}

} // end namespace detail
} // end namespace ellipsoid_tree
