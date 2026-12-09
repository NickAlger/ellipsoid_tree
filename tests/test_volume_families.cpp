// SPDX-License-Identifier: MIT
#include "doctest/doctest.h"
#include "tree_test_support.hpp"
#include "ellipsoid_tree/detail/bounding_geometry.hpp"

#include <cmath>
#include <random>

using namespace tree_test_support;

namespace {

// Points of each leaf object: vertices, corners, axis endpoints and random boundary points.
std::vector<Eigen::VectorXd> sample_points( const Point& P, std::mt19937& ) { return {P.x}; }

std::vector<Eigen::VectorXd> sample_points( const AABB& B, std::mt19937& )
{
    const int d = static_cast<int>(B.lo.size());
    std::vector<Eigen::VectorXd> out;
    for ( int mask = 0; mask < (1 << d); ++mask )
    {
        Eigen::VectorXd x(d);
        for ( int kk = 0; kk < d; ++kk )
        {
            x(kk) = (mask & (1 << kk)) ? B.hi(kk) : B.lo(kk);
        }
        out.push_back(x);
    }
    return out;
}

std::vector<Eigen::VectorXd> sample_points( const Ball& B, std::mt19937& gen )
{
    const int d = static_cast<int>(B.center.size());
    std::vector<Eigen::VectorXd> out;
    for ( int ss = 0; ss < 40; ++ss )
    {
        Eigen::VectorXd u = th::randn_vector(d, gen);
        out.push_back(B.center + B.radius * u / u.norm());
    }
    return out;
}

std::vector<Eigen::VectorXd> sample_points( const Ellipsoid& E, std::mt19937& gen )
{
    const int d = static_cast<int>(E.mu.size());
    const Eigen::MatrixXd L = th::matrix_sqrt_spd(E.Sigma);
    std::vector<Eigen::VectorXd> out;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(E.Sigma);
    for ( int kk = 0; kk < d; ++kk )
    {
        const Eigen::VectorXd axis = std::sqrt(es.eigenvalues()(kk)) * es.eigenvectors().col(kk);
        out.push_back(E.mu + axis);
        out.push_back(E.mu - axis);
    }
    for ( int ss = 0; ss < 40; ++ss )
    {
        Eigen::VectorXd u = th::randn_vector(d, gen);
        out.push_back(E.mu + L * (u / u.norm()));
    }
    return out;
}

std::vector<Eigen::VectorXd> sample_points( const Simplex& S, std::mt19937& )
{
    std::vector<Eigen::VectorXd> out;
    for ( int kk = 0; kk < S.V.cols(); ++kk )
    {
        out.push_back(S.V.col(kk));
    }
    return out;
}

// Every sampled point of every leaf lies in the AABB and the volume of each of its ancestors.
template <class Leaf, class Volume>
void check_containment( const ObjectTree<Leaf, Volume>& T, std::mt19937& gen )
{
    const BVH<Volume>& H = T.bvh();
    std::vector<std::vector<Eigen::VectorXd>> samples(T.size());
    for ( int ii = 0; ii < T.size(); ++ii )
    {
        samples[ii] = sample_points(T.object(ii), gen);
    }
    int failures = 0;
    for ( int b = 0; b < H.num_nodes(); ++b )
    {
        const std::pair<int, int> range = H.leaf_range(b);
        for ( int k = range.first; k < range.second; ++k )
        {
            for ( const Eigen::VectorXd& x : samples[H.permutation()[k]] )
            {
                const bool in_box = (H.node_lo(b).array() <= x.array()).all() && (x.array() <= H.node_hi(b).array()).all();
                const bool in_vol = H.with_node_volume(b, [&]( const auto& v ) { return detail::kernel(detail::PointRef{x}, v); });
                failures += (in_box && in_vol) ? 0 : 1;
            }
        }
    }
    CHECK(failures == 0);
}

} // end anonymous namespace

#define ELLIPSOID_TREE_FIT_FAMILIES Ball, Ellipsoid

TEST_CASE_TEMPLATE("every leaf lies inside every ancestor's volume", Family, ELLIPSOID_TREE_FIT_FAMILIES)
{
    std::mt19937 gen(5101);
    for ( int d : {1, 2, 3, 5} )
    {
        for_each_leaf_type([&]( auto leaf_tag )
        {
            using Leaf = decltype(leaf_tag);
            const std::vector<Leaf> objs = random_objects<Leaf>(d, 90, gen);
            for ( FitMode mode : {FitMode::from_leaves, FitMode::from_children} )
            {
                for ( int iterations : {0, 30} )
                {
                    BuildOptions opts;
                    opts.fit = mode;
                    opts.shape_iterations = iterations;
                    CAPTURE(d);
                    CAPTURE(iterations);
                    CAPTURE(static_cast<int>(mode));
                    check_containment(ObjectTree<Leaf, Family>(objs, opts), gen);
                }
            }
        });
    }
}

TEST_CASE_TEMPLATE("containment holds across unit scales and for coincident points", Family, ELLIPSOID_TREE_FIT_FAMILIES)
{
    std::mt19937 gen(5102);
    for ( double unit : {1e-9, 1.0, 1e7} )
    {
        std::vector<Ellipsoid> ells = random_objects<Ellipsoid>(3, 60, gen);
        for ( Ellipsoid& E : ells )
        {
            E.mu = unit * E.mu + Eigen::VectorXd::Constant(3, 1e3 * unit); // offset from the origin
            E.Sigma *= unit * unit;
        }
        for ( FitMode mode : {FitMode::from_leaves, FitMode::from_children} )
        {
            for ( int iterations : {0, 30} )
            {
                BuildOptions opts;
                opts.fit = mode;
                opts.shape_iterations = iterations;
                check_containment(ObjectTree<Ellipsoid, Family>(ells, opts), gen);
            }
        }
    }

    // Many copies of the same point, and points at the origin: zero-size volumes
    Eigen::MatrixXd X = Eigen::MatrixXd::Zero(2, 20);
    X.rightCols(10).colwise() += Eigen::Vector2d(0.25, -1.0);
    {
        // Default padding: exact results, every leaf contained
        const ObjectTree<Point, Family> T(X);
        check_containment(T, gen);
        CHECK(T.collisions(Point{Eigen::Vector2d::Zero()}).size() == 10);
        CHECK(T.self_collision_pairs().size() == 2 * 45);
    }
    {
        // Padding off: a coincident point sits exactly on a fitted boundary, so
        // rounding may prune it; results never contain false hits.
        BuildOptions opts;
        opts.relative_padding = 0.0;
        const ObjectTree<Point, Family> T(X, opts);
        for ( int e : T.collisions(Point{Eigen::Vector2d::Zero()}) )
        {
            CHECK(e < 10);
        }
        CHECK(T.self_collision_pairs().size() <= 2 * 45);
    }
}

TEST_CASE("Ball family fits are tight")
{
    std::mt19937 gen(5103);
    const BallTree<Ball> T(random_objects<Ball>(3, 200, gen));
    const BVH<Ball>& H = T.bvh();
    for ( int b = 0; b < H.num_nodes(); ++b )
    {
        // Never larger than the box-centered ball: at most the half diagonal (plus padding)
        const double half_diag = 0.5 * (H.node_hi(b) - H.node_lo(b)).norm();
        CHECK(H.volume_store().radius(b) <= half_diag * (1.0 + 1e-6));
    }
    // A leaf ball's node volume is the ball itself (plus padding)
    for ( int b = 0; b < H.num_nodes(); ++b )
    {
        if ( !H.is_leaf(b) )
        {
            continue;
        }
        const Ball& B = T.object(H.external_index(b));
        CHECK((H.volume_store().center.col(b) - B.center).norm() < 1e-12);
        CHECK(H.volume_store().radius(b) == doctest::Approx(B.radius).epsilon(1e-6));
    }
}

TEST_CASE("trust_region_max: upper bound, tight against dense sampling")
{
    std::mt19937 gen(5104);
    for ( int rep = 0; rep < 40; ++rep )
    {
        const int d = 2 + (rep % 2);
        const Eigen::MatrixXd G = th::randn_matrix(d, d, gen) * (rep % 5 == 0 ? 0.0 : 1.0);
        const Eigen::VectorXd b = th::randn_vector(d, gen, rep % 7 == 0 ? 0.0 : 1.0);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(G.transpose() * G);
        const Eigen::VectorXd g = es.eigenvectors().transpose() * (G.transpose() * b);
        const double bound = detail::trust_region_max(b.squaredNorm(), g, es.eigenvalues());

        double sampled = 0.0;
        const int ns = (d == 2) ? 20000 : 60000;
        for ( int ss = 0; ss < ns; ++ss )
        {
            Eigen::VectorXd u = th::randn_vector(d, gen);
            u /= u.norm();
            sampled = std::max(sampled, (b + G * u).squaredNorm());
        }
        CHECK(bound >= sampled * (1.0 - 1e-12));
        CHECK(bound <= sampled * (1.0 + 2e-3) + 1e-12);
    }
}

TEST_CASE("farthest-point oracles: the argmax attains the value and beats every sample")
{
    std::mt19937 gen(5105);
    for ( int d : {1, 2, 3, 5} )
    {
        for_each_leaf_type([&]( auto leaf_tag )
        {
            using Leaf = decltype(leaf_tag);
            for ( const Leaf& obj : random_objects<Leaf>(d, 25, gen) )
            {
                const std::vector<Eigen::VectorXd> samples = sample_points(obj, gen);
                const Eigen::VectorXd c = th::randn_vector(d, gen);
                Eigen::HouseholderQR<Eigen::MatrixXd> qr(th::randn_matrix(d, d, gen));
                const Eigen::MatrixXd Q = qr.householderQ();
                Eigen::VectorXd inv_sqrt_gamma(d);
                for ( int kk = 0; kk < d; ++kk )
                {
                    inv_sqrt_gamma(kk) = std::exp(th::randn_vector(1, gen)(0));
                }
                const detail::Whitening W{c, Q, inv_sqrt_gamma};
                detail::with_ref(obj, 1.0, [&]( const auto& r )
                {
                    const detail::FarthestPoint fe = detail::farthest_point(r, c);
                    CHECK(fe.value == doctest::Approx((fe.x - c).squaredNorm()).epsilon(1e-9));
                    CHECK(fe.value <= detail::farthest_squared(r, c) * (1.0 + 1e-9) + 1e-300);
                    CHECK(detail::farthest_squared_cheap(r, c) >= fe.value * (1.0 - 1e-12));

                    const detail::FarthestPoint fm = detail::farthest_point_metric(r, W);
                    CHECK(fm.value == doctest::Approx(W.apply(fm.x - c).squaredNorm()).epsilon(1e-9));
                    CHECK(fm.value <= detail::farthest_metric(r, W) * (1.0 + 1e-9) + 1e-300);
                    CHECK(detail::farthest_metric_cheap(r, W) >= fm.value * (1.0 - 1e-12));
                    for ( const Eigen::VectorXd& x : samples )
                    {
                        CHECK(fe.value >= (x - c).squaredNorm() * (1.0 - 1e-9));
                        CHECK(fm.value >= W.apply(x - c).squaredNorm() * (1.0 - 1e-7));
                    }
                    return 0;
                });
            }
        });
    }
}
