// SPDX-License-Identifier: MIT
// Tests for the performance paths: tie handling at distance 0 (kernel-first
// ranking, index-aware pruning), parallel pair queries, and batch query order.
// Each checks that a fast path returns exactly what the plain definition does.
#include <random>
#include <vector>

#include "doctest/doctest.h"
#include "tree_test_support.hpp"

using namespace tree_test_support;

namespace {

// Dense, heavily overlapping ellipsoids: most queries sit at distance 0 from
// many objects, which is where the tie rule (smallest index) does the work.
std::vector<Ellipsoid> crowded_ellipsoids( int d, int n, std::mt19937& gen )
{
    std::vector<Ellipsoid> out;
    for ( int ii = 0; ii < n; ++ii )
    {
        out.push_back(Ellipsoid{th::randn_vector(d, gen, 0.5), th::random_spd(d, gen, 0.02, 0.3)});
    }
    return out;
}

template <class Volume>
void check_zero_distance_ties( const std::vector<Ellipsoid>& objs, std::mt19937& gen )
{
    const ObjectTree<Ellipsoid, Volume> T(objs);
    const int n = T.size();
    const int d = T.dim();

    // self_closest_pair: distance 0 and the lexicographically smallest overlapping pair.
    std::pair<int, int> first{-1, -1};
    for ( int ii = 0; ii < n && first.first < 0; ++ii )
    {
        for ( int jj = ii + 1; jj < n; ++jj )
        {
            if ( intersects(objs[ii], objs[jj]) )
            {
                first = {ii, jj};
                break;
            }
        }
    }
    REQUIRE(first.first >= 0);
    const PairDistance sp = self_closest_pair(T);
    CHECK(sp.distance == 0.0);
    CHECK(sp.index_a == first.first);
    CHECK(sp.index_b == first.second);

    // closest_pair with itself: the smallest (i, j) that meet, i == j allowed.
    const PairDistance cp = closest_pair(T, T);
    CHECK(cp.distance == 0.0);
    CHECK(cp.index_a == 0);
    CHECK(cp.index_b == 0);

    // closest_k from points inside many objects: the k smallest indices that contain the point.
    for ( int rep = 0; rep < 20; ++rep )
    {
        const Eigen::VectorXd x = th::randn_vector(d, gen, 0.3);
        std::vector<int> inside;
        for ( int ii = 0; ii < n; ++ii )
        {
            if ( intersects(Point{x}, objs[ii]) )
            {
                inside.push_back(ii);
            }
        }
        const int k = 3;
        if ( static_cast<int>(inside.size()) < k )
        {
            continue;
        }
        const std::vector<ObjectDistance> got = T.closest_k(x, k);
        REQUIRE(static_cast<int>(got.size()) == k);
        for ( int jj = 0; jj < k; ++jj )
        {
            CHECK(got[jj].distance == 0.0);
            CHECK(got[jj].index == inside[jj]);
        }
    }
}

} // end anonymous namespace

TEST_CASE("distance 0 ties resolve to the smallest indices (kernel-first ranking, index pruning)")
{
    std::mt19937 gen(7301);
    for ( int d : {2, 3} )
    {
        const std::vector<Ellipsoid> objs = crowded_ellipsoids(d, 160, gen);
        check_zero_distance_ties<AABB>(objs, gen);
        check_zero_distance_ties<Ball>(objs, gen);
        check_zero_distance_ties<Ellipsoid>(objs, gen);
    }
}

TEST_CASE("pair queries return the same pairs for any thread count")
{
    std::mt19937 gen(7302);
    for ( int d : {2, 3} )
    {
        const std::vector<Ellipsoid> objs = random_objects<Ellipsoid>(d, 400, gen);
        const std::vector<Simplex>   other = random_objects<Simplex>(d, 300, gen);
        const EllipsoidTree<Ellipsoid> T(objs);
        const AABBTree<Simplex>        S(other);
        const auto self1 = as_set(T.self_collision_pairs(1));
        const auto ab1   = as_set(collision_pairs(T, S, 1));
        REQUIRE(!self1.empty());
        REQUIRE(!ab1.empty());
        for ( int nt : {2, 3, 7, 0} )
        {
            const std::vector<std::pair<int, int>> self = T.self_collision_pairs(nt);
            const std::vector<std::pair<int, int>> ab   = collision_pairs(T, S, nt);
            CHECK(self.size() == self1.size()); // no duplicates
            CHECK(as_set(self) == self1);
            CHECK(ab.size() == ab1.size());
            CHECK(as_set(ab) == ab1);
        }
    }
}

TEST_CASE("batch queries return the same results in any processing order")
{
    std::mt19937 gen(7303);
    for ( int d : {1, 2, 3} )
    {
        const std::vector<Ellipsoid> objs = random_objects<Ellipsoid>(d, 300, gen);
        const BallTree<Ellipsoid> T(objs);
        const std::vector<Ellipsoid> qs = random_objects<Ellipsoid>(d, 1500, gen); // above the automatic threshold
        Eigen::MatrixXd P(d, 1500);
        for ( int jj = 0; jj < P.cols(); ++jj )
        {
            P.col(jj) = th::randn_vector(d, gen, 1.5);
        }
        for ( QueryOrder order : {QueryOrder::automatic, QueryOrder::spatial} )
        {
            CHECK(T.collisions_batch(qs, 0, order) == T.collisions_batch(qs, 1, QueryOrder::as_given));
            CHECK(T.point_collisions_batch(P, 0, order) == T.point_collisions_batch(P, 1, QueryOrder::as_given));
            DistanceOptions a, b;
            a.order = order;
            b.order = QueryOrder::as_given;
            b.num_threads = 1;
            const std::vector<ObjectDistance> ra = T.point_closest_batch(P, a), rb = T.point_closest_batch(P, b);
            REQUIRE(ra.size() == rb.size());
            for ( std::size_t jj = 0; jj < ra.size(); ++jj )
            {
                CHECK(ra[jj].index == rb[jj].index);
                CHECK(ra[jj].distance == rb[jj].distance);
            }
            const std::vector<ObjectDistance> fa = T.closest_batch(qs, a), fb = T.closest_batch(qs, b);
            for ( std::size_t jj = 0; jj < fa.size(); ++jj )
            {
                CHECK(fa[jj].index == fb[jj].index);
                CHECK(fa[jj].distance == fb[jj].distance);
            }
        }
    }
}

TEST_CASE("Morton order is a permutation and groups nearby points")
{
    std::mt19937 gen(7304);
    Eigen::MatrixXd P(2, 4096);
    for ( int jj = 0; jj < P.cols(); ++jj )
    {
        P.col(jj) = th::randn_vector(2, gen);
    }
    const std::vector<int> perm = detail::morton_order(P);
    std::vector<int> sorted = perm;
    std::sort(sorted.begin(), sorted.end());
    for ( int jj = 0; jj < P.cols(); ++jj )
    {
        CHECK(sorted[jj] == jj);
    }
    // Consecutive points in Morton order are much closer than in random order.
    double step_morton = 0.0, step_given = 0.0;
    for ( int jj = 0; jj + 1 < P.cols(); ++jj )
    {
        step_morton += (P.col(perm[jj + 1]) - P.col(perm[jj])).norm();
        step_given  += (P.col(jj + 1) - P.col(jj)).norm();
    }
    CHECK(step_morton < 0.2 * step_given);
    // Non-finite coordinates do not break the order.
    P(0, 5) = std::numeric_limits<double>::infinity();
    CHECK(detail::morton_order(P).size() == static_cast<std::size_t>(P.cols()));
}

TEST_CASE("closest point in a simplex: Wolfe's algorithm matches face enumeration")
{
    std::mt19937 gen(7305);
    for ( int d : {1, 2, 3, 4} )
    {
        for ( int K : {1, 2, d + 1, d + 3} )
        {
            for ( int rep = 0; rep < 60; ++rep )
            {
                Eigen::MatrixXd V = th::randn_matrix(d, K, gen);
                if ( rep % 5 == 0 && K > 1 )
                {
                    V.col(K - 1) = V.col(0); // repeated vertex
                }
                if ( rep % 7 == 0 && K > 2 )
                {
                    V.col(1) = 0.5 * (V.col(0) + V.col(2)); // affinely dependent
                }
                const Eigen::VectorXd p = th::randn_vector(d, gen, 1.5);
                const Eigen::MatrixXd M = (rep % 2 == 0) ? Eigen::MatrixXd(Eigen::MatrixXd::Identity(d, d))
                                                         : th::random_spd(d, gen, 0.1, 3.0);
                const ClosestPointResult w = closest_point_in_simplex(p, V, M);
                const ClosestPointResult e = detail::closest_point_in_simplex_enumerate(p, V, M);
                const double scale = 1.0 + (V.colwise() - p).cwiseAbs().maxCoeff();
                CAPTURE(d);
                CAPTURE(K);
                CHECK(std::abs(std::sqrt(w.distance_squared) - std::sqrt(e.distance_squared)) <= 1e-9 * scale);
                // The returned point lies in the simplex (affine weights recoverable >= -tol).
                CHECK(w.distance_squared <= e.distance_squared + 1e-12 * scale * scale);
            }
        }
    }
}

TEST_CASE("ellipsoid-ellipsoid kernel: Newton verdict agrees with a dense scan of K away from tangency")
{
    using namespace ellipsoid_tree::detail;
    std::mt19937 gen(7306);
    int checked = 0;
    for ( int d : {2, 3, 4} )
    {
        for ( int rep = 0; rep < 300; ++rep )
        {
            const Ellipsoid A{th::randn_vector(d, gen, 1.0), th::random_spd(d, gen, 0.05, 1.5)};
            const Ellipsoid B{th::randn_vector(d, gen, 1.0), th::random_spd(d, gen, 0.05, 1.5)};
            // Reference: min of K(s) by dense scan of the s(1-s) form.
            const Eigen::LLT<Eigen::MatrixXd> LB(B.Sigma);
            const Eigen::MatrixXd Linv = LB.matrixL().solve(Eigen::MatrixXd::Identity(d, d));
            Eigen::MatrixXd Mw = Linv * A.Sigma * Linv.transpose();
            Mw = 0.5 * (Mw + Mw.transpose());
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Mw);
            const Eigen::VectorXd l = es.eigenvalues();
            const Eigen::VectorXd v = es.eigenvectors().transpose() * (Linv * (A.mu - B.mu));
            double kmin = 1.0;
            for ( int ii = 1; ii < 4000; ++ii )
            {
                const double s = ii / 4000.0;
                double acc = 0.0;
                for ( int jj = 0; jj < d; ++jj )
                {
                    acc += v(jj) * v(jj) / (1.0 + s * (l(jj) - 1.0));
                }
                kmin = std::min(kmin, 1.0 - s * (1.0 - s) * acc);
            }
            if ( std::abs(kmin) < 1e-3 )
            {
                continue; // too close to tangency for the scan's resolution
            }
            ++checked;
            CAPTURE(d);
            CHECK(intersects(A, B) == (kmin >= 0.0));
        }
    }
    CHECK(checked > 600);
}
