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
