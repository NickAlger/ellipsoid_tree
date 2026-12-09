// SPDX-License-Identifier: MIT
#pragma once

// Distance-query suites, run once per node family (test_tree_distances_<family>.cpp).
//
// The reference is a brute-force loop over every object with the same
// pairwise routine on the same views: rank by (distance, index) with the
// polish off, keep the k best, then polish them. Tree results must equal it
// exactly: same indices, same distances, same points.

#include <algorithm>
#include <random>

#include "tree_test_support.hpp"

namespace tree_test_support {

template <bool Far, class RA, class RB>
DistanceResult pairwise( const RA& a, const RB& b, const DistanceOptions& opts )
{
    if constexpr ( Far )
    {
        return detail::farthest(a, b, opts);
    }
    else
    {
        return detail::closest(a, b, opts);
    }
}

template <bool Far, class Tree, class Query>
std::vector<ObjectDistance> brute_nearest( const Tree& T, const Query& q, int k, const DistanceOptions& opts )
{
    DistanceOptions raw = opts;
    raw.polish = false;
    return detail::with_ref(q, 1.0, [&]( const auto& qr )
    {
        std::vector<std::pair<double, int>> all;
        for ( int e = 0; e < T.size(); ++e )
        {
            const DistanceResult r = T.with_leaf_ref(e, [&]( const auto& lr ) { return pairwise<Far>(qr, lr, raw); });
            all.emplace_back(Far ? -r.distance : r.distance, e);
        }
        std::sort(all.begin(), all.end());
        std::vector<ObjectDistance> out;
        for ( int i = 0; i < std::min<int>(k, static_cast<int>(all.size())); ++i )
        {
            const int e = all[i].second;
            DistanceResult r = T.with_leaf_ref(e, [&]( const auto& lr ) { return pairwise<Far>(qr, lr, opts); });
            out.push_back(ObjectDistance{e, r.distance, r.bound, r.a_point, r.b_point});
        }
        return out;
    });
}

inline void check_same( const ObjectDistance& got, const ObjectDistance& want )
{
    CHECK(got.index == want.index);
    CHECK(got.distance == want.distance);
    CHECK(got.bound == want.bound);
    CHECK(got.query_point == want.query_point);
    CHECK(got.object_point == want.object_point);
}

template <class Tree, class Query>
void check_distance_query( const Tree& T, const Query& q, std::mt19937& )
{
    using Leaf = typename Tree::leaf_type;
    const DistanceOptions opts;
    const std::vector<ObjectDistance> want = brute_nearest<false>(T, q, 4, opts);
    const std::vector<ObjectDistance> got  = T.closest_k(q, 4, opts);
    REQUIRE(got.size() == want.size());
    for ( std::size_t i = 0; i < got.size(); ++i )
    {
        check_same(got[i], want[i]);
    }
    check_same(T.closest(q), want.front());
    CHECK(T.closest(q).bound <= T.closest(q).distance);

    if constexpr ( detail::is_farthest_pair<Query, Leaf>::value )
    {
        const std::vector<ObjectDistance> fwant = brute_nearest<true>(T, q, 3, opts);
        const std::vector<ObjectDistance> fgot  = T.farthest_k(q, 3, opts);
        REQUIRE(fgot.size() == fwant.size());
        for ( std::size_t i = 0; i < fgot.size(); ++i )
        {
            check_same(fgot[i], fwant[i]);
        }
        check_same(T.farthest(q), fwant.front());
        CHECK(T.farthest(q).bound >= T.farthest(q).distance);
    }
}

template <class Family>
void distance_queries_equal_brute_force()
{
    std::mt19937 gen(4001);
    for ( int d : {2, 3} )
    {
        for_each_leaf_type([&]( auto leaf_tag )
        {
            using Leaf = decltype(leaf_tag);
            const std::vector<Leaf> objs = random_objects<Leaf>(d, 70, gen);
            for ( const BuildOptions& bopts : option_variants() )
            {
                const ObjectTree<Leaf, Family> T(objs, bopts);
                for_each_query_type([&]( auto query_tag )
                {
                    using Query = decltype(query_tag);
                    for ( int qq = 0; qq < 3; ++qq )
                    {
                        check_distance_query(T, random_object<Query>(d, gen, 2.0), gen);
                    }
                });
                // A query inside an object: distance 0 to it
                check_distance_query(T, Point{center(T.object(5))}, gen);
                CHECK(T.closest(Point{center(T.object(5))}).distance == 0.0);
            }
        });
    }
}

// Batches equal single queries; raw point overloads equal Point queries; empty and tiny trees.
template <class Family>
void distance_batches_and_edge_cases()
{
    std::mt19937 gen(4002);
    const std::vector<Ellipsoid> objs = random_objects<Ellipsoid>(2, 50, gen);
    const ObjectTree<Ellipsoid, Family> T(objs);
    std::vector<Ball> qs;
    Eigen::MatrixXd pts(2, 6);
    for ( int i = 0; i < 6; ++i )
    {
        qs.push_back(random_object<Ball>(2, gen, 2.0));
        pts.col(i) = random_object<Point>(2, gen).x * 3.0;
    }
    DistanceOptions opts;
    opts.num_threads = 2;
    const std::vector<ObjectDistance> cb = T.closest_batch(qs, opts);
    const std::vector<ObjectDistance> fb = T.farthest_batch(qs, opts);
    const std::vector<ObjectDistance> pc = T.point_closest_batch(pts, opts);
    const std::vector<ObjectDistance> pf = T.point_farthest_batch(pts, opts);
    for ( int i = 0; i < 6; ++i )
    {
        check_same(cb[i], T.closest(qs[i]));
        check_same(fb[i], T.farthest(qs[i]));
        check_same(pc[i], T.closest(Eigen::VectorXd(pts.col(i))));
        check_same(pf[i], T.farthest(Point{pts.col(i)}));
    }
    // k larger than the tree
    CHECK(T.closest_k(qs[0], 80).size() == 50);

    const ObjectTree<Ellipsoid, Family> empty(std::vector<Ellipsoid>{});
    CHECK(empty.closest(qs[0]).index == -1);
    CHECK(empty.closest(qs[0]).distance == std::numeric_limits<double>::infinity());
    CHECK(empty.farthest(qs[0]).index == -1);
    CHECK(empty.closest_k(qs[0], 3).empty());
    CHECK(self_closest_pair(empty).index_a == -1);
    const ObjectTree<Ellipsoid, Family> one(std::vector<Ellipsoid>{objs[0]});
    CHECK(one.closest(qs[0]).index == 0);
    CHECK(self_closest_pair(one).index_a == -1);
    CHECK(closest_pair(one, empty).index_a == -1);
}

template <bool Far, bool Self, class TA, class TB>
PairDistance brute_pair( const TA& A, const TB& B, const DistanceOptions& opts )
{
    DistanceOptions raw = opts;
    raw.polish = false;
    std::tuple<double, int, int> best(std::numeric_limits<double>::infinity(), -1, -1);
    for ( int i = 0; i < A.size(); ++i )
    {
        for ( int j = Self ? i + 1 : 0; j < B.size(); ++j )
        {
            const DistanceResult r = A.with_leaf_ref(i, [&]( const auto& ra )
            {
                return B.with_leaf_ref(j, [&]( const auto& rb ) { return pairwise<Far>(ra, rb, raw); });
            });
            best = std::min(best, std::make_tuple(Far ? -r.distance : r.distance, i, j));
        }
    }
    const int i = std::get<1>(best);
    const int j = std::get<2>(best);
    const DistanceResult r = A.with_leaf_ref(i, [&]( const auto& ra )
    {
        return B.with_leaf_ref(j, [&]( const auto& rb ) { return pairwise<Far>(ra, rb, opts); });
    });
    return PairDistance{i, j, r.distance, r.bound, r.a_point, r.b_point};
}

inline void check_same_pair( const PairDistance& got, const PairDistance& want )
{
    CHECK(got.index_a == want.index_a);
    CHECK(got.index_b == want.index_b);
    CHECK(got.distance == want.distance);
    CHECK(got.bound == want.bound);
    CHECK(got.point_a == want.point_a);
    CHECK(got.point_b == want.point_b);
}

// Pairs from tree A against trees of every leaf type. (A function template
// rather than nested generic lambdas: GCC 13 mis-evaluates `if constexpr` on
// an outer generic lambda's type alias inside an inner one.)
template <class LA, class Family>
void pair_distances_from( const ObjectTree<LA, Family>& A, int d, std::mt19937& gen, int& farthest_checked,
                          const BuildOptions& bopts )
{
    for_each_leaf_type([&]( auto tag_b )
    {
        using LB = decltype(tag_b);
        // Spread apart so the closest pair is not a trivial overlap
        const ObjectTree<LB, AABB> B(random_objects<LB>(d, 35, gen, 3.0), bopts);
        check_same_pair(closest_pair(A, B), brute_pair<false, false>(A, B, DistanceOptions()));
        if constexpr ( detail::is_farthest_pair<LA, LB>::value )
        {
            check_same_pair(farthest_pair(A, B), brute_pair<true, false>(A, B, DistanceOptions()));
            ++farthest_checked;
        }
    });
}

// closest_pair / farthest_pair / self_closest_pair against brute force over all leaf pairs.
template <class Family>
void pair_distances_equal_brute_force()
{
    std::mt19937 gen(4003);
    int farthest_checked = 0;
    for ( int leaf_size : {1, 5} ) // one object per leaf node, and several
    {
        BuildOptions bopts;
        bopts.leaf_size = leaf_size;
        for ( int d : {2, 3} )
        {
            for_each_leaf_type([&]( auto tag_a )
            {
                using LA = decltype(tag_a);
                const ObjectTree<LA, Family> A(random_objects<LA>(d, 40, gen), bopts);
                check_same_pair(self_closest_pair(A), brute_pair<false, true>(A, A, DistanceOptions()));
                pair_distances_from(A, d, gen, farthest_checked, bopts);
            });
        }
    }
    // every leaf pair but AABB-Ellipsoid (twice) and Ellipsoid-Ellipsoid, for both leaf sizes
    CHECK(farthest_checked == 2 * 2 * (25 - 3));
}

} // namespace tree_test_support
