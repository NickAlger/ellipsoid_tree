// SPDX-License-Identifier: MIT
#include "doctest/doctest.h"
#include "tree_test_support.hpp"

#include <random>

using namespace tree_test_support;

namespace {

// collision_pairs between two trees of the given families, for every pair of leaf types.
template <class FamilyA, class FamilyB>
void check_all_leaf_pairs( std::mt19937& gen )
{
    for ( int d : {2, 3} )
    {
        for_each_leaf_type([&]( auto tag_a )
        {
            using LA = decltype(tag_a);
            const ObjectTree<LA, FamilyA> A(random_objects<LA>(d, 70, gen));
            for_each_leaf_type([&]( auto tag_b )
            {
                using LB = decltype(tag_b);
                const ObjectTree<LB, FamilyB> B(random_objects<LB>(d, 60, gen));
                check_pairs(A, B);
            });
        });
    }
}

} // end anonymous namespace

TEST_CASE("collision_pairs equals brute force: AABB x AABB families")
{
    std::mt19937 gen(4001);
    check_all_leaf_pairs<AABB, AABB>(gen);
}

TEST_CASE("collision_pairs equals brute force: AABB x Ball families")
{
    std::mt19937 gen(4003);
    check_all_leaf_pairs<AABB, Ball>(gen);
    check_all_leaf_pairs<Ball, AABB>(gen);
}

TEST_CASE("collision_pairs equals brute force: Ball x Ball families")
{
    std::mt19937 gen(4004);
    check_all_leaf_pairs<Ball, Ball>(gen);
}

TEST_CASE("collision_pairs: empty trees and argument order")
{
    std::mt19937 gen(4002);
    const AABBTree<Ball> A(random_objects<Ball>(2, 50, gen));
    const AABBTree<Simplex> B(random_objects<Simplex>(2, 40, gen));
    const AABBTree<Ball> empty;
    CHECK(collision_pairs(A, empty).empty());
    CHECK(collision_pairs(empty, A).empty());

    std::set<std::pair<int, int>> ab = as_set(collision_pairs(A, B));
    std::set<std::pair<int, int>> ba_flipped;
    for ( const auto& pr : collision_pairs(B, A) )
    {
        ba_flipped.insert({pr.second, pr.first});
    }
    CHECK(ab == ba_flipped);
}
