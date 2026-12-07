// SPDX-License-Identifier: MIT
#include "doctest/doctest.h"
#include "tree_test_support.hpp"

#include <random>

using namespace tree_test_support;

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
