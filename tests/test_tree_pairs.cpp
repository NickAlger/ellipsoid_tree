// SPDX-License-Identifier: MIT
#include "doctest/doctest.h"
#include "tree_test_support.hpp"

#include <random>

using namespace tree_test_support;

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
