// SPDX-License-Identifier: MIT
#include "doctest/doctest.h"
#include "tree_test_support.hpp"

#include <random>

using namespace tree_test_support;

TEST_CASE("collision_pairs equals brute force: Ellipsoid x AABB families")
{
    std::mt19937 gen(4101);
    check_all_leaf_pairs<Ellipsoid, AABB>(gen);
    check_all_leaf_pairs<AABB, Ellipsoid>(gen);
}

TEST_CASE("collision_pairs equals brute force: Ellipsoid x Ball families")
{
    std::mt19937 gen(4102);
    check_all_leaf_pairs<Ellipsoid, Ball>(gen);
    check_all_leaf_pairs<Ball, Ellipsoid>(gen);
}

TEST_CASE("collision_pairs equals brute force: Ellipsoid x Ellipsoid families")
{
    std::mt19937 gen(4103);
    check_all_leaf_pairs<Ellipsoid, Ellipsoid>(gen);
}
