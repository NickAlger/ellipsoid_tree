// SPDX-License-Identifier: MIT
#include "doctest/doctest.h"
#include "tree_test_support.hpp"

#include <random>

using namespace tree_test_support;

TEST_CASE("collision_pairs equals brute force: Ellipsoid x Ellipsoid node families, every leaf-type pair")
{
    std::mt19937 gen(4022);
    check_all_leaf_pairs<Ellipsoid, Ellipsoid>(gen);
}
