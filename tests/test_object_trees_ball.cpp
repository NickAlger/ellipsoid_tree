// SPDX-License-Identifier: MIT
#include "doctest/doctest.h"
#include "object_tree_suites.hpp"

using namespace tree_test_support;

TEST_CASE("Ball nodes: tree queries equal brute force for every leaf and query type")
{
    queries_equal_brute_force<Ball>();
}

TEST_CASE("Ball nodes: tree queries without padding agree on generic data")
{
    queries_without_padding<Ball>();
}

TEST_CASE("Ball nodes: exactly tangent configurations are found")
{
    tangent_configurations<Ball>();
}

TEST_CASE("Ball nodes: rescale matches a fresh build at the new scale")
{
    rescale_matches_fresh_build<Ball>();
}
