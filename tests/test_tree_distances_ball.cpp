// SPDX-License-Identifier: MIT
#include "doctest/doctest.h"
#include "distance_tree_suites.hpp"

using namespace tree_test_support;

TEST_CASE("Ball nodes: closest/farthest (k) queries equal brute force for every leaf and query type")
{
    distance_queries_equal_brute_force<Ball>();
}

TEST_CASE("Ball nodes: distance batches, point overloads, empty and tiny trees")
{
    distance_batches_and_edge_cases<Ball>();
}

TEST_CASE("Ball nodes: closest_pair, farthest_pair and self_closest_pair equal brute force")
{
    pair_distances_equal_brute_force<Ball>();
}
