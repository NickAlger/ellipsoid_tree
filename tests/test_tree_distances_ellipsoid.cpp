// SPDX-License-Identifier: MIT
#include "doctest/doctest.h"
#include "distance_tree_suites.hpp"

using namespace tree_test_support;

TEST_CASE("Ellipsoid nodes: closest/farthest (k) queries equal brute force for every leaf and query type")
{
    distance_queries_equal_brute_force<Ellipsoid>();
}

TEST_CASE("Ellipsoid nodes: distance batches, point overloads, empty and tiny trees")
{
    distance_batches_and_edge_cases<Ellipsoid>();
}

TEST_CASE("Ellipsoid nodes: closest_pair, farthest_pair and self_closest_pair equal brute force")
{
    pair_distances_equal_brute_force<Ellipsoid>();
}
