// SPDX-License-Identifier: MIT
#include "doctest/doctest.h"
#include "object_tree_suites.hpp"

using namespace tree_test_support;

TEST_CASE("Ellipsoid nodes: tree queries equal brute force for every leaf and query type")
{
    queries_equal_brute_force<Ellipsoid>();
}

TEST_CASE("Ellipsoid nodes: tree queries without padding agree on generic data")
{
    queries_without_padding<Ellipsoid>();
}

TEST_CASE("Ellipsoid nodes: exactly tangent configurations are found")
{
    tangent_configurations<Ellipsoid>();
}

TEST_CASE("Ellipsoid nodes: rescale matches a fresh build at the new scale")
{
    rescale_matches_fresh_build<Ellipsoid>();
}
