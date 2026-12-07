// SPDX-License-Identifier: MIT
#pragma once

// Query suites run once per node family (test_object_trees_<family>.cpp), so
// each translation unit instantiates one family only: compile memory stays
// bounded, notably under sanitizers.

#include <cmath>
#include <random>

#include "tree_test_support.hpp"

namespace tree_test_support {

// Tree queries equal brute force for every leaf and query type.
template <class Family>
void queries_equal_brute_force()
{
    std::mt19937 gen(3001);
    for ( int d : {2, 3} )
    {
        for_each_leaf_type([&]( auto leaf_tag )
        {
            using Leaf = decltype(leaf_tag);
            const std::vector<Leaf> objs = random_objects<Leaf>(d, 120, gen);
            for ( const BuildOptions& opts : option_variants() )
            {
                const ObjectTree<Leaf, Family> T(objs, opts);
                REQUIRE(T.size() == 120);
                REQUIRE(T.dim() == d);
                for_each_query_type([&]( auto query_tag )
                {
                    using Query = decltype(query_tag);
                    for ( int qq = 0; qq < 5; ++qq )
                    {
                        check_query(T, random_object<Query>(d, gen, 2.0));
                    }
                });
                // A query at an object's center always hits that object
                check_query(T, Point{center(T.object(7))});
                check_self_pairs(T);
            }
        });
    }
}

// Tree queries without padding agree on generic data.
template <class Family>
void queries_without_padding()
{
    std::mt19937 gen(3002);
    BuildOptions opts;
    opts.relative_padding = 0.0;
    for_each_leaf_type([&]( auto leaf_tag )
    {
        using Leaf = decltype(leaf_tag);
        const ObjectTree<Leaf, Family> T(random_objects<Leaf>(3, 100, gen), opts);
        for_each_query_type([&]( auto query_tag )
        {
            using Query = decltype(query_tag);
            for ( int qq = 0; qq < 4; ++qq )
            {
                check_query(T, random_object<Query>(3, gen, 2.0));
            }
        });
    });
}

// Exactly tangent configurations are found.
template <class Family>
void tangent_configurations()
{
    // Boxes on an integer lattice; queries touching them exactly.
    std::vector<AABB> boxes;
    for ( int ii = 0; ii < 6; ++ii )
    {
        for ( int jj = 0; jj < 6; ++jj )
        {
            const Eigen::Vector2d lo(3.0 * ii, 3.0 * jj);
            boxes.push_back(AABB{lo, lo + Eigen::Vector2d(1.0, 1.0)});
        }
    }
    for ( double unit : {1.0, std::ldexp(1.0, -20), std::ldexp(1.0, 20)} ) // three unit systems (exact scalings)
    {
        std::vector<AABB> scaled_boxes = boxes;
        for ( AABB& B : scaled_boxes )
        {
            B.lo *= unit;
            B.hi *= unit;
        }
        const ObjectTree<AABB, Family> T(scaled_boxes);

        // Box touching box 0 (lattice (0,0)) along its right face
        const AABB touching{unit * Eigen::Vector2d(1.0, 0.25), unit * Eigen::Vector2d(2.0, 0.75)};
        // Ball touching the top face of box 0
        const Ball ball{unit * Eigen::Vector2d(0.5, 1.5), 0.5 * unit};
        // Point on a corner of box 0
        const Point corner{unit * Eigen::Vector2d(1.0, 1.0)};
        // Axis-aligned ellipsoid with semi-axes (2, 1) centered at (3, 0.5): its
        // leftmost point (1, 0.5) touches box 0's right face
        Eigen::Matrix2d S = Eigen::Vector2d(4.0, 1.0).asDiagonal();
        const Ellipsoid ell{unit * Eigen::Vector2d(3.0, 0.5), unit * unit * S};
        for ( const auto& check : {0, 1, 2, 3} )
        {
            switch ( check )
            {
                case 0: CHECK(intersects(touching, T.object(0))); check_query(T, touching); break;
                case 1: CHECK(intersects(ball, T.object(0)));     check_query(T, ball);     break;
                case 2: CHECK(intersects(corner, T.object(0)));   check_query(T, corner);   break;
                case 3: CHECK(intersects(ell, T.object(0)));      check_query(T, ell);      break;
            }
        }
    }
}

// Rescale matches a fresh build at the new scale.
template <class Family>
void rescale_matches_fresh_build()
{
    std::mt19937 gen(3005);
    const std::vector<Ellipsoid> ells = random_objects<Ellipsoid>(3, 120, gen);
    const std::vector<Ball> balls = random_objects<Ball>(3, 120, gen);
    for ( bool precompute : {true, false} )
    {
        BuildOptions opts;
        opts.precompute = precompute;
        ObjectTree<Ellipsoid, Family> T(ells, opts);
        ObjectTree<Ball, Family> TB(balls, opts);
        for ( double factor : {1.5, 0.6} )
        {
            T.rescale(factor);
            TB.rescale(factor);
        }
        opts.tau = 1.5 * 0.6;
        const ObjectTree<Ellipsoid, Family> F(ells, opts);
        const ObjectTree<Ball, Family> FB(balls, opts);
        for ( int ii = 0; ii < 120; ++ii )
        {
            CHECK((T.object(ii).Sigma - F.object(ii).Sigma).norm() < 1e-12);
        }
        CHECK(T.bvh().permutation() == F.bvh().permutation());
        CHECK(as_set(T.self_collision_pairs()) == as_set(F.self_collision_pairs()));
        CHECK(as_set(TB.self_collision_pairs()) == as_set(FB.self_collision_pairs()));
        for ( int qq = 0; qq < 10; ++qq )
        {
            const Ellipsoid q = random_object<Ellipsoid>(3, gen, 2.0);
            CHECK(sorted(T.collisions(q)) == sorted(F.collisions(q)));
            check_query(T, q);
            check_query(TB, q);
        }
    }
}

} // end namespace tree_test_support
