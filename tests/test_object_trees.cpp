// SPDX-License-Identifier: MIT
#include "doctest/doctest.h"
#include "tree_test_support.hpp"

#include <cmath>
#include <random>

using namespace tree_test_support;

// The node families under test.
#define ELLIPSOID_TREE_TEST_FAMILIES AABB, Ball, Ellipsoid

TEST_CASE_TEMPLATE("tree queries equal brute force for every leaf and query type", Family, ELLIPSOID_TREE_TEST_FAMILIES)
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

TEST_CASE_TEMPLATE("tree queries without padding agree on generic data", Family, ELLIPSOID_TREE_TEST_FAMILIES)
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

TEST_CASE_TEMPLATE("exactly tangent configurations are found", Family, ELLIPSOID_TREE_TEST_FAMILIES)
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

TEST_CASE("point shorthand, CTAD, matrix construction and batches")
{
    std::mt19937 gen(3003);
    const int d = 3;
    Eigen::MatrixXd X = 1.5 * th::randn_matrix(d, 200, gen);

    AABBTree P(X); // deduces AABBTree<Point>
    CHECK(P.size() == 200);
    CHECK(P.points() == X);
    CHECK((P.object(5).x - X.col(5)).norm() == 0.0);

    const std::vector<Ball> balls = random_objects<Ball>(d, 150, gen);
    AABBTree T(balls); // deduces AABBTree<Ball>
    static_assert(std::is_same<decltype(T), AABBTree<Ball>>::value, "CTAD");

    std::vector<Ellipsoid> queries = random_objects<Ellipsoid>(d, 40, gen, 3.0);
    std::vector<std::vector<int>> per_query(queries.size());
    for ( std::size_t qq = 0; qq < queries.size(); ++qq )
    {
        per_query[qq] = T.collisions(queries[qq]);
    }
    for ( int nt : {1, 2, 0} )
    {
        CHECK(T.collisions_batch(queries, nt) == per_query);
    }

    for ( int ii = 0; ii < 20; ++ii )
    {
        const Eigen::VectorXd p = th::randn_vector(d, gen, 1.5);
        CHECK(T.collisions(p) == T.collisions(Point{p}));
        CHECK(T.first_collision(p) == T.first_collision(Point{p}));
    }
    std::vector<std::vector<int>> pb = T.point_collisions_batch(X.leftCols(30), 2);
    for ( int ii = 0; ii < 30; ++ii )
    {
        CHECK(pb[ii] == T.collisions(Point{X.col(ii)}));
    }
}

TEST_CASE("build-time tau scales ellipsoid and ball leaves; other leaf types reject it")
{
    std::mt19937 gen(3004);
    const std::vector<Ellipsoid> ells = random_objects<Ellipsoid>(2, 50, gen);
    BuildOptions opts;
    opts.tau = 1.7;
    AABBTree<Ellipsoid> T(ells, opts);
    for ( int ii = 0; ii < 50; ++ii )
    {
        CHECK((T.object(ii).Sigma - 1.7 * 1.7 * ells[ii].Sigma).norm() < 1e-14);
    }
    const Ellipsoid q = random_object<Ellipsoid>(2, gen, 2.0);
    for ( int ii = 0; ii < 50; ++ii )
    {
        // object(i) is the scaled set; intersects(q, E, tau) scales both, so compare against scaled(E)
        CHECK(intersects(q, T.object(ii)) == intersects(q, scaled(ells[ii], 1.7)));
    }

    const std::vector<Ball> balls = random_objects<Ball>(2, 50, gen);
    AABBTree<Ball> TB(balls, opts);
    for ( int ii = 0; ii < 50; ++ii )
    {
        CHECK(TB.object(ii).radius == doctest::Approx(1.7 * balls[ii].radius));
    }

    CHECK_THROWS_AS(AABBTree<AABB>(random_objects<AABB>(2, 5, gen), opts), std::invalid_argument);
    CHECK_THROWS_AS(AABBTree<Simplex>(random_objects<Simplex>(2, 5, gen), opts), std::invalid_argument);
    CHECK_THROWS_AS(AABBTree<Point>(random_objects<Point>(2, 5, gen), opts), std::invalid_argument);
    opts.tau = -1.0;
    CHECK_THROWS_AS(AABBTree<Ellipsoid>(ells, opts), std::invalid_argument);
}

TEST_CASE_TEMPLATE("rescale matches a fresh build at the new scale", Family, ELLIPSOID_TREE_TEST_FAMILIES)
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

TEST_CASE("AABBTree<Simplex> from a structured triangulation: point location")
{
    // Unit square, m x m quads, two triangles each
    const int m = 8;
    const int nv = (m + 1) * (m + 1);
    Eigen::MatrixXd vertices(2, nv);
    for ( int jj = 0; jj <= m; ++jj )
    {
        for ( int ii = 0; ii <= m; ++ii )
        {
            vertices.col(jj * (m + 1) + ii) = Eigen::Vector2d(ii / double(m), jj / double(m));
        }
    }
    Eigen::MatrixXi cells(3, 2 * m * m);
    int cc = 0;
    for ( int jj = 0; jj < m; ++jj )
    {
        for ( int ii = 0; ii < m; ++ii )
        {
            const int v00 = jj * (m + 1) + ii;
            const int v10 = v00 + 1;
            const int v01 = v00 + (m + 1);
            const int v11 = v01 + 1;
            cells.col(cc++) = Eigen::Vector3i(v00, v10, v11);
            cells.col(cc++) = Eigen::Vector3i(v00, v11, v01);
        }
    }
    AABBTree T(simplices_from_mesh(vertices, cells));
    CHECK(T.size() == 2 * m * m);

    std::mt19937 gen(3007);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    for ( int qq = 0; qq < 200; ++qq )
    {
        Eigen::Vector2d p(unif(gen), unif(gen));
        const int e = T.first_collision(p);
        CHECK(e >= 0);
        CHECK(intersects(Point{p}, T.object(e)));

        // Barycentric coordinates: nonnegative, sum to one, reproduce p
        Eigen::VectorXd alpha = T.affine_coordinates(e, p);
        CHECK((alpha.array() >= -1e-12).all());
        CHECK(alpha.sum() == doctest::Approx(1.0).epsilon(1e-9));
        CHECK((T.object(e).V * alpha - p).norm() < 1e-12);

        // Points outside the mesh find nothing
        Eigen::Vector2d outside(2.0 + unif(gen), unif(gen));
        CHECK(T.first_collision(outside) == -1);
    }
    CHECK_THROWS_AS(simplices_from_mesh(vertices, Eigen::MatrixXi::Constant(3, 1, nv)), std::invalid_argument);
}

TEST_CASE("empty trees and inconsistent input")
{
    AABBTree<Ellipsoid> empty;
    CHECK(empty.size() == 0);
    CHECK(empty.collisions(Ball{Eigen::Vector2d::Zero(), 1.0}).empty());
    CHECK(empty.self_collision_pairs().empty());
    AABBTree<Ellipsoid> empty2(std::vector<Ellipsoid>{});
    CHECK(empty2.first_collision(Eigen::Vector2d::Zero()) == -1);

    std::vector<Ball> bad{Ball{Eigen::Vector2d::Zero(), 1.0}, Ball{Eigen::Vector3d::Zero(), 1.0}};
    CHECK_THROWS_AS(static_cast<void>(AABBTree<Ball>(bad)), std::invalid_argument);
    std::vector<Ball> negative{Ball{Eigen::Vector2d::Zero(), -1.0}};
    CHECK_THROWS_AS(static_cast<void>(AABBTree<Ball>(negative)), std::invalid_argument);
    std::vector<Ellipsoid> not_spd{Ellipsoid{Eigen::Vector2d::Zero(), -Eigen::Matrix2d::Identity()}};
    CHECK_THROWS_AS(static_cast<void>(AABBTree<Ellipsoid>(not_spd)), std::invalid_argument);
}
