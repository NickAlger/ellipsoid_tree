// SPDX-License-Identifier: MIT
//
// Root node volumes against the exact optima computed by convex optimization
// in dev/reference_fits.py (the configurations below must match it):
//  - EllipsoidTree root -> the Lowner-John (minimum-volume) ellipsoid,
//  - BallTree root      -> the smallest enclosing ball.
// With refinement the fit converges to the optimum from above; it can never
// go below it, since it contains the leaves.
#include "doctest/doctest.h"
#include "ellipsoid_tree/ellipsoid_tree.hpp"

#include <cmath>
#include <vector>

using namespace ellipsoid_tree;

namespace {

Eigen::Matrix2d rot2( double t )
{
    Eigen::Matrix2d R;
    R << std::cos(t), -std::sin(t), std::sin(t), std::cos(t);
    return R;
}

Ellipsoid ell2( double x, double y, double t, double a, double b )
{
    const Eigen::Matrix2d R = rot2(t);
    return Ellipsoid{Eigen::Vector2d(x, y), R * Eigen::Vector2d(a, b).asDiagonal() * R.transpose()};
}

Ellipsoid ell3( double x, double y, double z, const Eigen::Matrix3d& S )
{
    return Ellipsoid{Eigen::Vector3d(x, y, z), S};
}

Eigen::Matrix3d diag3( double a, double b, double c ) { return Eigen::Vector3d(a, b, c).asDiagonal(); }

std::vector<Ellipsoid> ellipsoids_2d()
{
    return {ell2(0.0, 0.0, 0.3, 1.0, 0.04), ell2(2.0, 0.5, 1.2, 0.25, 0.09),
            ell2(0.5, 2.0, -0.7, 0.64, 0.01), ell2(3.0, 2.5, 0.0, 0.04, 0.36)};
}

std::vector<Ellipsoid> ellipsoids_3d()
{
    Eigen::Matrix3d S;
    S << 0.3, 0.1, 0.0, 0.1, 0.2, 0.05, 0.0, 0.05, 0.1;
    return {ell3(0.0, 0.0, 0.0, diag3(1.0, 0.09, 0.04)), ell3(1.5, 0.5, -0.5, diag3(0.04, 0.49, 0.09)),
            ell3(0.5, 2.0, 0.5, diag3(0.16, 0.04, 0.64)), ell3(-1.0, 1.0, 1.5, S),
            ell3(1.0, -1.0, 1.0, diag3(0.25, 0.25, 0.01))};
}

std::vector<Ball> balls_2d()
{
    return {Ball{Eigen::Vector2d(0.0, 0.0), 0.5}, Ball{Eigen::Vector2d(3.0, 0.0), 1.0},
            Ball{Eigen::Vector2d(1.0, 2.5), 0.25}, Ball{Eigen::Vector2d(2.0, 1.0), 0.75}};
}

std::vector<Point> points_2d()
{
    const double xy[7][2] = {{0.0, 0.0}, {2.0, 0.3}, {1.0, 1.8}, {-0.5, 1.0}, {2.5, 2.0}, {0.7, -0.6}, {1.6, 1.0}};
    std::vector<Point> out;
    for ( const auto& p : xy )
    {
        out.push_back(Point{Eigen::Vector2d(p[0], p[1])});
    }
    return out;
}

std::vector<AABB> boxes_2d()
{
    return {AABB{Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(1.0, 0.5)},
            AABB{Eigen::Vector2d(2.0, 1.0), Eigen::Vector2d(2.5, 3.0)},
            AABB{Eigen::Vector2d(-1.0, 2.0), Eigen::Vector2d(0.0, 2.2)}};
}

std::vector<Simplex> simplices_3d()
{
    Eigen::MatrixXd V0(3, 4), V1(3, 4), V2(3, 4);
    V0 << 0, 1, 0, 0,  0, 0, 1, 0,  0, 0, 0, 1;
    V1 << 2, 3, 2, 2.5,  2, 2, 3, 2.5,  0, 0.5, 0, 1.5;
    V2 << -1, 0, -1, -0.5,  2, 2, 3, 2.5,  1, 2, 1.5, 0.5;
    return {Simplex{V0}, Simplex{V1}, Simplex{V2}};
}

// Optima from dev/reference_fits.py: log sqrt(det Sigma) of the
// Lowner-John ellipsoid, and the smallest enclosing ball radius.
struct Reference
{
    double log_volume_factor;
    double ball_radius;
};

BuildOptions refined( int iterations )
{
    BuildOptions o;
    o.relative_padding     = 0.0;
    o.shape_regularization = 0.0;
    o.shape_iterations     = iterations;
    return o;
}

template <class Leaf>
void check_root_fits( const std::vector<Leaf>& leaves, const Reference& ref )
{
    // Ellipsoid root: log sqrt(det Sigma) = 0.5 sum log lambda.
    double previous = std::numeric_limits<double>::infinity();
    for ( int iterations : {0, 30, 3000} )
    {
        const EllipsoidTree<Leaf> T(leaves, refined(iterations));
        const double lv = 0.5 * T.bvh().volume_store().lambda.col(0).array().log().sum();
        CAPTURE(iterations);
        CHECK(lv >= ref.log_volume_factor - 1e-6);            // never smaller than optimal
        CHECK(lv <= previous + 1e-12);                        // more iterations never hurt
        previous = lv;
        if ( iterations == 30 )
        {
            CHECK(lv <= ref.log_volume_factor + 0.05);        // within ~5% volume
        }
        if ( iterations == 3000 )
        {
            CHECK(lv <= ref.log_volume_factor + 5e-3);           // within 0.5% volume
        }
    }

    // Ball root.
    previous = std::numeric_limits<double>::infinity();
    for ( int iterations : {0, 30, 3000} )
    {
        const BallTree<Leaf> T(leaves, refined(iterations));
        const double r = T.bvh().volume_store().radius(0);
        CAPTURE(iterations);
        CHECK(r >= ref.ball_radius * (1.0 - 1e-7));
        CHECK(r <= previous * (1.0 + 1e-12));
        previous = r;
        if ( iterations == 3000 )
        {
            CHECK(r <= ref.ball_radius * (1.0 + 1e-3));
        }
    }
}

} // namespace

TEST_CASE("refined fits approach the exact optima (Lowner-John ellipsoid, smallest ball)")
{
    SUBCASE("ellipsoids 2d") { check_root_fits(ellipsoids_2d(), {1.4528600426, 2.6225681375}); }
    SUBCASE("ellipsoids 3d") { check_root_fits(ellipsoids_3d(), {1.7827503003, 2.0522636675}); }
    SUBCASE("balls 2d")      { check_root_fits(balls_2d(), {1.6342711044, 2.3489506005}); }
    SUBCASE("points 2d")     { check_root_fits(points_2d(), {0.8369882181, 1.6666666646}); }
    SUBCASE("boxes 2d")      { check_root_fits(boxes_2d(), {1.2752431482, 1.9930531584}); }
    SUBCASE("simplices 3d")  { check_root_fits(simplices_3d(), {1.7725013948, 2.2196519927}); }
}

TEST_CASE("from_children refinement improves on moment matching")
{
    auto root_log_volume = []( int iterations )
    {
        BuildOptions o = refined(iterations);
        o.fit = FitMode::from_children;
        const EllipsoidTree<Ellipsoid> T(ellipsoids_3d(), o);
        return 0.5 * T.bvh().volume_store().lambda.col(0).array().log().sum();
    };
    const double moment = root_log_volume(0);
    const double refined30 = root_log_volume(30);
    CHECK(refined30 <= moment + 1e-12);
    CHECK(refined30 >= 1.7827503003 - 1e-6); // still contains everything
}
