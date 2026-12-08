// Closest and farthest objects: distance queries against a tree
//
// Every tree answers "which object is closest to (or farthest from) this
// query, how far, and between which two points?" for every query type,
// by best-first branch and bound over its nodes. Here an EllipsoidTree over
// a family of ellipsoids answers a triangle query and a point query: the
// closest and the farthest object of each, with the pair of points realizing
// each distance (segments), and the three closest objects to the point.
// Closest objects are drawn in green, farthest in vermillion, queries in blue.

#include <cstdio>
#include <random>

#include "ellipsoid_tree/ellipsoid_tree.hpp"
#include "ellipsoid_tree/plot2d.hpp"

using namespace ellipsoid_tree;

int main()
{
    // 7 x 5 grid of ellipsoids with deterministic jitter and orientations
    std::mt19937 gen(5);
    auto uniform = [&]() { return gen() / 4294967296.0; };
    std::vector<Ellipsoid> family;
    for ( int jj = 0; jj < 5; ++jj )
    {
        for ( int ii = 0; ii < 7; ++ii )
        {
            Eigen::Vector2d mu(ii + 0.6 * uniform(), jj + 0.6 * uniform());
            const double th = 3.1416 * uniform();
            Eigen::Matrix2d R;
            R << std::cos(th), -std::sin(th),
                 std::sin(th),  std::cos(th);
            const double a = 0.2 + 0.2 * uniform();
            const double b = 0.06 + 0.08 * uniform();
            family.push_back(Ellipsoid{mu, R * Eigen::Vector2d(a * a, b * b).asDiagonal() * R.transpose()});
        }
    }
    EllipsoidTree tree(family);

    Eigen::MatrixXd V(2, 3);
    V << 2.85, 3.4, 3.0,
         2.45, 2.6, 2.95;
    const Simplex         triangle{V};
    const Eigen::Vector2d point(5.55, 0.75);

    const ObjectDistance tri_close = tree.closest(triangle);
    const ObjectDistance tri_far   = tree.farthest(triangle);
    const ObjectDistance pt_close  = tree.closest(point);
    const ObjectDistance pt_far    = tree.farthest(point);
    const std::vector<ObjectDistance> pt_three = tree.closest_k(point, 3);

    std::printf("triangle: closest object %2d at distance %.6f (certified >= %.6f)\n",
                tri_close.index, tri_close.distance, tri_close.bound);
    std::printf("triangle: farthest object %2d at distance %.6f (certified <= %.6f)\n",
                tri_far.index, tri_far.distance, tri_far.bound);
    std::printf("point:    closest object %2d at distance %.6f\n", pt_close.index, pt_close.distance);
    std::printf("point:    farthest object %2d at distance %.6f\n", pt_far.index, pt_far.distance);
    std::printf("point:    three closest objects:");
    for ( const ObjectDistance& r : pt_three )
    {
        std::printf(" %d (%.4f)", r.index, r.distance);
    }
    std::printf("\n");

    // The closest pair of distinct objects within the family
    const PairDistance self_pair = self_closest_pair(tree);
    std::printf("closest pair within the family: objects %d and %d, distance %.6f\n",
                self_pair.index_a, self_pair.index_b, self_pair.distance);

    Plot2D fig;
    DrawTreeOptions opts;
    opts.node_volumes = false;
    opts.object_style = Style{colors::gray(), 1.0, with_alpha(colors::gray(), 0.15)};
    draw_tree(fig, tree, opts);
    const Style close{colors::green(), 1.6, with_alpha(colors::green(), 0.35)};
    const Style far{colors::vermillion(), 1.6, with_alpha(colors::vermillion(), 0.3)};
    draw_elements(fig, tree, {tri_close.index, pt_close.index}, close);
    draw_elements(fig, tree, {tri_far.index, pt_far.index}, far);
    const Style q{colors::blue(), 2.0, with_alpha(colors::blue(), 0.12)};
    fig.add(triangle, q);
    fig.add_marker(point, 5.0, Style{colors::transparent(), 0.0, colors::blue()});
    const Style close_line{colors::green(), 2.0, colors::transparent()};
    const Style far_line{colors::vermillion(), 1.4, colors::transparent()};
    for ( const ObjectDistance* r : {&tri_close, &pt_close} )
    {
        fig.add(Segment{r->query_point, r->object_point}, close_line);
    }
    for ( const ObjectDistance* r : {&tri_far, &pt_far} )
    {
        fig.add(Segment{r->query_point, r->object_point}, far_line);
    }
    fig.save_svg("distance_queries.svg", 780);
    return 0;
}
