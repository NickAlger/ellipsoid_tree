// SPDX-License-Identifier: MIT
#include "doctest/doctest.h"
#include "ellipsoid_tree/bvh.hpp"
#include "ellipsoid_tree/geometric_sort.hpp"
#include "test_helpers.hpp"

#include <algorithm>
#include <random>
#include <set>

using namespace ellipsoid_tree;
namespace th = test_helpers;

namespace {

// Random leaf boxes: centers ~ N(0, 2), half-widths in (0.05, ~0.6)
std::pair<Eigen::MatrixXd, Eigen::MatrixXd> random_boxes( int d, int n, std::mt19937& gen )
{
    Eigen::MatrixXd lo(d, n);
    Eigen::MatrixXd hi(d, n);
    for ( int ii = 0; ii < n; ++ii )
    {
        Eigen::VectorXd c = th::randn_vector(d, gen, 2.0);
        Eigen::VectorXd w = th::randn_vector(d, gen, 0.25).cwiseAbs()
                            + Eigen::VectorXd::Constant(d, 0.05);
        lo.col(ii) = c - w;
        hi.col(ii) = c + w;
    }
    return {lo, hi};
}

} // end anonymous namespace

TEST_CASE("BVH<AABB> structural invariants")
{
    std::mt19937 gen(2001);
    for ( int leaf_size : {1, 3, 8} )
    {
        BuildOptions exact;
        exact.relative_padding = 0.0;
        exact.leaf_size = leaf_size;
        BuildOptions padded;
        padded.leaf_size = leaf_size;
        for ( int n : {1, 2, 3, 7, 9, 17, 100, 1000} )
        {
            const int d = 1 + (n % 4);
            auto [lo, hi] = random_boxes(d, n, gen);
            BVH<AABB> T(lo, hi, exact);
            BVH<AABB> P(lo, hi, padded);

            const int num_leaf_nodes = (n + leaf_size - 1) / leaf_size;
            CHECK(T.num_leaves() == n);
            CHECK(T.num_nodes() == 2 * num_leaf_nodes - 1);
            CHECK(static_cast<int>(T.permutation().size()) == n);

            // Leaf nodes under each node (children have larger indices).
            std::vector<int> leaf_nodes_below(T.num_nodes(), 0);
            for ( int b = T.num_nodes() - 1; b >= 0; --b )
            {
                leaf_nodes_below[b] = T.is_leaf(b) ? 1
                                    : leaf_nodes_below[T.left_child(b)] + leaf_nodes_below[T.right_child(b)];
            }
            CHECK(leaf_nodes_below[0] == num_leaf_nodes);

            std::set<int> seen_externals;
            for ( int b = 0; b < T.num_nodes(); ++b )
            {
                CHECK(T.node_measure(b) >= 0.0);
                const std::pair<int, int> range = T.leaf_range(b);
                for ( int k = range.first; k < range.second; ++k )
                {
                    const int e = T.permutation()[k];
                    CHECK(T.object_at(k) == e);
                    CHECK((T.node_lo(b).array() <= lo.col(e).array()).all());
                    CHECK((hi.col(e).array() <= T.node_hi(b).array()).all());
                }
                if ( T.is_leaf(b) )
                {
                    // 1 to leaf_size objects, about evenly shared
                    const int count = range.second - range.first;
                    CHECK(count >= 1);
                    CHECK(count <= leaf_size);
                    CHECK(count >= std::min(n, leaf_size / 2));
                    CHECK(T.external_index(b) == (count == 1 ? T.permutation()[range.first] : -1));
                    Eigen::VectorXd ulo = lo.col(T.permutation()[range.first]);
                    Eigen::VectorXd uhi = hi.col(T.permutation()[range.first]);
                    for ( int k = range.first; k < range.second; ++k )
                    {
                        const int e = T.permutation()[k];
                        CHECK(e >= 0);
                        CHECK(e < n);
                        seen_externals.insert(e);
                        ulo = ulo.cwiseMin(lo.col(e));
                        uhi = uhi.cwiseMax(hi.col(e));
                    }
                    // Unpadded leaf boxes are the union of the input boxes; padded ones strictly contain it
                    CHECK((T.node_lo(b) - ulo).cwiseAbs().maxCoeff() == 0.0);
                    CHECK((T.node_hi(b) - uhi).cwiseAbs().maxCoeff() == 0.0);
                    CHECK((P.node_lo(b).array() < ulo.array()).all());
                    CHECK((uhi.array() < P.node_hi(b).array()).all());
                }
                else
                {
                    CHECK(T.external_index(b) == -1);
                    CHECK(T.right_child(b) < T.num_nodes()); // complete tree: both children exist
                    // Depth-first numbering: children split the parent's range, and a
                    // subtree with m leaf nodes takes the 2m - 1 indices starting at its root.
                    const std::pair<int, int> L = T.leaf_range(T.left_child(b));
                    const std::pair<int, int> R = T.leaf_range(T.right_child(b));
                    CHECK(L.first == range.first);
                    CHECK(L.second == R.first);
                    CHECK(R.second == range.second);
                    CHECK(T.left_child(b) == b + 1);
                    CHECK(T.right_child(b) == b + 2 * leaf_nodes_below[T.left_child(b)]);
                    // The leaf nodes form a complete binary tree: left gets heap_left_size of them
                    CHECK(leaf_nodes_below[T.left_child(b)] == detail::heap_left_size(leaf_nodes_below[b]));
                    for ( int child : {T.left_child(b), T.right_child(b)} )
                    {
                        CHECK((T.node_lo(b).array() <= T.node_lo(child).array()).all());
                        CHECK((T.node_hi(child).array() <= T.node_hi(b).array()).all());
                        CHECK(T.node_measure(child) <= T.node_measure(b));
                    }
                }
            }
            CHECK(static_cast<int>(seen_externals.size()) == n);
        }
    }

    BVH<AABB> empty;
    CHECK(empty.empty());
    int calls = 0;
    empty.visit([&]( int ) { calls += 1; return true; }, [&]( int ) { calls += 1; return true; });
    CHECK(calls == 0);

    BuildOptions bad;
    bad.leaf_size = 0;
    auto [lo1, hi1] = random_boxes(2, 5, gen);
    CHECK_THROWS_AS(BVH<AABB>(lo1, hi1, bad), std::invalid_argument);
}

TEST_CASE("BVH topology depends only on the leaf centers")
{
    std::mt19937 gen(2006);
    auto [lo, hi] = random_boxes(3, 257, gen);
    // Same centers, different extents: identical permutation
    Eigen::MatrixXd c = 0.5 * (lo + hi);
    Eigen::MatrixXd w = 0.5 * (hi - lo);
    BVH<AABB> A(lo, hi);
    BVH<AABB> B(c - 3.0 * w, c + 3.0 * w);
    CHECK(A.permutation() == B.permutation());
}

TEST_CASE("BVH<AABB> visit early exit stops the traversal")
{
    std::mt19937 gen(2003);
    auto [lo, hi] = random_boxes(2, 200, gen);
    BVH<AABB> T(lo, hi);

    // A query point covered by at least one box: stop after the first hit
    Eigen::VectorXd p = 0.5 * (lo.col(0) + hi.col(0));
    auto contains = [&]( int b )
    { return (T.node_lo(b).array() <= p.array()).all() && (p.array() <= T.node_hi(b).array()).all(); };

    int calls = 0;
    const bool completed = T.visit(contains, [&]( int ) { calls += 1; return false; });
    CHECK(!completed);
    CHECK(calls == 1);
}

TEST_CASE("visit_pairs and visit_self_pairs against brute force")
{
    std::mt19937 gen(2004);
    for ( int rep = 0; rep < 9; ++rep )
    {
        // One object per leaf node, then several: the leaf callbacks then
        // receive every object pair of two overlapping leaf nodes and test them.
        BuildOptions exact;
        exact.relative_padding = 0.0;
        exact.leaf_size = (rep < 3) ? 1 : (rep < 6 ? 4 : 9);
        const int d = 2 + (rep % 2);
        const int n = 120;
        const int m = 90;
        auto [loA, hiA] = random_boxes(d, n, gen);
        auto [loB, hiB] = random_boxes(d, m, gen);
        BVH<AABB> A(loA, hiA, exact);
        BVH<AABB> B(loB, hiB, exact);

        auto boxes_overlap = [&]( const Eigen::VectorXd& l1, const Eigen::VectorXd& h1,
                                  const Eigen::VectorXd& l2, const Eigen::VectorXd& h2 )
        { return (l1.array() <= h2.array()).all() && (l2.array() <= h1.array()).all(); };

        // Cross pairs
        std::set<std::pair<int, int>> brute;
        for ( int ii = 0; ii < n; ++ii )
        {
            for ( int jj = 0; jj < m; ++jj )
            {
                if ( boxes_overlap(loA.col(ii), hiA.col(ii), loB.col(jj), hiB.col(jj)) )
                {
                    brute.insert({ii, jj});
                }
            }
        }
        std::set<std::pair<int, int>> dual;
        visit_pairs(A, B,
                    [&]( int a, int b ) { return boxes_overlap(A.node_lo(a), A.node_hi(a), B.node_lo(b), B.node_hi(b)); },
                    [&]( int ia, int ib )
                    {
                        if ( boxes_overlap(loA.col(ia), hiA.col(ia), loB.col(ib), hiB.col(ib)) )
                        {
                            const bool inserted = dual.insert({ia, ib}).second;
                            CHECK(inserted); // no duplicate leaf pairs
                        }
                        return true;
                    });
        CHECK(dual == brute);

        // Self pairs
        std::set<std::pair<int, int>> brute_self;
        for ( int ii = 0; ii < n; ++ii )
        {
            for ( int jj = ii + 1; jj < n; ++jj )
            {
                if ( boxes_overlap(loA.col(ii), hiA.col(ii), loA.col(jj), hiA.col(jj)) )
                {
                    brute_self.insert({ii, jj});
                }
            }
        }
        std::set<std::pair<int, int>> dual_self, offered_self;
        visit_self_pairs(A,
                         [&]( int a, int b ) { return boxes_overlap(A.node_lo(a), A.node_hi(a), A.node_lo(b), A.node_hi(b)); },
                         [&]( int ia, int ib )
                         {
                             CHECK(ia != ib);
                             const bool inserted =
                                 offered_self.insert({std::min(ia, ib), std::max(ia, ib)}).second;
                             CHECK(inserted); // each unordered pair offered at most once
                             if ( boxes_overlap(loA.col(ia), hiA.col(ia), loA.col(ib), hiA.col(ib)) )
                             {
                                 dual_self.insert({std::min(ia, ib), std::max(ia, ib)});
                             }
                             return true;
                         });
        CHECK(dual_self == brute_self);
    }

    // Empty trees are fine
    BVH<AABB> empty;
    std::mt19937 gen2(1);
    auto [lo1, hi1] = random_boxes(2, 5, gen2);
    BVH<AABB> small(lo1, hi1);
    int calls = 0;
    visit_pairs(empty, small, []( int, int ) { return true; }, [&]( int, int ) { calls += 1; return true; });
    visit_self_pairs(empty, []( int, int ) { return true; }, [&]( int, int ) { calls += 1; return true; });
    CHECK(calls == 0);
}

TEST_CASE("mean-width measure of boxes")
{
    // c_d = Gamma(d/2) / (sqrt(pi) Gamma((d+1)/2)): 2/pi in 2D, 1/2 in 3D
    CHECK(detail::mean_width_box_factor(2) == doctest::Approx(2.0 / 3.141592653589793));
    CHECK(detail::mean_width_box_factor(3) == doctest::Approx(0.5));
    CHECK(detail::mean_width_box_factor(1) == doctest::Approx(1.0));
}

TEST_CASE("geometric_sort: permutation, determinism, block structure")
{
    std::mt19937 gen(2005);

    // Permutation and determinism
    Eigen::MatrixXd P = th::randn_matrix(3, 257, gen);
    std::vector<int> s1 = geometric_sort(P);
    std::vector<int> s2 = geometric_sort(P);
    CHECK(s1 == s2);
    std::vector<int> check = s1;
    std::sort(check.begin(), check.end());
    for ( int ii = 0; ii < 257; ++ii )
    {
        CHECK(check[ii] == ii);
    }

    // 1D: descending order (axis 0, descending comparator at every level)
    Eigen::MatrixXd P1 = th::randn_matrix(1, 100, gen);
    std::vector<int> s = geometric_sort(P1);
    for ( int ii = 0; ii + 1 < 100; ++ii )
    {
        CHECK(P1(0, s[ii]) >= P1(0, s[ii + 1]));
    }

    // 2D: after the top-level split, every first-half x is >= every second-half x
    Eigen::MatrixXd P2 = th::randn_matrix(2, 64, gen);
    std::vector<int> s3 = geometric_sort(P2);
    double min_first = std::numeric_limits<double>::infinity();
    double max_second = -std::numeric_limits<double>::infinity();
    for ( int ii = 0; ii < 32; ++ii )
    {
        min_first = std::min(min_first, P2(0, s3[ii]));
        max_second = std::max(max_second, P2(0, s3[32 + ii]));
    }
    CHECK(min_first >= max_second);
}
