// SPDX-License-Identifier: MIT
#pragma once

// Random leaf objects and queries of every type, and brute-force checks of
// tree queries against the free intersects() table.

#include <algorithm>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include "doctest/doctest.h"
#include "ellipsoid_tree/object_tree.hpp"
#include "test_helpers.hpp"

namespace tree_test_support {

using namespace ellipsoid_tree;
namespace th = test_helpers;

inline std::vector<int> sorted( std::vector<int> v )
{
    std::sort(v.begin(), v.end());
    return v;
}

inline std::set<std::pair<int, int>> as_set( const std::vector<std::pair<int, int>>& v )
{
    return std::set<std::pair<int, int>>(v.begin(), v.end());
}

// ---- one random object of each type, centered near the origin (spread ~1.5) ----

template <class T> T random_object( int d, std::mt19937& gen, double scale = 1.0 );

template <> inline Point random_object<Point>( int d, std::mt19937& gen, double )
{
    return Point{th::randn_vector(d, gen, 1.5)};
}

template <> inline AABB random_object<AABB>( int d, std::mt19937& gen, double scale )
{
    Eigen::VectorXd c = th::randn_vector(d, gen, 1.5);
    Eigen::VectorXd w = scale * (th::randn_vector(d, gen, 0.2).cwiseAbs() + Eigen::VectorXd::Constant(d, 0.05));
    return AABB{c - w, c + w};
}

template <> inline Ball random_object<Ball>( int d, std::mt19937& gen, double scale )
{
    std::uniform_real_distribution<double> ur(0.05, 0.5);
    return Ball{th::randn_vector(d, gen, 1.5), scale * ur(gen)};
}

template <> inline Ellipsoid random_object<Ellipsoid>( int d, std::mt19937& gen, double scale )
{
    return Ellipsoid{th::randn_vector(d, gen, 1.5), scale * scale * 0.05 * th::random_spd(d, gen, 0.1, 5.0)};
}

template <> inline Simplex random_object<Simplex>( int d, std::mt19937& gen, double scale )
{
    // Mostly full-dimensional; every fifth one lower-dimensional (d vertices).
    std::uniform_int_distribution<int> pick(0, 4);
    const int K = (pick(gen) == 0) ? d : d + 1;
    Eigen::VectorXd c = th::randn_vector(d, gen, 1.5);
    return Simplex{(scale * 0.4 * th::randn_matrix(d, K, gen)).colwise() + c};
}

template <> inline Segment random_object<Segment>( int d, std::mt19937& gen, double scale )
{
    Eigen::VectorXd a = th::randn_vector(d, gen, 1.5);
    return Segment{a, a + scale * th::randn_vector(d, gen, 1.0)};
}

template <> inline Halfspace random_object<Halfspace>( int d, std::mt19937& gen, double )
{
    std::uniform_real_distribution<double> ur(-3.0, -1.0);
    return Halfspace{th::randn_vector(d, gen), ur(gen)};
}

template <class T>
std::vector<T> random_objects( int d, int n, std::mt19937& gen, double scale = 1.0 )
{
    std::vector<T> out;
    out.reserve(n);
    for ( int ii = 0; ii < n; ++ii )
    {
        out.push_back(random_object<T>(d, gen, scale));
    }
    return out;
}

// ---- brute-force checks ----
//
// The reference applies the intersection kernel to the tree's own view of
// each object (with_leaf_ref). With precomputed eigendecompositions these are
// exactly the views intersects() builds from the caller's objects, while
// tree.object(i) is a reconstruction (equal up to rounding).

template <class Query, class Tree>
bool meets_leaf( const Query& q, const Tree& tree, int ii )
{
    return detail::with_ref(q, 1.0, [&]( const auto& qr )
    {
        return tree.with_leaf_ref(ii, [&]( const auto& lr ) { return detail::kernel(qr, lr); });
    });
}

template <class TreeA, class TreeB>
bool leaves_meet( const TreeA& A, int ii, const TreeB& B, int jj )
{
    return A.with_leaf_ref(ii, [&]( const auto& ra )
    {
        return B.with_leaf_ref(jj, [&]( const auto& rb ) { return detail::kernel(ra, rb); });
    });
}

// tree.collisions(q) must equal { i : the query meets leaf i } exactly, and
// first_collision must return a member of that set (or -1).
template <class Tree, class Query>
void check_query( const Tree& tree, const Query& q )
{
    std::vector<int> brute;
    for ( int ii = 0; ii < tree.size(); ++ii )
    {
        if ( meets_leaf(q, tree, ii) )
        {
            brute.push_back(ii);
        }
    }
    CHECK(sorted(tree.collisions(q)) == brute);
    const int first = tree.first_collision(q);
    if ( brute.empty() )
    {
        CHECK(first == -1);
    }
    else
    {
        CHECK(std::binary_search(brute.begin(), brute.end(), first));
    }
}

template <class Tree>
void check_self_pairs( const Tree& tree )
{
    std::set<std::pair<int, int>> brute;
    for ( int ii = 0; ii < tree.size(); ++ii )
    {
        for ( int jj = ii + 1; jj < tree.size(); ++jj )
        {
            if ( leaves_meet(tree, ii, tree, jj) )
            {
                brute.insert({ii, jj});
            }
        }
    }
    const std::vector<std::pair<int, int>> got = tree.self_collision_pairs();
    CHECK(got.size() == brute.size()); // no duplicates
    CHECK(as_set(got) == brute);
}

template <class TreeA, class TreeB>
void check_pairs( const TreeA& A, const TreeB& B )
{
    std::set<std::pair<int, int>> brute;
    for ( int ii = 0; ii < A.size(); ++ii )
    {
        for ( int jj = 0; jj < B.size(); ++jj )
        {
            if ( leaves_meet(A, ii, B, jj) )
            {
                brute.insert({ii, jj});
            }
        }
    }
    const std::vector<std::pair<int, int>> got = collision_pairs(A, B);
    CHECK(got.size() == brute.size()); // no duplicates
    CHECK(as_set(got) == brute);
}

// Calls fn(Leaf{}) for each leaf type.
template <class Fn>
void for_each_leaf_type( Fn&& fn )
{
    fn(Point{});
    fn(AABB{});
    fn(Ball{});
    fn(Ellipsoid{});
    fn(Simplex{});
}

// Calls fn(Query{}) for each query type.
template <class Fn>
void for_each_query_type( Fn&& fn )
{
    fn(Point{});
    fn(AABB{});
    fn(Ball{});
    fn(Ellipsoid{});
    fn(Simplex{});
    fn(Segment{});
    fn(Halfspace{});
}

// Build-option variants that must not change any result.
inline std::vector<BuildOptions> option_variants()
{
    std::vector<BuildOptions> out(4);
    out[1].precompute = false;
    out[1].shape_iterations = 0; // cheapest fits: moment matching / box-centered balls
    out[1].leaf_size = 3;        // leaf nodes with several objects
    out[2].fit = FitMode::from_children;
    out[2].leaf_size = 16;
    out[3].num_threads = 1;
    out[3].fit = FitMode::from_children;
    out[3].precompute = false;
    out[3].shape_iterations = 0;
    return out;
}

// collision_pairs between two trees of the given families, for every pair of leaf types.
template <class FamilyA, class FamilyB>
void check_all_leaf_pairs( std::mt19937& gen )
{
    // One object per leaf node, and several (different counts in A and B).
    for ( const std::pair<int, int>& leaf_sizes : {std::make_pair(1, 1), std::make_pair(4, 7)} )
    {
        BuildOptions oa, ob;
        oa.leaf_size = leaf_sizes.first;
        ob.leaf_size = leaf_sizes.second;
        for ( int d : {2, 3} )
        {
            for_each_leaf_type([&]( auto tag_a )
            {
                using LA = decltype(tag_a);
                const ObjectTree<LA, FamilyA> A(random_objects<LA>(d, 70, gen), oa);
                for_each_leaf_type([&]( auto tag_b )
                {
                    using LB = decltype(tag_b);
                    const ObjectTree<LB, FamilyB> B(random_objects<LB>(d, 60, gen), ob);
                    check_pairs(A, B);
                });
            });
        }
    }
}

} // end namespace tree_test_support
