#pragma once
// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree

/// @file
/// @brief Greedy partition of the objects of any tree into batches of mutually non-intersecting members.
///
/// Motivating application: point-spread-function probing, where impulse
/// responses with non-overlapping supports (ellipsoids) can be probed
/// simultaneously, so fewer batches means fewer operator applications.
///
/// Shapes decide feasibility: the pairwise overlap graph is computed once by
/// dual-tree self-collision (exact narrow-phase tests), and batches are
/// greedy independent sets of it. Anchors decide order: candidates are
/// considered in farthest-point order of their anchor points — objects whose
/// anchors are far from everything already picked come first — which spreads
/// each batch evenly through the domain. Anchors never change which
/// batchings are valid.

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <Eigen/Dense>

#include "ellipsoid_tree/object_tree.hpp"
#include "ellipsoid_tree/detail/parallel_for.hpp"

namespace ellipsoid_tree {

/// Partition the objects of `tree` into batches of mutually non-intersecting
/// objects. anchor_points (one column per object) drive the farthest-point
/// ordering. Every object lands in exactly one batch; if max_batches > 0, stop
/// after that many batches (later objects then remain unassigned). Batches
/// hold object indices in the order the objects were given to the tree build.
template <class Leaf, class Volume>
std::vector<std::vector<int>>
pick_batches( const ObjectTree<Leaf, Volume>&          tree,
              const Eigen::Ref<const Eigen::MatrixXd>& anchor_points,
              int                                      max_batches = -1,
              int                                      num_threads = 0 )
{
    const int n = tree.size();
    if ( static_cast<int>(anchor_points.cols()) != n )
    {
        throw std::invalid_argument(
            "ellipsoid_tree::pick_batches: need one anchor point per object");
    }

    // Pairwise overlap graph, each edge computed once.
    std::vector<std::vector<int>> adjacent(n);
    for ( const std::pair<int, int>& pr : tree.self_collision_pairs() )
    {
        adjacent[pr.first].push_back(pr.second);
        adjacent[pr.second].push_back(pr.first);
    }

    std::vector<double> squared_distances(n, -1.0); // -1: no anchor picked yet
    std::vector<char>   in_batch(n, 0);
    int num_batched = 0;

    std::vector<std::vector<int>> batches;
    while ( num_batched < n
            && (max_batches < 0 || static_cast<int>(batches.size()) < max_batches) )
    {
        // Farthest-point candidate order; stable so the first round (all
        // distances equal) proceeds in index order.
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&]( int ii, int jj )
                         { return squared_distances[ii] > squared_distances[jj]; });

        std::vector<char> pickable(n);
        for ( int ii = 0; ii < n; ++ii )
        {
            pickable[ii] = !in_batch[ii];
        }

        std::vector<int> batch;
        for ( int idx : order )
        {
            if ( pickable[idx] )
            {
                batch.push_back(idx);
                pickable[idx] = 0;
                in_batch[idx] = 1;
                num_batched  += 1;
                for ( int jj : adjacent[idx] )
                {
                    pickable[jj] = 0;
                }
            }
        }

        // Fold this batch's anchors into each point's distance-to-picked.
        detail::parallel_for(0, n, [&]( std::ptrdiff_t aa, std::ptrdiff_t bb )
        {
            for ( std::ptrdiff_t ii = aa; ii < bb; ++ii )
            {
                double dsq = squared_distances[ii];
                for ( int ind : batch )
                {
                    const double cand =
                        (anchor_points.col(ind) - anchor_points.col(ii)).squaredNorm();
                    if ( dsq < 0.0 || cand < dsq )
                    {
                        dsq = cand;
                    }
                }
                squared_distances[ii] = dsq;
            }
        }, num_threads);

        batches.push_back(std::move(batch));
    }
    return batches;
}

/// Convenience: use the objects' centers, center(object(i)), as anchors.
template <class Leaf, class Volume>
std::vector<std::vector<int>>
pick_batches( const ObjectTree<Leaf, Volume>& tree, int max_batches = -1, int num_threads = 0 )
{
    const int n = tree.size();
    const int d = tree.dim();
    Eigen::MatrixXd anchors(d, n);
    for ( int ii = 0; ii < n; ++ii )
    {
        anchors.col(ii) = center(tree.object(ii));
    }
    return pick_batches(tree, anchors, max_batches, num_threads);
}

} // end namespace ellipsoid_tree
