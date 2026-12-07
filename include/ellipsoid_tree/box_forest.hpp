#pragma once
// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree

/// @file
/// @brief Compact box-forest summaries of bounding volume hierarchies, and
/// candidate queries against them.
///
/// A *box forest* is a small set of axis-aligned boxes summarizing a
/// collection of geometric objects (e.g., the ellipsoid footprints owned
/// by one distributed-memory rank).  `tree_cut` extracts a forest as a
/// *cut* of a BVH of any node family: repeatedly splitting the node with
/// the largest measure until the budget is reached, emitting each cut node's
/// AABB, so far-apart clusters (multi-component subdomains)
/// end up in separate tight boxes instead of one huge one.  `forest_query`
/// finds which leaves of a tree touch any box of a forest — the
/// conservative candidate query of the distributed halo protocol.
///
/// Both functions are pure geometry (no MPI): the caller exchanges
/// forests however it likes.  Summary quality affects candidate-set size
/// only, never correctness — downstream consumers resolve candidates
/// exactly.

#include "ellipsoid_tree/bvh.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <queue>
#include <utility>
#include <vector>

namespace ellipsoid_tree {

/// A set of axis-aligned boxes, stored as matrix columns (dim x count).
/// The wire format of the distributed halo protocol's summaries.
struct BoxForest
{
    Eigen::MatrixXd lo; ///< Lower corners, one box per column.
    Eigen::MatrixXd hi; ///< Upper corners, one box per column.

    int  dim() const   { return static_cast<int>(lo.rows()); }
    int  count() const { return static_cast<int>(lo.cols()); }
    bool empty() const { return lo.cols() == 0; }
};

/// Cut of a BVH with at most `max_boxes` boxes.
///
/// Greedy refinement: starting from the root, repeatedly replace the node
/// with the largest measure (mean width — robust for thin boxes, consistent
/// with the descend heuristic of `visit_pairs`) by its two children, until
/// the budget is exhausted or every cut member is a tree leaf.
/// Deterministic: ties break on the node id.  The returned boxes are the
/// cut nodes' AABBs and cover every leaf of the tree.
template <class Volume>
BoxForest tree_cut( const BVH<Volume>& tree, int max_boxes )
{
    BoxForest forest;
    if ( tree.empty() || max_boxes < 1 )
    {
        forest.lo.resize(tree.empty() ? 0 : tree.dim(), 0);
        forest.hi.resize(tree.empty() ? 0 : tree.dim(), 0);
        return forest;
    }

    const auto measure = [&tree]( int node ) { return tree.node_measure(node); };

    // Max-heap of (measure, node); node id breaks ties for determinism.
    using Entry = std::pair<double, int>;
    std::priority_queue<Entry> heap;
    heap.emplace(measure(0), 0);
    std::vector<int> cut;

    while ( !heap.empty()
            && static_cast<int>(cut.size()) + static_cast<int>(heap.size())
                   < max_boxes )
    {
        const int node = heap.top().second;
        heap.pop();
        if ( tree.is_leaf(node) )
        {
            cut.push_back(node);
        }
        else
        {
            heap.emplace(measure(tree.left_child(node)), tree.left_child(node));
            heap.emplace(measure(tree.right_child(node)), tree.right_child(node));
        }
    }
    while ( !heap.empty() )
    {
        cut.push_back(heap.top().second);
        heap.pop();
    }
    std::sort(cut.begin(), cut.end());

    forest.lo.resize(tree.dim(), static_cast<int>(cut.size()));
    forest.hi.resize(tree.dim(), static_cast<int>(cut.size()));
    for ( std::size_t ii = 0; ii < cut.size(); ++ii )
    {
        forest.lo.col(static_cast<int>(ii)) = tree.node_lo(cut[ii]);
        forest.hi.col(static_cast<int>(ii)) = tree.node_hi(cut[ii]);
    }
    return forest;
}

/// External indices of the tree leaves whose (padded) boxes touch ANY box
/// of the forest, sorted ascending (deterministic order — required by the
/// distributed determinism discipline) and unique.
///
/// Typical use: `tree` bounds a rank's column points (or their leaf
/// boxes); `forest` is a remote rank's footprint summary; the result is
/// that rank's conservative candidate set.
template <class Volume>
std::vector<int> forest_query( const BVH<Volume>& tree,
                               const BoxForest&   forest )
{
    std::vector<int> hits;
    if ( tree.empty() || forest.empty() )
    {
        return hits;
    }
    BuildOptions exact;
    exact.relative_padding = 0.0; // the forest boxes are summaries already; keep them as given
    const BVH<AABB> forest_tree(forest.lo, forest.hi, exact);
    visit_pairs(
        tree, forest_tree,
        [&]( int a, int b )
        {
            return detail::boxes_overlap(tree.node_lo(a), tree.node_hi(a),
                                         forest_tree.node_lo(b), forest_tree.node_hi(b));
        },
        [&hits]( int leaf_index, int /*forest_box*/ )
        {
            hits.push_back(leaf_index);
            return true;
        } );
    std::sort(hits.begin(), hits.end());
    hits.erase(std::unique(hits.begin(), hits.end()), hits.end());
    return hits;
}

} // end namespace ellipsoid_tree
