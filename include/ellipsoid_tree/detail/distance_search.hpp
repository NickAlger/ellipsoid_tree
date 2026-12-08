// SPDX-License-Identifier: MIT
// Best-first branch and bound for closest / farthest distance queries on the
// bounding volume hierarchies (internal; used by object_tree.hpp).
//
// Closest: nodes are visited in order of a certified lower bound on the
// distance from the query to everything under them; a node is pruned when
// its bound exceeds (strictly) the k-th best distance found, so a leaf that
// could tie is always evaluated and ties go to the smaller index. Farthest is
// the mirror image with certified upper bounds. Leaves are ranked by the
// pairwise routine without the Newton polish; the winners are then polished.
// The result therefore equals a brute-force loop that ranks every leaf the
// same way.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <tuple>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "ellipsoid_tree/bvh.hpp"
#include "ellipsoid_tree/distances.hpp"

namespace ellipsoid_tree {
namespace detail {

// ---- node bounds ----

// Distance between two boxes (0 if they overlap); infinite boxes are fine.
inline double box_box_distance( const VecRef& alo, const VecRef& ahi, const VecRef& blo, const VecRef& bhi )
{
    double acc = 0.0;
    for ( int k = 0; k < alo.size(); ++k )
    {
        const double gap = std::max(0.0, std::max(blo(k) - ahi(k), alo(k) - bhi(k)));
        acc += gap * gap;
    }
    return std::sqrt(acc);
}

// Farthest distance between two boxes (exact for the boxes).
inline double box_box_farthest( const VecRef& alo, const VecRef& ahi, const VecRef& blo, const VecRef& bhi )
{
    double acc = 0.0;
    for ( int k = 0; k < alo.size(); ++k )
    {
        const double gap = std::max(std::abs(ahi(k) - blo(k)), std::abs(bhi(k) - alo(k)));
        acc += gap * gap;
    }
    return std::sqrt(acc);
}

// Certified lower bound on the closest distance between two convex views from
// the direction between their centers: min_N u.y - max_Q u.x.
template <class QR, class NR>
inline double center_separation_bound( const QR& q, const NR& n )
{
    Eigen::VectorXd u = ref_center(n) - ref_center(q);
    const double un = u.norm();
    if ( !(un > 0.0) )
    {
        return 0.0;
    }
    u /= un;
    return std::max(0.0, -support_value(n, Eigen::VectorXd(-u)) - support_value(q, u));
}

template <class NR>
inline double center_separation_bound( const HalfspaceRef& H, const NR& n )
{
    const double nn = H.normal.norm();
    const Eigen::VectorXd u = H.normal / nn;
    return std::max(0.0, -support_value(n, Eigen::VectorXd(-u)) - H.offset / nn);
}

// Radius of a view about a center: an upper bound on max ||x - c|| over it.
template <class R>
inline double radius_about( const R& r, const Eigen::Ref<const Eigen::VectorXd>& c )
{
    return std::sqrt(farthest_from(c, r, false).bound);
}

// A query (or node) prepared for distance bounds: padded box, center, radius.
struct DistanceFrame
{
    Eigen::VectorXd lo, hi;
    Eigen::VectorXd center;
    double          radius = 0.0;
};

template <class Tree, class QR>
inline double closest_node_bound( const Tree& T, int b, const DistanceFrame& f, const QR& qr )
{
    const auto& H = T.bvh();
    double lb = box_box_distance(f.lo, f.hi, H.node_lo(b), H.node_hi(b));
    lb = std::max(lb, H.with_node_volume(b, [&]( const auto& nr ) { return center_separation_bound(qr, nr); }));
    return lb;
}

template <class Tree>
inline double farthest_node_bound( const Tree& T, int b, const DistanceFrame& f )
{
    const auto& H = T.bvh();
    const double ub_box = box_box_farthest(f.lo, f.hi, H.node_lo(b), H.node_hi(b));
    const double ub_vol = H.with_node_volume(b, [&]( const auto& nr ) { return radius_about(nr, f.center); }) + f.radius;
    return std::min(ub_box, ub_vol);
}

// ---- single query ----

// Ranking key: smaller is better. Closest: (distance, index); farthest: (-distance, index).
template <bool Far>
inline bool better( double da, int ia, double db, int ib )
{
    if ( Far )
    {
        return (da > db) || (da == db && ia < ib);
    }
    return (da < db) || (da == db && ia < ib);
}

struct Ranked
{
    double         distance;
    int            index;
    DistanceResult result;
};

// The k best leaves for the query view qr (k >= 1), sorted best first, unpolished.
template <bool Far, class Tree, class QR>
inline std::vector<Ranked> best_first( const Tree& T, const QR& qr, const DistanceFrame& f, int k,
                                       const DistanceOptions& raw )
{
    std::vector<Ranked> best; // sorted, at most k
    const auto& H = T.bvh();
    if ( H.num_nodes() == 0 || k <= 0 )
    {
        return best;
    }
    auto threshold = [&]()
    {
        if ( static_cast<int>(best.size()) < k )
        {
            return Far ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity();
        }
        return best.back().distance;
    };
    auto node_bound = [&]( int b )
    {
        if constexpr ( Far )
        {
            return farthest_node_bound(T, b, f);
        }
        else
        {
            return closest_node_bound(T, b, f, qr);
        }
    };
    // Prune strictly beyond the threshold, so potential ties are evaluated.
    auto prunable = [&]( double bound )
    {
        const double t = threshold();
        return Far ? (bound < t) : (bound > t);
    };

    using Entry = std::pair<double, int>; // (key, node); the heap pops the smallest key
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> heap;
    auto push = [&]( int b )
    {
        const double bound = node_bound(b);
        if ( !prunable(bound) )
        {
            heap.emplace(Far ? -bound : bound, b);
        }
    };
    push(0);
    while ( !heap.empty() )
    {
        const Entry top = heap.top();
        heap.pop();
        const double bound = Far ? -top.first : top.first;
        if ( prunable(bound) )
        {
            break; // every remaining node is at least as far from winning
        }
        const int b = top.second;
        if ( H.is_leaf(b) )
        {
            const int e = H.external_index(b);
            DistanceResult r = T.with_leaf_ref(e, [&]( const auto& lr )
            {
                if constexpr ( Far )
                {
                    return farthest(qr, lr, raw);
                }
                else
                {
                    return closest(qr, lr, raw);
                }
            });
            const double dist = r.distance;
            if ( static_cast<int>(best.size()) < k || better<Far>(dist, e, best.back().distance, best.back().index) )
            {
                Ranked item{dist, e, std::move(r)};
                auto pos = std::upper_bound(best.begin(), best.end(), item, []( const Ranked& x, const Ranked& y )
                {
                    return better<Far>(x.distance, x.index, y.distance, y.index);
                });
                best.insert(pos, std::move(item));
                if ( static_cast<int>(best.size()) > k )
                {
                    best.pop_back();
                }
            }
        }
        else
        {
            push(H.left_child(b));
            push(H.right_child(b));
        }
    }
    return best;
}

// Ranks with the polish off, then polishes the winners.
template <bool Far, class Tree, class QR>
inline std::vector<ObjectDistance> nearest_objects( const Tree& T, const QR& qr, const DistanceFrame& f, int k,
                                                    const DistanceOptions& opts )
{
    DistanceOptions raw = opts;
    raw.polish = false;
    std::vector<Ranked> ranked = best_first<Far>(T, qr, f, k, raw);
    std::vector<ObjectDistance> out;
    out.reserve(ranked.size());
    for ( Ranked& item : ranked )
    {
        DistanceResult r = std::move(item.result);
        if ( opts.polish )
        {
            r = T.with_leaf_ref(item.index, [&]( const auto& lr )
            {
                if constexpr ( Far )
                {
                    return farthest(qr, lr, opts);
                }
                else
                {
                    return closest(qr, lr, opts);
                }
            });
        }
        out.push_back(ObjectDistance{item.index, r.distance, r.bound, std::move(r.a_point), std::move(r.b_point)});
    }
    return out;
}

// ---- two trees ----

template <class TA, class TB>
inline double closest_pair_bound( const TA& A, int a, const TB& B, int b )
{
    const auto& HA = A.bvh();
    const auto& HB = B.bvh();
    double lb = box_box_distance(HA.node_lo(a), HA.node_hi(a), HB.node_lo(b), HB.node_hi(b));
    lb = std::max(lb, HA.with_node_volume(a, [&]( const auto& va )
    {
        return HB.with_node_volume(b, [&]( const auto& vb ) { return center_separation_bound(va, vb); });
    }));
    return lb;
}

template <class TA, class TB>
inline double farthest_pair_bound( const TA& A, int a, const TB& B, int b )
{
    const auto& HA = A.bvh();
    const auto& HB = B.bvh();
    const double ub_box = box_box_farthest(HA.node_lo(a), HA.node_hi(a), HB.node_lo(b), HB.node_hi(b));
    const double ub_vol = HB.with_node_volume(b, [&]( const auto& vb )
    {
        const Eigen::VectorXd cb = ref_center(vb);
        return radius_about(vb, cb) + HA.with_node_volume(a, [&]( const auto& va ) { return radius_about(va, cb); });
    });
    return std::min(ub_box, ub_vol);
}

// Pair ranking: (distance, ia, ib) with the distance direction as for single queries.
template <bool Far>
inline bool better_pair( double da, int ia, int ib, double db, int ja, int jb )
{
    if ( da != db )
    {
        return Far ? (da > db) : (da < db);
    }
    return std::make_pair(ia, ib) < std::make_pair(ja, jb);
}

// Best leaf pair of trees A and B (Self: one tree, pairs (i, j) with i < j).
template <bool Far, bool Self, class TA, class TB>
inline PairDistance best_pair( const TA& A, const TB& B, const DistanceOptions& opts )
{
    PairDistance out{-1, -1, Far ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity(),
                     0.0, Eigen::VectorXd(), Eigen::VectorXd()};
    const auto& HA = A.bvh();
    const auto& HB = B.bvh();
    if ( HA.num_nodes() == 0 || HB.num_nodes() == 0 )
    {
        return out;
    }
    DistanceOptions raw = opts;
    raw.polish = false;

    auto bound = [&]( int a, int b )
    {
        if constexpr ( Far )
        {
            return farthest_pair_bound(A, a, B, b);
        }
        else
        {
            return closest_pair_bound(A, a, B, b);
        }
    };
    auto prunable = [&]( double bd ) { return Far ? (bd < out.distance) : (bd > out.distance); };

    using Entry = std::tuple<double, int, int>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> heap;
    auto push = [&]( int a, int b )
    {
        const double bd = bound(a, b);
        if ( !prunable(bd) )
        {
            heap.emplace(Far ? -bd : bd, a, b);
        }
    };
    push(0, 0);
    DistanceResult best_result;
    while ( !heap.empty() )
    {
        const Entry top = heap.top();
        heap.pop();
        const double bd = Far ? -std::get<0>(top) : std::get<0>(top);
        if ( prunable(bd) )
        {
            break;
        }
        const int a = std::get<1>(top);
        const int b = std::get<2>(top);
        const bool a_leaf = HA.is_leaf(a);
        const bool b_leaf = HB.is_leaf(b);
        if ( Self && a == b )
        {
            if ( !a_leaf ) // pairs within one subtree: both halves, and across
            {
                push(HA.left_child(a), HA.left_child(a));
                push(HA.right_child(a), HA.right_child(a));
                push(HA.left_child(a), HA.right_child(a));
            }
            continue;
        }
        if ( a_leaf && b_leaf )
        {
            int ia = HA.external_index(a);
            int ib = HB.external_index(b);
            if ( Self && ib < ia )
            {
                std::swap(ia, ib);
            }
            DistanceResult r = A.with_leaf_ref(ia, [&]( const auto& ra )
            {
                return B.with_leaf_ref(ib, [&]( const auto& rb )
                {
                    if constexpr ( Far )
                    {
                        return farthest(ra, rb, raw);
                    }
                    else
                    {
                        return closest(ra, rb, raw);
                    }
                });
            });
            if ( out.index_a < 0 || better_pair<Far>(r.distance, ia, ib, out.distance, out.index_a, out.index_b) )
            {
                out.index_a  = ia;
                out.index_b  = ib;
                out.distance = r.distance;
                best_result  = std::move(r);
            }
            continue;
        }
        const double size_a = a_leaf ? -1.0 : HA.node_measure(a);
        const double size_b = b_leaf ? -1.0 : HB.node_measure(b);
        if ( size_a >= size_b )
        {
            push(HA.left_child(a), b);
            push(HA.right_child(a), b);
        }
        else
        {
            push(a, HB.left_child(b));
            push(a, HB.right_child(b));
        }
    }
    if ( out.index_a < 0 )
    {
        return out;
    }
    if ( opts.polish )
    {
        best_result = A.with_leaf_ref(out.index_a, [&]( const auto& ra )
        {
            return B.with_leaf_ref(out.index_b, [&]( const auto& rb )
            {
                if constexpr ( Far )
                {
                    return farthest(ra, rb, opts);
                }
                else
                {
                    return closest(ra, rb, opts);
                }
            });
        });
    }
    out.distance = best_result.distance;
    out.bound    = best_result.bound;
    out.point_a  = std::move(best_result.a_point);
    out.point_b  = std::move(best_result.b_point);
    return out;
}

} // end namespace detail
} // end namespace ellipsoid_tree
