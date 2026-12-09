// SPDX-License-Identifier: MIT
// Best-first branch and bound for closest / farthest distance queries on the
// bounding volume hierarchies (internal; used by object_tree.hpp).
//
// Closest: nodes are visited in order of a certified lower bound on the
// distance from the query to everything under them; a node is pruned when
// its bound exceeds (strictly) the k-th best distance found, so a leaf that
// could tie is always evaluated and ties go to the smaller index. Farthest is
// the mirror image with certified upper bounds. Leaves are ranked by the
// pairwise routine without the Newton polish (rank_closest: intersection
// kernel first, no witness points); the winners are then evaluated with the
// caller's options.
// The result therefore equals a brute-force loop that ranks every leaf the
// same way.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <tuple>
#include <type_traits>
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
// Small scratch vectors for the bounds below: on the stack up to kScratchDim,
// so the per-node bounds of a search do not allocate in low dimension.
inline constexpr int kScratchDim = 8;
struct ScratchVec
{
    double                                      buf[kScratchDim];
    std::vector<double>                         heap;
    Eigen::Map<Eigen::VectorXd>                 v;
    explicit ScratchVec( Eigen::Index d )
        : v(d <= kScratchDim ? buf : (heap.resize(static_cast<size_t>(d)), heap.data()), d) {}
};

template <class QR, class NR>
inline double center_separation_bound( const QR& q, const NR& n )
{
    const Eigen::Index d = ref_dim(n);
    ScratchVec cq(d), u(d);
    ref_center_into(n, u.v);
    ref_center_into(q, cq.v);
    u.v -= cq.v;
    const double un = u.v.norm();
    if ( !(un > 0.0) )
    {
        return 0.0;
    }
    u.v /= un;
    const double sq = support_value(q, u.v);
    u.v = -u.v;
    return std::max(0.0, -support_value(n, u.v) - sq);
}

template <class NR>
inline double center_separation_bound( const HalfspaceRef& H, const NR& n )
{
    const double nn = H.normal.norm();
    ScratchVec u(H.normal.size());
    u.v = -H.normal / nn;
    return std::max(0.0, -support_value(n, u.v) - H.offset / nn);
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
    // A point against a box node: the box distance is already (up to padding)
    // the exact distance, and dominates the center-line bound.
    if constexpr ( !(std::is_same<QR, PointRef>::value && std::is_same<typename Tree::volume_type, AABB>::value) )
    {
        lb = std::max(lb, H.with_node_volume(b, [&]( const auto& nr ) { return center_separation_bound(qr, nr); }));
    }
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

// Leaf pairs ranked directly, without a cheap object bound first: the
// ranking itself costs about as much as a bound.
template <class QR, class LR>
struct cheap_rank : std::false_type {};
template <> struct cheap_rank<PointRef, PointRef> : std::true_type {};
template <> struct cheap_rank<PointRef, AABBRef>  : std::true_type {};
template <> struct cheap_rank<PointRef, BallRef>  : std::true_type {};

// Bound on the distance between a query (frame f, view qr) and one object
// lr of a multi-object leaf node: the node bound, with the object's own
// box and shape in place of the node volume.
template <bool Far, class QR, class LR>
inline double object_bound( const QR& qr, const LR& lr, const DistanceFrame& f )
{
    const Eigen::Index d = ref_dim(lr);
    ScratchVec lo(d), hi(d);
    ref_box(lr, lo.v, hi.v);
    if constexpr ( Far )
    {
        return std::min(box_box_farthest(f.lo, f.hi, lo.v, hi.v), radius_about(lr, f.center) + f.radius);
    }
    else
    {
        return std::max(box_box_distance(f.lo, f.hi, lo.v, hi.v), center_separation_bound(qr, lr));
    }
}

// Lower bound on the closest distance between two objects: their boxes'
// distance and the center-line bound.
template <class RA, class RB>
inline double object_pair_bound( const RA& ra, const RB& rb )
{
    const Eigen::Index d = ref_dim(ra);
    ScratchVec alo(d), ahi(d), blo(d), bhi(d);
    ref_box(ra, alo.v, ahi.v);
    ref_box(rb, blo.v, bhi.v);
    return std::max(box_box_distance(alo.v, ahi.v, blo.v, bhi.v), center_separation_bound(ra, rb));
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
    double distance;
    int    index;
};

// Raw ranking value of one leaf (polish off); see rank_closest.
// cap: the current threshold (closest only); leaves provably beyond it may
// stop their solve early, since they cannot rank.
template <bool Far, class QR, class LR>
inline double rank_value( const QR& q, const LR& l, const DistanceOptions& raw,
                          double cap = std::numeric_limits<double>::infinity() )
{
    if constexpr ( Far )
    {
        (void)cap;
        return farthest(q, l, raw).distance;
    }
    else
    {
        return rank_closest(q, l, raw, cap);
    }
}

// Final result for a winner: the pairwise routine with the caller's options.
template <bool Far, class QR, class LR>
inline DistanceResult final_value( const QR& q, const LR& l, const DistanceOptions& opts )
{
    if constexpr ( Far )
    {
        return farthest(q, l, opts);
    }
    else
    {
        return closest(q, l, opts);
    }
}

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
    // Prune strictly beyond the threshold, so potential ties are evaluated;
    // at the threshold, prune when every leaf below has a larger index than
    // the current k-th best (it could only tie, and ties go to the smaller index).
    auto prunable = [&]( double bound, int min_index )
    {
        const double t = threshold();
        if ( Far ? (bound < t) : (bound > t) )
        {
            return true;
        }
        return bound == t && static_cast<int>(best.size()) >= k && min_index >= best.back().index;
    };

    // (key, smallest index below, node): the heap pops the smallest key, and
    // among equal keys the subtree with the smallest index (ties resolve early).
    // A single object of a multi-object leaf node enters as node -(k + 1),
    // k its tree-order position, keyed by its own bound.
    using Entry = std::tuple<double, int, int>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> heap;
    auto push = [&]( int b )
    {
        const double bound = node_bound(b);
        const int    mi    = H.min_external_index(b);
        if ( !prunable(bound, mi) )
        {
            heap.emplace(Far ? -bound : bound, mi, b);
        }
    };
    // Ranks one object and keeps it if it is among the k best so far.
    auto rank_object = [&]( int e )
    {
        const double cap  = Far ? std::numeric_limits<double>::infinity() : threshold();
        const double dist = T.with_leaf_ref(e, [&]( const auto& lr ) { return rank_value<Far>(qr, lr, raw, cap); });
        if ( static_cast<int>(best.size()) < k || better<Far>(dist, e, best.back().distance, best.back().index) )
        {
            const Ranked item{dist, e};
            auto pos = std::upper_bound(best.begin(), best.end(), item, []( const Ranked& x, const Ranked& y )
            {
                return better<Far>(x.distance, x.index, y.distance, y.index);
            });
            best.insert(pos, item);
            if ( static_cast<int>(best.size()) > k )
            {
                best.pop_back();
            }
        }
    };
    push(0);
    while ( !heap.empty() )
    {
        const Entry top = heap.top();
        heap.pop();
        const double bound = Far ? -std::get<0>(top) : std::get<0>(top);
        if ( prunable(bound, std::get<1>(top)) )
        {
            break; // later entries have larger keys, or equal keys and larger indices
        }
        const int b = std::get<2>(top);
        if ( b < 0 )
        {
            rank_object(H.object_at(-b - 1));
        }
        else if ( H.is_leaf(b) )
        {
            const std::pair<int, int> range = H.leaf_range(b);
            if ( range.second - range.first == 1 )
            {
                rank_object(H.object_at(range.first));
                continue;
            }
            for ( int kk = range.first; kk < range.second; ++kk )
            {
                const int e = H.object_at(kk);
                T.with_leaf_ref(e, [&]( const auto& lr )
                {
                    if constexpr ( cheap_rank<QR, std::decay_t<decltype(lr)>>::value )
                    {
                        rank_object(e);
                    }
                    else
                    {
                        const double bound = object_bound<Far>(qr, lr, f);
                        if ( !prunable(bound, e) )
                        {
                            heap.emplace(Far ? -bound : bound, e, -(kk + 1));
                        }
                    }
                    return 0;
                });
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
    for ( const Ranked& item : ranked )
    {
        DistanceResult r = T.with_leaf_ref(item.index, [&]( const auto& lr ) { return final_value<Far>(qr, lr, opts); });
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
template <bool Far, bool Self, bool Multi, class TA, class TB>
inline PairDistance best_pair_impl( const TA& A, const TB& B, const DistanceOptions& opts )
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
    // Smallest (ia, ib) any leaf pair under (a, b) can have, in the ranking's
    // pair order. Self pairs are ordered (min, max).
    auto least_pair = [&]( int a, int b )
    {
        const int ma = HA.min_external_index(a);
        const int mb = HB.min_external_index(b);
        if ( Self )
        {
            return std::make_pair(std::min(ma, mb), std::max(ma, mb));
        }
        return std::make_pair(ma, mb);
    };
    // Prune strictly beyond the best distance; at a tie, prune when no pair
    // below can have a smaller (ia, ib) than the best pair.
    auto prunable = [&]( double bd, const std::pair<int, int>& lp )
    {
        if ( Far ? (bd < out.distance) : (bd > out.distance) )
        {
            return true;
        }
        return bd == out.distance && out.index_a >= 0 && lp >= std::make_pair(out.index_a, out.index_b);
    };

    std::vector<std::tuple<double, int, int>> candidates; // object pairs of one leaf pair
    // (key, least pair, a, b): among equal keys the smallest pairs come first.
    using Entry = std::tuple<double, int, int, int, int>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> heap;
    auto push = [&]( int a, int b )
    {
        const double bd = bound(a, b);
        const std::pair<int, int> lp = least_pair(a, b);
        if ( !prunable(bd, lp) )
        {
            heap.emplace(Far ? -bd : bd, lp.first, lp.second, a, b);
        }
    };
    push(0, 0);
    while ( !heap.empty() )
    {
        const Entry top = heap.top();
        heap.pop();
        const double bd = Far ? -std::get<0>(top) : std::get<0>(top);
        if ( prunable(bd, std::make_pair(std::get<1>(top), std::get<2>(top))) )
        {
            break; // later entries have larger keys, or equal keys and larger pairs
        }
        const int a = std::get<3>(top);
        const int b = std::get<4>(top);
        const bool a_leaf = HA.is_leaf(a);
        const bool b_leaf = HB.is_leaf(b);
        // Ranks one object pair against the best so far.
        auto rank_pair = [&]( int ia, int ib )
        {
            if ( Self && ib < ia )
            {
                std::swap(ia, ib);
            }
            const double cap  = (Far || out.index_a < 0) ? std::numeric_limits<double>::infinity() : out.distance;
            const double dist = A.with_leaf_ref(ia, [&]( const auto& ra )
            {
                return B.with_leaf_ref(ib, [&]( const auto& rb ) { return rank_value<Far>(ra, rb, raw, cap); });
            });
            if ( out.index_a < 0 || better_pair<Far>(dist, ia, ib, out.distance, out.index_a, out.index_b) )
            {
                out.index_a  = ia;
                out.index_b  = ib;
                out.distance = dist;
            }
        };
        // Ranks the object pairs of two leaf nodes (of one, if diag). With
        // several pairs, each gets a cheap bound from the objects' boxes and
        // center line; pairs are then ranked in order of their bounds until
        // the bound passes the best distance.
        auto rank_leaf_pairs = [&]( int na_node, int nb_node, bool diag )
        {
            const std::pair<int, int> ra = HA.leaf_range(na_node);
            const std::pair<int, int> rb = HB.leaf_range(nb_node);
            const int na = ra.second - ra.first;
            const int nb = rb.second - rb.first;
            if ( Far || !Multi || (na == 1 && nb == 1) )
            {
                for ( int i = ra.first; i < ra.second; ++i )
                {
                    for ( int j = (diag ? i + 1 : rb.first); j < rb.second; ++j )
                    {
                        rank_pair(HA.object_at(i), HB.object_at(j));
                    }
                }
                return;
            }
            candidates.clear();
            for ( int i = ra.first; i < ra.second; ++i )
            {
                const int ia = HA.object_at(i);
                A.with_leaf_ref(ia, [&]( const auto& ref_a )
                {
                    for ( int j = (diag ? i + 1 : rb.first); j < rb.second; ++j )
                    {
                        const int ib = HB.object_at(j);
                        const double bd = B.with_leaf_ref(ib, [&]( const auto& ref_b )
                        {
                            return object_pair_bound(ref_a, ref_b);
                        });
                        const std::pair<int, int> lp = Self ? std::make_pair(std::min(ia, ib), std::max(ia, ib))
                                                            : std::make_pair(ia, ib);
                        if ( !prunable(bd, lp) )
                        {
                            candidates.emplace_back(bd, ia, ib);
                        }
                    }
                    return 0;
                });
            }
            std::sort(candidates.begin(), candidates.end());
            for ( const std::tuple<double, int, int>& c : candidates )
            {
                const int ia = std::get<1>(c), ib = std::get<2>(c);
                const std::pair<int, int> lp = Self ? std::make_pair(std::min(ia, ib), std::max(ia, ib))
                                                    : std::make_pair(ia, ib);
                if ( prunable(std::get<0>(c), lp) )
                {
                    if ( std::get<0>(c) > out.distance )
                    {
                        break; // the rest are farther
                    }
                    continue;
                }
                rank_pair(ia, ib);
            }
        };
        if ( Self && a == b )
        {
            if ( !a_leaf ) // pairs within one subtree: both halves, and across
            {
                push(HA.left_child(a), HA.left_child(a));
                push(HA.right_child(a), HA.right_child(a));
                push(HA.left_child(a), HA.right_child(a));
            }
            else // pairs within one leaf node
            {
                rank_leaf_pairs(a, a, true);
            }
            continue;
        }
        if ( a_leaf && b_leaf )
        {
            rank_leaf_pairs(a, b, false);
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
    DistanceResult best_result = A.with_leaf_ref(out.index_a, [&]( const auto& ra )
    {
        return B.with_leaf_ref(out.index_b, [&]( const auto& rb ) { return final_value<Far>(ra, rb, opts); });
    });
    out.distance = best_result.distance;
    out.bound    = best_result.bound;
    out.point_a  = std::move(best_result.a_point);
    out.point_b  = std::move(best_result.b_point);
    return out;
}

// Separate instantiations for one and several objects per leaf node, so
// the single-object path stays as lean as it was.
template <bool Far, bool Self, class TA, class TB>
inline PairDistance best_pair( const TA& A, const TB& B, const DistanceOptions& opts )
{
    if ( A.bvh().options().leaf_size > 1 || B.bvh().options().leaf_size > 1 )
    {
        return best_pair_impl<Far, Self, true>(A, B, opts);
    }
    return best_pair_impl<Far, Self, false>(A, B, opts);
}

} // end namespace detail
} // end namespace ellipsoid_tree
