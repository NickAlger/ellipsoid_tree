#pragma once
// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree

/// @file
/// @brief Spatial trees over leaf objects: AABBTree<Leaf>, BallTree<Leaf>,
/// EllipsoidTree<Leaf>, named by the shape of their internal nodes and
/// generic over the leaf type (Point, AABB, Ball, Ellipsoid, Simplex).
///
/// Each is a thin class over ObjectTree<Leaf, Volume>: leaf storage (plus
/// optional per-leaf precomputed data) and a BVH<Volume>. Queries descend the
/// BVH, screening every node by its padded AABB and then by its family
/// volume, and decide each surviving leaf with the exact kernel from
/// intersections.hpp. Because the narrow phase is the same kernel that
/// intersects() calls, tree.collisions(q) returns exactly
/// { i : intersects(q, objects[i]) } for the objects the tree was built from.
/// The tree does not keep those objects: it stores only what its queries
/// read, in flat arrays laid out in tree order, and object(i) returns a
/// reconstructed copy.
///
/// collisions(query) returns the indices of objects intersecting the query
/// (order unspecified); collisions_batch(...) runs many queries with
/// parallel_for. collision_pairs(treeA, treeB) and self_collision_pairs() use
/// dual-tree descent; the two trees may differ in node family and leaf type.

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "ellipsoid_tree/geometry.hpp"
#include "ellipsoid_tree/intersections.hpp"
#include "ellipsoid_tree/bvh.hpp"
#include "ellipsoid_tree/distances.hpp"
#include "ellipsoid_tree/detail/distance_search.hpp"
#include "ellipsoid_tree/detail/parallel_for.hpp"

namespace ellipsoid_tree {

namespace detail {

inline void require_unit_tau( const BuildOptions& opts, const char* who )
{
    if ( opts.tau != 1.0 )
    {
        throw std::invalid_argument(std::string("ellipsoid_tree::") + who
                                    + ": BuildOptions::tau applies only to Ellipsoid and Ball leaves");
    }
}

inline void require_positive_tau( double tau, const char* who )
{
    if ( !(tau > 0.0) )
    {
        throw std::invalid_argument(std::string("ellipsoid_tree::") + who + ": tau must be positive");
    }
}

/// Leaf storage per leaf type. Provides size(), dim(), object(i) (a
/// reconstructed copy), with_leaf_ref(i, fn) (calls fn with the kernel view of
/// leaf i), prepare(opts) (validation, build-time scaling and precomputation)
/// and set_order(perm) (layout after the topology is built).
template <class Leaf> class LeafStore;

// Each store keeps only the data its kernels read, in flat arrays laid out in
// tree order: one contiguous column per leaf, so sibling leaves are adjacent
// in memory. The input objects are copied in, used during the build, and
// released by set_order; object(i) reconstructs a copy from the flat data.
// pos_[e] is the column of external object e. Before set_order (during the
// build) the views point into the input copy.

// Columns of a (rows, n) matrix permuted into tree order: out.col(k) = in.col(perm[k]).
inline Eigen::MatrixXd tree_ordered( const Eigen::MatrixXd& in, const std::vector<int>& perm )
{
    Eigen::MatrixXd out(in.rows(), in.cols());
    for ( int k = 0; k < static_cast<int>(perm.size()); ++k )
    {
        out.col(k) = in.col(perm[k]);
    }
    return out;
}

inline std::vector<int> inverse_permutation( const std::vector<int>& perm )
{
    std::vector<int> pos(perm.size());
    for ( int k = 0; k < static_cast<int>(perm.size()); ++k )
    {
        pos[perm[k]] = k;
    }
    return pos;
}

template <>
class LeafStore<Point>
{
public:
    LeafStore() = default;
    explicit LeafStore( const Eigen::Ref<const Eigen::MatrixXd>& X ) : X_(X) {}
    explicit LeafStore( const std::vector<Point>& pts )
    {
        const int n = static_cast<int>(pts.size());
        const int d = (n > 0) ? static_cast<int>(pts[0].x.size()) : 0;
        X_.resize(d, n);
        for ( int ii = 0; ii < n; ++ii )
        {
            if ( pts[ii].x.size() != d )
            {
                throw std::invalid_argument("ellipsoid_tree: inconsistent point dimensions");
            }
            X_.col(ii) = pts[ii].x;
        }
    }

    int   size() const          { return static_cast<int>(X_.cols()); }
    int   dim() const           { return static_cast<int>(X_.rows()); }
    Point object( int ii ) const { return Point{X_.col(ii)}; }
    /// The points as columns of a (dim, n) matrix.
    const Eigen::MatrixXd& points() const { return X_; }

    void prepare( const BuildOptions& opts ) { require_unit_tau(opts, "tree of points"); }
    void set_order( const std::vector<int>& ) {} // points() is part of the API; already flat

    template <class Fn>
    auto with_leaf_ref( int e, Fn&& fn ) const { return fn(PointRef{X_.col(e)}); }

private:
    Eigen::MatrixXd X_;
};

template <>
class LeafStore<AABB>
{
public:
    LeafStore() = default;
    explicit LeafStore( std::vector<AABB> boxes ) : objects_(std::move(boxes))
    {
        n_ = static_cast<int>(objects_.size());
        d_ = objects_.empty() ? 0 : static_cast<int>(objects_[0].lo.size());
    }

    int  size() const { return n_; }
    int  dim() const  { return d_; }
    AABB object( int ii ) const
    {
        if ( pos_.empty() )
        {
            return objects_[ii];
        }
        return AABB{lo_.col(pos_[ii]), hi_.col(pos_[ii])};
    }

    void prepare( const BuildOptions& opts )
    {
        require_unit_tau(opts, "tree of boxes");
        for ( const AABB& B : objects_ )
        {
            if ( B.lo.size() != dim() || B.hi.size() != dim() )
            {
                throw std::invalid_argument("ellipsoid_tree: inconsistent box dimensions");
            }
        }
    }

    // Moves the boxes into flat tree-order arrays and releases the objects.
    void set_order( const std::vector<int>& perm )
    {
        lo_.resize(d_, n_);
        hi_.resize(d_, n_);
        for ( int k = 0; k < n_; ++k )
        {
            lo_.col(k) = objects_[perm[k]].lo;
            hi_.col(k) = objects_[perm[k]].hi;
        }
        pos_ = inverse_permutation(perm);
        std::vector<AABB>().swap(objects_);
    }

    template <class Fn>
    auto with_leaf_ref( int e, Fn&& fn ) const
    {
        if ( pos_.empty() )
        {
            return fn(AABBRef{objects_[e].lo, objects_[e].hi});
        }
        const int k = pos_[e];
        return fn(AABBRef{lo_.col(k), hi_.col(k)});
    }

private:
    int               n_ = 0, d_ = 0;
    std::vector<AABB> objects_; // input copy, released after the build
    std::vector<int>  pos_;
    Eigen::MatrixXd   lo_, hi_; // (d, n), tree order
};

template <>
class LeafStore<Ball>
{
public:
    LeafStore() = default;
    explicit LeafStore( std::vector<Ball> balls ) : objects_(std::move(balls))
    {
        n_ = static_cast<int>(objects_.size());
        d_ = objects_.empty() ? 0 : static_cast<int>(objects_[0].center.size());
    }

    int  size() const { return n_; }
    int  dim() const  { return d_; }
    Ball object( int ii ) const
    {
        if ( pos_.empty() )
        {
            return objects_[ii];
        }
        return Ball{center_.col(pos_[ii]), radius_(pos_[ii])};
    }

    void prepare( const BuildOptions& opts )
    {
        require_positive_tau(opts.tau, "tree of balls");
        for ( Ball& B : objects_ )
        {
            if ( B.center.size() != dim() || !(B.radius >= 0.0) )
            {
                throw std::invalid_argument("ellipsoid_tree: inconsistent ball dimensions or negative radius");
            }
            if ( opts.tau != 1.0 )
            {
                B.radius *= opts.tau;
            }
        }
    }

    // Moves the balls into flat tree-order arrays and releases the objects.
    void set_order( const std::vector<int>& perm )
    {
        center_.resize(d_, n_);
        radius_.resize(n_);
        for ( int k = 0; k < n_; ++k )
        {
            center_.col(k) = objects_[perm[k]].center;
            radius_(k)     = objects_[perm[k]].radius;
        }
        pos_ = inverse_permutation(perm);
        std::vector<Ball>().swap(objects_);
    }

    void rescale( double factor, const BuildOptions& )
    {
        radius_ *= factor;
    }

    template <class Fn>
    auto with_leaf_ref( int e, Fn&& fn ) const
    {
        if ( pos_.empty() )
        {
            return fn(BallRef{objects_[e].center, objects_[e].radius});
        }
        const int k = pos_[e];
        return fn(BallRef{center_.col(k), radius_(k)});
    }

private:
    int               n_ = 0, d_ = 0;
    std::vector<Ball> objects_; // input copy, released after the build
    std::vector<int>  pos_;
    Eigen::MatrixXd   center_; // (d, n), tree order
    Eigen::VectorXd   radius_; // (n), tree order
};

template <>
class LeafStore<Ellipsoid>
{
public:
    LeafStore() = default;
    explicit LeafStore( std::vector<Ellipsoid> ellipsoids ) : objects_(std::move(ellipsoids))
    {
        n_ = static_cast<int>(objects_.size());
        d_ = objects_.empty() ? 0 : static_cast<int>(objects_[0].mu.size());
    }

    int  size() const       { return n_; }
    int  dim() const        { return d_; }
    bool precomputed() const { return precomputed_; }

    // Reconstructed from the stored data: Sigma = Q diag(lambda) Q^T when the
    // eigendecompositions are precomputed (equal to the input up to rounding).
    Ellipsoid object( int ii ) const
    {
        if ( pos_.empty() )
        {
            return objects_[ii];
        }
        const int k = pos_[ii];
        if ( precomputed_ )
        {
            const Eigen::Map<const Eigen::MatrixXd> Q(Q_.col(k).data(), d_, d_);
            return Ellipsoid{mu_.col(k), Q * lambda_.col(k).asDiagonal() * Q.transpose()};
        }
        return Ellipsoid{mu_.col(k), Eigen::Map<const Eigen::MatrixXd>(Sigma_.col(k).data(), d_, d_)};
    }

    void prepare( const BuildOptions& opts )
    {
        require_positive_tau(opts.tau, "tree of ellipsoids");
        const int d = dim();
        for ( Ellipsoid& E : objects_ )
        {
            if ( E.mu.size() != d || E.Sigma.rows() != d || E.Sigma.cols() != d )
            {
                throw std::invalid_argument("ellipsoid_tree: inconsistent ellipsoid dimensions");
            }
            if ( opts.tau != 1.0 )
            {
                E.Sigma *= opts.tau * opts.tau;
            }
        }
        precomputed_ = opts.precompute;
        if ( precomputed_ )
        {
            Q_.resize(d * d, n_);
            lambda_.resize(d, n_);
            parallel_for(0, n_, [&]( std::ptrdiff_t aa, std::ptrdiff_t bb )
            {
                for ( std::ptrdiff_t ii = aa; ii < bb; ++ii )
                {
                    SymmetricEigen es = symmetric_eigen(objects_[ii].Sigma);
                    Q_.col(ii) = Eigen::Map<const Eigen::VectorXd>(es.Q.data(), d * d);
                    lambda_.col(ii) = es.lambda;
                }
            }, opts.num_threads);
        }
    }

    // Moves the centers (and Q, lambda, or Sigma) into flat tree-order arrays
    // and releases the objects.
    void set_order( const std::vector<int>& perm )
    {
        mu_.resize(d_, n_);
        for ( int k = 0; k < n_; ++k )
        {
            mu_.col(k) = objects_[perm[k]].mu;
        }
        if ( precomputed_ )
        {
            Q_      = tree_ordered(Q_, perm);
            lambda_ = tree_ordered(lambda_, perm);
        }
        else
        {
            Sigma_.resize(d_ * d_, n_);
            for ( int k = 0; k < n_; ++k )
            {
                Sigma_.col(k) = Eigen::Map<const Eigen::VectorXd>(objects_[perm[k]].Sigma.data(), d_ * d_);
            }
        }
        pos_ = inverse_permutation(perm);
        std::vector<Ellipsoid>().swap(objects_);
    }

    void rescale( double factor, const BuildOptions& )
    {
        const double f2 = factor * factor;
        if ( precomputed_ )
        {
            lambda_ *= f2;
        }
        else
        {
            Sigma_ *= f2;
        }
    }

    template <class Fn>
    auto with_leaf_ref( int e, Fn&& fn ) const
    {
        if ( pos_.empty() ) // during the build
        {
            if ( precomputed_ )
            {
                return fn(EllipsoidRef{objects_[e].mu, Eigen::Map<const Eigen::MatrixXd>(Q_.col(e).data(), d_, d_),
                                       lambda_.col(e)});
            }
            const EllipsoidEigen ee = ellipsoid_eigen(objects_[e]);
            return fn(ee.ref());
        }
        const int k = pos_[e];
        if ( precomputed_ )
        {
            return fn(EllipsoidRef{mu_.col(k), Eigen::Map<const Eigen::MatrixXd>(Q_.col(k).data(), d_, d_),
                                   lambda_.col(k)});
        }
        const SymmetricEigen es = symmetric_eigen(Eigen::Map<const Eigen::MatrixXd>(Sigma_.col(k).data(), d_, d_));
        return fn(EllipsoidRef{mu_.col(k), es.Q, es.lambda});
    }

private:
    int                    n_ = 0, d_ = 0;
    std::vector<Ellipsoid> objects_; // input copy, released after the build
    bool                   precomputed_ = false;
    std::vector<int>       pos_;
    Eigen::MatrixXd        mu_;     // (d, n): centers, tree order
    Eigen::MatrixXd        Q_;      // (d*d, n): eigenvectors, column-major per leaf (precompute)
    Eigen::MatrixXd        lambda_; // (d, n): eigenvalues (precompute)
    Eigen::MatrixXd        Sigma_;  // (d*d, n): shape matrices (no precompute)
};

template <>
class LeafStore<Simplex>
{
public:
    LeafStore() = default;
    explicit LeafStore( std::vector<Simplex> simplices ) : objects_(std::move(simplices))
    {
        n_ = static_cast<int>(objects_.size());
        d_ = objects_.empty() ? 0 : static_cast<int>(objects_[0].V.rows());
    }

    int  size() const { return n_; }
    int  dim() const  { return d_; }
    Simplex object( int ii ) const
    {
        if ( pos_.empty() )
        {
            return objects_[ii];
        }
        const int k = pos_[ii];
        return Simplex{V_.middleCols(voff_[k], voff_[k + 1] - voff_[k])};
    }

    void prepare( const BuildOptions& opts )
    {
        require_unit_tau(opts, "tree of simplices");
        const int d = dim();
        for ( const Simplex& S : objects_ )
        {
            if ( S.V.rows() != d || S.V.cols() < 1 )
            {
                throw std::invalid_argument("ellipsoid_tree: inconsistent simplex dimensions");
            }
        }
        precomputed_ = opts.precompute;
        A_tmp_.clear();
        b_tmp_.clear();
        if ( precomputed_ )
        {
            A_tmp_.resize(n_);
            b_tmp_.resize(n_);
            parallel_for(0, n_, [&]( std::ptrdiff_t aa, std::ptrdiff_t bb )
            {
                for ( std::ptrdiff_t ii = aa; ii < bb; ++ii )
                {
                    std::pair<Eigen::MatrixXd, Eigen::VectorXd> Ab = simplex_transform(objects_[ii].V);
                    A_tmp_[ii] = std::move(Ab.first);
                    b_tmp_[ii] = std::move(Ab.second);
                }
            }, opts.num_threads);
        }
    }

    // Moves the vertices and affine maps into three flat tree-order arrays
    // (simplices may have different vertex counts, hence offsets) and
    // releases the objects.
    void set_order( const std::vector<int>& perm )
    {
        const int n = n_, d = d_;
        voff_.assign(n + 1, 0);
        for ( int k = 0; k < n; ++k )
        {
            voff_[k + 1] = voff_[k] + static_cast<int>(objects_[perm[k]].V.cols());
        }
        V_.resize(d, voff_[n]);
        for ( int k = 0; k < n; ++k )
        {
            V_.middleCols(voff_[k], voff_[k + 1] - voff_[k]) = objects_[perm[k]].V;
        }
        if ( precomputed_ )
        {
            A_.resize(static_cast<std::size_t>(voff_[n]) * d);
            b_.resize(static_cast<std::size_t>(voff_[n]));
            for ( int k = 0; k < n; ++k )
            {
                const int e = perm[k], K = voff_[k + 1] - voff_[k];
                Eigen::Map<Eigen::MatrixXd>(A_.data() + static_cast<std::size_t>(voff_[k]) * d, K, d) = A_tmp_[e];
                Eigen::Map<Eigen::VectorXd>(b_.data() + voff_[k], K) = b_tmp_[e];
            }
            std::vector<Eigen::MatrixXd>().swap(A_tmp_);
            std::vector<Eigen::VectorXd>().swap(b_tmp_);
        }
        pos_ = inverse_permutation(perm);
        std::vector<Simplex>().swap(objects_);
    }

    template <class Fn>
    auto with_leaf_ref( int e, Fn&& fn ) const
    {
        if ( pos_.empty() ) // during the build
        {
            const bool pre = precomputed_ && !A_tmp_.empty();
            return fn(SimplexRef{objects_[e].V, pre ? A_tmp_[e].data() : nullptr, pre ? b_tmp_[e].data() : nullptr});
        }
        const int k = pos_[e], K = voff_[k + 1] - voff_[k];
        const Eigen::Map<const Eigen::MatrixXd> V(V_.data() + static_cast<std::size_t>(voff_[k]) * d_, d_, K);
        return fn(SimplexRef{V, precomputed_ ? A_.data() + static_cast<std::size_t>(voff_[k]) * d_ : nullptr,
                             precomputed_ ? b_.data() + voff_[k] : nullptr});
    }

    Eigen::VectorXd affine_coordinates( int ii, const Eigen::Ref<const Eigen::VectorXd>& p ) const
    {
        return with_leaf_ref(ii, [&]( const SimplexRef& S )
        {
            return with_affine_map(S, [&]( const auto& A, const auto& b ) { return Eigen::VectorXd(A * p + b); });
        });
    }

private:
    int                          n_ = 0, d_ = 0;
    std::vector<Simplex>         objects_; // input copy, released after the build
    bool                         precomputed_ = false;
    std::vector<int>             pos_;
    std::vector<int>             voff_; // tree position -> first vertex column (n + 1 entries)
    Eigen::MatrixXd              V_;    // (d, total vertices): vertices, tree order
    std::vector<double>          A_;    // affine maps, (K, d) column-major per simplex, tree order
    std::vector<double>          b_;    // offsets, K per simplex, tree order
    std::vector<Eigen::MatrixXd> A_tmp_; // per-object maps until set_order
    std::vector<Eigen::VectorXd> b_tmp_;
};


template <class Query>
struct PreparedQuery
{
    const Query&    q;
    Eigen::VectorXd lo;
    Eigen::VectorXd hi;

    PreparedQuery( const Query& query, double relative_padding ) : q(query)
    {
        AABB bb = bounding_box(q);
        lo = std::move(bb.lo);
        hi = std::move(bb.hi);
        pad_box(lo, hi, relative_padding);
    }

    template <class Fn>
    auto with_ref( Fn&& fn ) const { return with_ref_impl(q, std::forward<Fn>(fn)); }

private:
    template <class Fn>
    static auto with_ref_impl( const Query& query, Fn&& fn ) { return detail::with_ref(query, 1.0, std::forward<Fn>(fn)); }
};

template <>
struct PreparedQuery<Ellipsoid>
{
    EllipsoidEigen  ee;
    Eigen::VectorXd lo;
    Eigen::VectorXd hi;

    PreparedQuery( const Ellipsoid& query, double relative_padding ) : ee(ellipsoid_eigen(query))
    {
        lo.resize(ee.mu.size());
        hi.resize(ee.mu.size());
        ref_box(ee.ref(), lo, hi);
        pad_box(lo, hi, relative_padding);
    }

    template <class Fn>
    auto with_ref( Fn&& fn ) const { return fn(ee.ref()); }
};

template <>
struct PreparedQuery<Halfspace>
{
    const Halfspace& q;
    Eigen::VectorXd  lo;
    Eigen::VectorXd  hi;

    PreparedQuery( const Halfspace& query, double ) : q(query)
    {
        const double inf = std::numeric_limits<double>::infinity();
        lo = Eigen::VectorXd::Constant(q.normal.size(), -inf);
        hi = Eigen::VectorXd::Constant(q.normal.size(),  inf);
    }

    template <class Fn>
    auto with_ref( Fn&& fn ) const { return fn(HalfspaceRef{q.normal, q.offset}); }
};

// Node test between a query (or node) view and a node volume view. It only
// has to be sound (never reject an overlap), so it may be weaker than exact.
// The default is the exact kernel. Box-box needs nothing beyond the AABB
// screening already done; a simplex query against a box node uses the AABB
// screening alone (the LP would cost more than descending). Ellipsoid pairs
// use the one-point K(s0) certificate: it prunes nearly everything the exact
// test prunes, at a small fraction of the cost.
template <class QRef, class NRef>
inline bool node_test( const QRef& q, const NRef& n ) { return kernel(q, n); }
inline bool node_test( const EllipsoidRef& q, const EllipsoidRef& n ) { return !ellipsoids_certified_disjoint(q, n); }
inline bool node_test( const AABBRef&, const AABBRef& )    { return true; }
inline bool node_test( const SimplexRef&, const AABBRef& ) { return true; }
inline bool node_test( const AABBRef&, const SimplexRef& ) { return true; }

// Screening the objects of a multi-object leaf node by their own boxes
// before the exact test (with one object per leaf node, the leaf box
// already did it). Skipped where the exact test costs about as much as a
// box test.
template <class RA, class RB>
struct box_screen_pays : std::true_type {};
template <> struct box_screen_pays<PointRef, PointRef> : std::false_type {};
template <> struct box_screen_pays<PointRef, AABBRef>  : std::false_type {};
template <> struct box_screen_pays<AABBRef, PointRef>  : std::false_type {};
template <> struct box_screen_pays<AABBRef, AABBRef>   : std::false_type {};
template <> struct box_screen_pays<PointRef, BallRef>  : std::false_type {};
template <> struct box_screen_pays<BallRef, PointRef>  : std::false_type {};

// Does the padded box of view r meet the box [lo, hi]?
template <class R>
inline bool object_box_meets( const R& r, const VecRef& lo, const VecRef& hi, double relative_padding )
{
    const Eigen::Index d = ref_dim(r);
    ScratchVec olo(d), ohi(d);
    ref_box(r, olo.v, ohi.v);
    pad_box(olo.v, ohi.v, relative_padding);
    return boxes_overlap(olo.v, ohi.v, lo, hi);
}

// View type of each leaf type.
template <class Leaf> struct leaf_ref;
template <> struct leaf_ref<Point>     { using type = PointRef; };
template <> struct leaf_ref<AABB>      { using type = AABBRef; };
template <> struct leaf_ref<Ball>      { using type = BallRef; };
template <> struct leaf_ref<Ellipsoid> { using type = EllipsoidRef; };
template <> struct leaf_ref<Simplex>   { using type = SimplexRef; };

// Padded boxes of the objects at tree-order positions [first, second),
// written as (lo, hi) column pairs to out.
template <class Tree, class H>
inline void leaf_node_boxes( const Tree& T, const H& bvh, std::pair<int, int> range, double relative_padding,
                             std::vector<double>& out )
{
    const Eigen::Index d = bvh.dim();
    out.resize(static_cast<std::size_t>(2 * d * (range.second - range.first)));
    double* p = out.data();
    for ( int k = range.first; k < range.second; ++k, p += 2 * d )
    {
        Eigen::Map<Eigen::VectorXd> lo(p, d), hi(p + d, d);
        T.with_leaf_ref(bvh.object_at(k), [&]( const auto& r ) { ref_box(r, lo, hi); return 0; });
        pad_box(lo, hi, relative_padding);
    }
}

// Object pairs of two leaf nodes for the pair searches: with several
// objects per leaf node, each object's padded box is computed once and only
// pairs whose boxes meet go on to the exact test (with one object per leaf
// node the leaf boxes already did this).
template <class TA, class TB>
struct ScreenedLeafPairs
{
    const TA& A;
    const TB& B;
    double    relative_padding;

    template <class VA, class VB, class OnPair>
    bool operator()( const BVH<VA>& HA, int a, const BVH<VB>& HB, int b, bool diag, OnPair& on_pair ) const
    {
        using RA = typename leaf_ref<typename TA::leaf_type>::type;
        using RB = typename leaf_ref<typename TB::leaf_type>::type;
        const std::pair<int, int> ra = HA.leaf_range(a);
        const std::pair<int, int> rb = HB.leaf_range(b);
        const long long count = static_cast<long long>(ra.second - ra.first) * (rb.second - rb.first);
        if ( !box_screen_pays<RA, RB>::value || count <= 1 )
        {
            return AllLeafPairs{}(HA, a, HB, b, diag, on_pair);
        }
        thread_local std::vector<double> boxes_a, boxes_b;
        leaf_node_boxes(A, HA, ra, relative_padding, boxes_a);
        if ( !diag )
        {
            leaf_node_boxes(B, HB, rb, relative_padding, boxes_b);
        }
        const std::vector<double>& bb = diag ? boxes_a : boxes_b;
        const int d = HA.dim();
        for ( int i = ra.first; i < ra.second; ++i )
        {
            const double* alo = boxes_a.data() + 2 * d * (i - ra.first);
            const double* ahi = alo + d;
            for ( int j = (diag ? i + 1 : rb.first); j < rb.second; ++j )
            {
                const double* blo = bb.data() + 2 * d * (j - rb.first);
                const double* bhi = blo + d;
                bool meet = true;
                for ( int k = 0; k < d && meet; ++k )
                {
                    meet = (alo[k] <= bhi[k]) && (blo[k] <= ahi[k]);
                }
                if ( meet && !on_pair(HA.object_at(i), HB.object_at(j)) )
                {
                    return false;
                }
            }
        }
        return true;
    }
};

} // end namespace detail


/// Spatial index over a collection of leaf objects with node volumes of one
/// family. Use it through AABBTree<Leaf>, BallTree<Leaf> or EllipsoidTree<Leaf>.
template <class Leaf, class Volume>
class ObjectTree
{
public:
    using leaf_type   = Leaf;   ///< Type of the indexed objects.
    using volume_type = Volume; ///< Type of the internal node volumes.

    /// Empty tree.
    ObjectTree() = default;

    /// Index a collection of objects.
    explicit ObjectTree( std::vector<Leaf> objects, const BuildOptions& opts = BuildOptions() )
        : leaves_(std::move(objects))
    {
        build(opts);
    }

    /// Index points given as the columns of a (dim, n) matrix (Point leaves only).
    template <class L = Leaf, std::enable_if_t<std::is_same<L, Point>::value, int> = 0>
    explicit ObjectTree( const Eigen::Ref<const Eigen::MatrixXd>& points, const BuildOptions& opts = BuildOptions() )
        : leaves_(points)
    {
        build(opts);
    }

    /// Number of indexed objects.
    int size() const { return leaves_.size(); }
    /// Spatial dimension.
    int dim() const  { return leaves_.dim(); }
    /// A copy of the ii-th indexed object (as indexed: after any build-time tau
    /// and rescale), reconstructed from the tree's own data. The tree keeps
    /// only what its queries read, laid out in tree order, not the objects
    /// themselves: the caller manages its objects. Ellipsoids come back as
    /// Sigma = Q diag(lambda) Q^T when precomputed (equal to the input up to rounding).
    Leaf object( int ii ) const { return leaves_.object(ii); }
    /// The indexed points as columns of a (dim, n) matrix (Point leaves only).
    template <class L = Leaf, std::enable_if_t<std::is_same<L, Point>::value, int> = 0>
    const Eigen::MatrixXd& points() const { return leaves_.points(); }
    /// The underlying bounding volume hierarchy.
    const BVH<Volume>& bvh() const { return bvh_; }
    /// The options the tree was built with.
    const BuildOptions& options() const { return bvh_.options(); }

    /// Calls fn with the kernel view of object e (uses precomputed data when present).
    template <class Fn>
    auto with_leaf_ref( int e, Fn&& fn ) const { return leaves_.with_leaf_ref(e, std::forward<Fn>(fn)); }

    /// Indices of the objects intersecting the query (Point, AABB, Ball, Ellipsoid, Simplex, Segment or Halfspace).
    template <class Query, std::enable_if_t<detail::is_shape<Query>::value, int> = 0>
    std::vector<int> collisions( const Query& q ) const
    {
        std::vector<int> out;
        traverse(q, [&]( int e ) { out.push_back(e); return true; });
        return out;
    }

    /// Indices of the objects containing the point p (shorthand for collisions(Point{p})).
    std::vector<int> collisions( const Eigen::Ref<const Eigen::VectorXd>& p ) const
    {
        return collisions(Point{p});
    }

    /// Index of one object intersecting the query, or -1 (early-exit traversal).
    template <class Query, std::enable_if_t<detail::is_shape<Query>::value, int> = 0>
    int first_collision( const Query& q ) const
    {
        int found = -1;
        traverse(q, [&]( int e ) { found = e; return false; });
        return found;
    }

    /// Index of one object containing p, or -1.
    int first_collision( const Eigen::Ref<const Eigen::VectorXd>& p ) const
    {
        return first_collision(Point{p});
    }

    /// collisions() for many queries, in parallel.
    template <class Query>
    std::vector<std::vector<int>> collisions_batch( const std::vector<Query>& queries, int num_threads = 0,
                                                    QueryOrder order = QueryOrder::automatic ) const
    {
        std::vector<std::vector<int>> out(queries.size());
        const std::vector<int> perm = detail::batch_order(queries, order);
        detail::parallel_for(0, static_cast<std::ptrdiff_t>(queries.size()),
                             [&]( std::ptrdiff_t aa, std::ptrdiff_t bb )
                             {
                                 for ( std::ptrdiff_t jj = aa; jj < bb; ++jj )
                                 {
                                     const std::ptrdiff_t ii = perm.empty() ? jj : perm[jj];
                                     out[ii] = collisions(queries[ii]);
                                 }
                             }, num_threads);
        return out;
    }

    /// collisions() for points given as matrix columns, in parallel.
    std::vector<std::vector<int>> point_collisions_batch( const Eigen::Ref<const Eigen::MatrixXd>& points,
                                                          int num_threads = 0,
                                                          QueryOrder order = QueryOrder::automatic ) const
    {
        std::vector<std::vector<int>> out(points.cols());
        const std::vector<int> perm = detail::batch_order_points(points, order);
        detail::parallel_for(0, static_cast<std::ptrdiff_t>(points.cols()),
                             [&]( std::ptrdiff_t aa, std::ptrdiff_t bb )
                             {
                                 for ( std::ptrdiff_t jj = aa; jj < bb; ++jj )
                                 {
                                     const std::ptrdiff_t ii = perm.empty() ? jj : perm[jj];
                                     out[ii] = collisions(Point{points.col(ii)});
                                 }
                             }, num_threads);
        return out;
    }

    /// Closest object to the query (Point, AABB, Ball, Ellipsoid, Simplex,
    /// Segment or Halfspace): its index, the closest distance, a pair of points
    /// realizing it and a certified lower bound. Distance 0 means the query
    /// intersects the object. Ties go to the smaller index. The result is the
    /// same as ranking every object by closest_points(q, object) with the
    /// polish off, then polishing the winner.
    template <class Query, std::enable_if_t<detail::is_distance_pair<Query, Leaf>::value, int> = 0>
    ObjectDistance closest( const Query& q, const DistanceOptions& opts = DistanceOptions() ) const
    {
        return first_or_empty<false>(nearest<false>(q, 1, opts));
    }

    /// Closest object to the point p.
    ObjectDistance closest( const Eigen::Ref<const Eigen::VectorXd>& p, const DistanceOptions& opts = DistanceOptions() ) const
    {
        return closest(Point{p}, opts);
    }

    /// The k closest objects, sorted by distance (ties by index); fewer if the tree is smaller.
    template <class Query, std::enable_if_t<detail::is_distance_pair<Query, Leaf>::value, int> = 0>
    std::vector<ObjectDistance> closest_k( const Query& q, int k, const DistanceOptions& opts = DistanceOptions() ) const
    {
        return nearest<false>(q, k, opts);
    }

    /// The k closest objects to the point p.
    std::vector<ObjectDistance> closest_k( const Eigen::Ref<const Eigen::VectorXd>& p, int k,
                                           const DistanceOptions& opts = DistanceOptions() ) const
    {
        return closest_k(Point{p}, k, opts);
    }

    /// Farthest object from the query: the object containing the point
    /// farthest from the query, the farthest distance, a pair of points
    /// realizing it and a certified upper bound. Not available for
    /// AABB-Ellipsoid and Ellipsoid-Ellipsoid query/leaf pairs, or halfspace queries.
    template <class Query, std::enable_if_t<detail::is_shape<Query>::value, int> = 0>
    ObjectDistance farthest( const Query& q, const DistanceOptions& opts = DistanceOptions() ) const
    {
        return first_or_empty<true>(farthest_k(q, 1, opts));
    }

    /// Farthest object from the point p.
    ObjectDistance farthest( const Eigen::Ref<const Eigen::VectorXd>& p, const DistanceOptions& opts = DistanceOptions() ) const
    {
        return farthest(Point{p}, opts);
    }

    /// The k farthest objects, sorted by decreasing distance (ties by index).
    template <class Query, std::enable_if_t<detail::is_shape<Query>::value, int> = 0>
    std::vector<ObjectDistance> farthest_k( const Query& q, int k, const DistanceOptions& opts = DistanceOptions() ) const
    {
        static_assert(detail::is_farthest_pair<Query, Leaf>::value,
                      "farthest: unsupported query/leaf pair (AABB-Ellipsoid, Ellipsoid-Ellipsoid, or a Halfspace)");
        return nearest<true>(q, k, opts);
    }

    /// The k farthest objects from the point p.
    std::vector<ObjectDistance> farthest_k( const Eigen::Ref<const Eigen::VectorXd>& p, int k,
                                            const DistanceOptions& opts = DistanceOptions() ) const
    {
        return farthest_k(Point{p}, k, opts);
    }

    /// closest() for many queries, in parallel (opts.num_threads).
    template <class Query>
    std::vector<ObjectDistance> closest_batch( const std::vector<Query>& queries,
                                               const DistanceOptions& opts = DistanceOptions() ) const
    {
        return batch(queries.size(), opts, detail::batch_order(queries, opts.order),
                     [&]( std::size_t ii ) { return closest(queries[ii], opts); });
    }

    /// farthest() for many queries, in parallel (opts.num_threads).
    template <class Query>
    std::vector<ObjectDistance> farthest_batch( const std::vector<Query>& queries,
                                                const DistanceOptions& opts = DistanceOptions() ) const
    {
        return batch(queries.size(), opts, detail::batch_order(queries, opts.order),
                     [&]( std::size_t ii ) { return farthest(queries[ii], opts); });
    }

    /// closest() for points given as matrix columns, in parallel.
    std::vector<ObjectDistance> point_closest_batch( const Eigen::Ref<const Eigen::MatrixXd>& points,
                                                     const DistanceOptions& opts = DistanceOptions() ) const
    {
        return batch(static_cast<std::size_t>(points.cols()), opts, detail::batch_order_points(points, opts.order),
                     [&]( std::size_t ii ) { return closest(Point{points.col(static_cast<Eigen::Index>(ii))}, opts); });
    }

    /// farthest() for points given as matrix columns, in parallel.
    std::vector<ObjectDistance> point_farthest_batch( const Eigen::Ref<const Eigen::MatrixXd>& points,
                                                      const DistanceOptions& opts = DistanceOptions() ) const
    {
        return batch(static_cast<std::size_t>(points.cols()), opts, detail::batch_order_points(points, opts.order),
                     [&]( std::size_t ii ) { return farthest(Point{points.col(static_cast<Eigen::Index>(ii))}, opts); });
    }

    /// Every intersecting pair (i, j), i < j, within the family (the overlap
    /// graph), in unspecified order. Runs on num_threads threads (0: all cores).
    std::vector<std::pair<int, int>> self_collision_pairs( int num_threads = 0 ) const
    {
        return detail::collect_pairs_parallel<true, std::pair<int, int>>(bvh_, bvh_,
            [&]( int a, int b ) { return nodes_might_meet(bvh_, a, bvh_, b); },
            [&]( int ia, int ib, std::vector<std::pair<int, int>>& sink )
            {
                const int ii = std::min(ia, ib);
                const int jj = std::max(ia, ib);
                const bool hit = with_leaf_ref(ii, [&]( const auto& ra )
                {
                    return with_leaf_ref(jj, [&]( const auto& rb ) { return detail::kernel(ra, rb); });
                });
                if ( hit )
                {
                    sink.emplace_back(ii, jj);
                }
            }, num_threads,
            detail::ScreenedLeafPairs<ObjectTree, ObjectTree>{*this, *this, bvh_.options().relative_padding});
    }

    /// Affine (barycentric) coordinates of p with respect to simplex ii (Simplex leaves only).
    template <class L = Leaf, std::enable_if_t<std::is_same<L, Simplex>::value, int> = 0>
    Eigen::VectorXd affine_coordinates( int ii, const Eigen::Ref<const Eigen::VectorXd>& p ) const
    {
        return leaves_.affine_coordinates(ii, p);
    }

    /// Scale every leaf about its own center by factor (Ellipsoid and Ball leaves
    /// only). Reuses the topology and the precomputed eigendecompositions and
    /// refits only the node volumes. Equivalent to a fresh build with tau
    /// multiplied by factor, up to rounding at exact tangency.
    template <class L = Leaf,
              std::enable_if_t<std::is_same<L, Ellipsoid>::value || std::is_same<L, Ball>::value, int> = 0>
    void rescale( double factor )
    {
        detail::require_positive_tau(factor, "rescale");
        leaves_.rescale(factor, bvh_.options());
        bvh_.refit(leaves_);
    }

    /// Node test used by every descent: padded AABB overlap, then (except at
    /// pairs of single-object leaf nodes, where the exact test follows at
    /// once) the family volumes' sound intersection test.
    template <class VA, class VB>
    static bool nodes_might_meet( const BVH<VA>& A, int a, const BVH<VB>& B, int b )
    {
        if ( !detail::boxes_overlap(A.node_lo(a), A.node_hi(a), B.node_lo(b), B.node_hi(b)) )
        {
            return false;
        }
        if ( A.external_index(a) >= 0 && B.external_index(b) >= 0 )
        {
            return true; // two single-object leaf nodes
        }
        return A.with_node_volume(a, [&]( const auto& va )
        {
            return B.with_node_volume(b, [&]( const auto& vb ) { return detail::node_test(va, vb); });
        });
    }

private:
    void build( const BuildOptions& opts )
    {
        leaves_.prepare(opts);
        bvh_.build(leaves_, opts);
        leaves_.set_order(bvh_.permutation());
    }

    // The k best objects for a closest (Far = false) or farthest query.
    template <bool Far, class Query>
    std::vector<ObjectDistance> nearest( const Query& q, int k, const DistanceOptions& opts ) const
    {
        const detail::PreparedQuery<Query> pq(q, bvh_.options().relative_padding);
        return pq.with_ref([&]( const auto& qr )
        {
            detail::DistanceFrame f;
            f.lo = pq.lo;
            f.hi = pq.hi;
            if constexpr ( Far )
            {
                f.center = detail::ref_center(qr);
                f.radius = detail::radius_about(qr, f.center);
            }
            return detail::nearest_objects<Far>(*this, qr, f, k, opts);
        });
    }

    template <bool Far>
    static ObjectDistance first_or_empty( std::vector<ObjectDistance>&& v )
    {
        if ( v.empty() )
        {
            const double inf = Far ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity();
            return ObjectDistance{-1, inf, inf, Eigen::VectorXd(), Eigen::VectorXd()};
        }
        return std::move(v.front());
    }

    template <class Fn>
    static std::vector<ObjectDistance> batch( std::size_t n, const DistanceOptions& opts,
                                              const std::vector<int>& perm, Fn&& fn )
    {
        std::vector<ObjectDistance> out(n);
        detail::parallel_for(0, static_cast<std::ptrdiff_t>(n), [&]( std::ptrdiff_t aa, std::ptrdiff_t bb )
        {
            for ( std::ptrdiff_t jj = aa; jj < bb; ++jj )
            {
                const std::ptrdiff_t ii = perm.empty() ? jj : perm[jj];
                out[ii] = fn(static_cast<std::size_t>(ii));
            }
        }, opts.num_threads);
        return out;
    }

    // Visits each object intersecting q; on_hit(e) returns false to stop.
    template <class Query, class OnHit>
    void traverse( const Query& q, OnHit&& on_hit ) const
    {
        // Separate instantiations for one and several objects per leaf node,
        // so the single-object path stays as lean as it was.
        if ( bvh_.options().leaf_size > 1 )
        {
            traverse_impl<true>(q, on_hit);
        }
        else
        {
            traverse_impl<false>(q, on_hit);
        }
    }

    template <bool Multi, class Query, class OnHit>
    void traverse_impl( const Query& q, OnHit& on_hit ) const
    {
        const detail::PreparedQuery<Query> pq(q, bvh_.options().relative_padding);
        pq.with_ref([&]( const auto& qr )
        {
            bvh_.visit(
                [&]( int b )
                {
                    if ( !detail::boxes_overlap(pq.lo, pq.hi, bvh_.node_lo(b), bvh_.node_hi(b)) )
                    {
                        return false;
                    }
                    if ( Multi ? bvh_.external_index(b) >= 0 : bvh_.is_leaf(b) )
                    {
                        return true; // a single-object leaf node: the exact test follows
                    }
                    return bvh_.with_node_volume(b, [&]( const auto& nr ) { return detail::node_test(qr, nr); });
                },
                [&]( int e )
                {
                    const bool hit = with_leaf_ref(e, [&]( const auto& lr )
                    {
                        if constexpr ( Multi && detail::box_screen_pays<std::decay_t<decltype(qr)>,
                                                                        std::decay_t<decltype(lr)>>::value )
                        {
                            if ( !detail::object_box_meets(lr, pq.lo, pq.hi, bvh_.options().relative_padding) )
                            {
                                return false;
                            }
                        }
                        return detail::kernel(qr, lr);
                    });
                    return hit ? on_hit(e) : true;
                });
            return 0;
        });
    }

    detail::LeafStore<Leaf> leaves_;
    BVH<Volume>             bvh_;
};


/// Tree whose internal nodes are axis-aligned boxes (an AABB tree), over leaf objects of type Leaf.
template <class Leaf>
class AABBTree : public ObjectTree<Leaf, AABB>
{
public:
    using ObjectTree<Leaf, AABB>::ObjectTree;
    AABBTree() = default;
};

/// @cond
template <class Leaf> AABBTree( std::vector<Leaf> ) -> AABBTree<Leaf>;
template <class Leaf> AABBTree( std::vector<Leaf>, BuildOptions ) -> AABBTree<Leaf>;
AABBTree( Eigen::MatrixXd ) -> AABBTree<Point>;
AABBTree( Eigen::MatrixXd, BuildOptions ) -> AABBTree<Point>;
/// @endcond


/// Tree whose internal nodes are balls (a ball tree), over leaf objects of type Leaf.
template <class Leaf>
class BallTree : public ObjectTree<Leaf, Ball>
{
public:
    using ObjectTree<Leaf, Ball>::ObjectTree;
    BallTree() = default;
};

/// @cond
template <class Leaf> BallTree( std::vector<Leaf> ) -> BallTree<Leaf>;
template <class Leaf> BallTree( std::vector<Leaf>, BuildOptions ) -> BallTree<Leaf>;
BallTree( Eigen::MatrixXd ) -> BallTree<Point>;
BallTree( Eigen::MatrixXd, BuildOptions ) -> BallTree<Point>;
/// @endcond


/// Tree whose internal nodes are ellipsoids (an ellipsoid tree), over leaf objects of type Leaf.
template <class Leaf>
class EllipsoidTree : public ObjectTree<Leaf, Ellipsoid>
{
public:
    using ObjectTree<Leaf, Ellipsoid>::ObjectTree;
    EllipsoidTree() = default;
};

/// @cond
template <class Leaf> EllipsoidTree( std::vector<Leaf> ) -> EllipsoidTree<Leaf>;
template <class Leaf> EllipsoidTree( std::vector<Leaf>, BuildOptions ) -> EllipsoidTree<Leaf>;
EllipsoidTree( Eigen::MatrixXd ) -> EllipsoidTree<Point>;
EllipsoidTree( Eigen::MatrixXd, BuildOptions ) -> EllipsoidTree<Point>;
/// @endcond


/// Every intersecting pair (i, j) with i an object of A and j an object of B,
/// found in one simultaneous descent of both trees, in unspecified order. The
/// trees may differ in node family and in leaf type. The verdict for each pair
/// is intersects(A.object(i), B.object(j)). Runs on num_threads threads (0: all cores).
template <class LA, class VA, class LB, class VB>
std::vector<std::pair<int, int>> collision_pairs( const ObjectTree<LA, VA>& A, const ObjectTree<LB, VB>& B,
                                                  int num_threads = 0 )
{
    return detail::collect_pairs_parallel<false, std::pair<int, int>>(A.bvh(), B.bvh(),
        [&]( int a, int b ) { return ObjectTree<LA, VA>::nodes_might_meet(A.bvh(), a, B.bvh(), b); },
        [&]( int ia, int ib, std::vector<std::pair<int, int>>& sink )
        {
            const bool hit = A.with_leaf_ref(ia, [&]( const auto& ra )
            {
                return B.with_leaf_ref(ib, [&]( const auto& rb ) { return detail::kernel(ra, rb); });
            });
            if ( hit )
            {
                sink.emplace_back(ia, ib);
            }
        }, num_threads,
        detail::ScreenedLeafPairs<ObjectTree<LA, VA>, ObjectTree<LB, VB>>{
            A, B, std::max(A.bvh().options().relative_padding, B.bvh().options().relative_padding)});
}


/// Closest pair between two trees: the objects i of A and j of B whose
/// closest distance is smallest, the distance, a pair of points realizing it
/// and a certified lower bound. Ties go to the smaller (i, j). The trees may
/// differ in node family and leaf type.
template <class LA, class VA, class LB, class VB>
PairDistance closest_pair( const ObjectTree<LA, VA>& A, const ObjectTree<LB, VB>& B,
                           const DistanceOptions& opts = DistanceOptions() )
{
    return detail::best_pair<false, false>(A, B, opts);
}

/// Farthest pair between two trees (see closest_pair); not available for
/// AABB-Ellipsoid and Ellipsoid-Ellipsoid leaf pairs.
template <class LA, class VA, class LB, class VB>
PairDistance farthest_pair( const ObjectTree<LA, VA>& A, const ObjectTree<LB, VB>& B,
                            const DistanceOptions& opts = DistanceOptions() )
{
    static_assert(detail::is_farthest_pair<LA, LB>::value,
                  "farthest_pair: unsupported leaf pair (AABB-Ellipsoid or Ellipsoid-Ellipsoid)");
    return detail::best_pair<true, false>(A, B, opts);
}

/// Closest pair of distinct objects within one tree: (i, j) with i < j.
/// index_a is -1 if the tree has fewer than two objects.
template <class L, class V>
PairDistance self_closest_pair( const ObjectTree<L, V>& T, const DistanceOptions& opts = DistanceOptions() )
{
    return detail::best_pair<false, true>(T, T, opts);
}

} // end namespace ellipsoid_tree
