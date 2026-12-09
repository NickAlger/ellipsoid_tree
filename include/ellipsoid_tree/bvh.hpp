#pragma once
// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree

/// @file
/// @brief Bounding volume hierarchy core: a depth-first topology shared by
/// every tree type, per-node volumes from one family (AABB, Ball or
/// Ellipsoid), build options, and visitor-based single- and dual-tree traversal.
///
/// A BVH over n leaf objects is a topology plus a volume assignment.
///
/// Topology: a full binary tree whose m = ceil(n / leaf_size) leaf nodes
/// each hold 1 to leaf_size objects (2m - 1 nodes; every level full except
/// the last, which fills left to right), numbered depth-first: node b's left
/// child is b+1 and its right child follows the whole left subtree, so every
/// subtree occupies a contiguous block of node indices and a node sits next
/// to its first child in memory. A permutation puts the objects in tree
/// order; node b owns a contiguous range of it. The partition depends only
/// on the objects' center points: each node's range is partitioned along the
/// axis where its centers spread the most, giving each child its share of
/// the leaf nodes and of the objects. So every node family, and every
/// rescaling of the objects about their centers, gets the same topology from
/// the same input.
///
/// Volumes: every node b stores an axis-aligned box A_b, and, for the Ball and
/// Ellipsoid families, a volume V_b, such that V_b and A_b both contain every
/// leaf object under b. That containment invariant is the only property
/// correctness depends on; fit quality affects pruning, never results.
///
/// Padding: every volume used to prune is enlarged by
/// delta = relative_padding * (||center||_inf + size), so that rounding in a
/// fit never prunes a pair the exact narrow-phase test reports as touching.
/// Padding can only cost an extra recursion, never add a false result.
///
/// Traversal is visitor-based. visit() takes a node predicate ("might the
/// query meet node b?") and a callback for each object of a reached leaf
/// node; visit_pairs() and
/// visit_self_pairs() implement dual-tree simultaneous descent, splitting the
/// node with the larger mean-width measure.

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "ellipsoid_tree/geometry.hpp"
#include "ellipsoid_tree/intersections.hpp"
#include "ellipsoid_tree/detail/bounding_geometry.hpp"
#include "ellipsoid_tree/detail/parallel_for.hpp"

namespace ellipsoid_tree {

/// How internal node volumes (Ball and Ellipsoid families) are fitted.
enum class FitMode
{
    from_leaves,   ///< Fit each node to all leaf objects under it: tighter, O(n log n) containment checks.
    from_children, ///< Merge the two child volumes: O(n) merges, looser.
};

/// Options for building any tree.
struct BuildOptions
{
    FitMode fit = FitMode::from_leaves; ///< How internal Ball/Ellipsoid node volumes are fitted.
    /// Relative padding epsilon of pruning volumes (0 disables); see the file documentation.
    double relative_padding = std::sqrt(std::numeric_limits<double>::epsilon());
    bool   precompute = true;            ///< Store per-leaf precomputed data (ellipsoid eigendecompositions, simplex affine maps).
    double tau = 1.0;                    ///< Scale applied to Ellipsoid and Ball leaves at build (Sigma <- tau^2 Sigma, r <- tau r).
    double shape_regularization = 1e-6;  ///< delta in C <- C + delta tr(C)/d I for ellipsoid node shapes.
    /// Refinement steps for Ball and Ellipsoid node volumes: Frank-Wolfe with away
    /// steps toward the smallest enclosing ball / minimum-volume (Lowner-John)
    /// ellipsoid of the node's items. 20 brings nodes within a few percent of
    /// optimal; 0 gives the cheapest build (ball centered at the node box,
    /// moment-matched ellipsoid). Refinement never makes a node larger.
    int    shape_iterations = 20;
    int    num_threads = 0;              ///< Threads for precomputation and fitting (0: all hardware threads).
    /// Most objects a leaf node holds. Leaf nodes hold between about
    /// leaf_size / 2 and leaf_size objects (all of them when there are fewer);
    /// queries test the node volume once and then every object in the leaf.
    /// 1 gives one object per leaf node.
    int    leaf_size = 1;
};

namespace detail {

inline unsigned int power_of_two_floor( unsigned int x )
{
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;
    return x ^ (x >> 1);
}

// Number of leaves in the left subtree of a complete binary tree with n
// leaves (every level full except the last, which is filled left to right).
inline int heap_left_size( int n )
{
    const int n_full      = static_cast<int>(power_of_two_floor(static_cast<unsigned int>(n)));
    const int n_full_left = n_full / 2;
    const int n_extra     = n - n_full;
    return std::min(n_full_left + n_extra, n_full);
}

// Mean width of [0,1]^d per unit edge: E|u_1| for u uniform on the sphere,
// Gamma(d/2) / (sqrt(pi) Gamma((d+1)/2)). The mean width of a box with
// side lengths a_k is mean_width_box_factor(d) * sum_k a_k.
inline double mean_width_box_factor( int d )
{
    if ( d <= 0 )
    {
        return 1.0;
    }
    return std::exp(std::lgamma(0.5 * d) - std::lgamma(0.5 * (d + 1))) / std::sqrt(3.14159265358979323846);
}

// Padding length for a volume with the given center and size (largest half-width or radius).
inline double padding_delta( double relative_padding, double center_inf_norm, double size )
{
    if ( !(relative_padding > 0.0) )
    {
        return 0.0;
    }
    return relative_padding * (center_inf_norm + size);
}

// Enlarge the box [lo, hi] by relative padding (no-op for unbounded boxes).
inline void pad_box( Eigen::Ref<Eigen::VectorXd> lo, Eigen::Ref<Eigen::VectorXd> hi, double relative_padding )
{
    if ( lo.size() == 0 || !(relative_padding > 0.0) || !lo.allFinite() || !hi.allFinite() )
    {
        return;
    }
    const double c_inf = (0.5 * (lo + hi)).cwiseAbs().maxCoeff();
    const double half  = 0.5 * (hi - lo).maxCoeff();
    const double delta = padding_delta(relative_padding, c_inf, half);
    lo.array() -= delta;
    hi.array() += delta;
}

// Tight bounding box of each view type.
inline void ref_box( const PointRef& P, Eigen::Ref<Eigen::VectorXd> lo, Eigen::Ref<Eigen::VectorXd> hi )
{
    lo = P.x;
    hi = P.x;
}
inline void ref_box( const AABBRef& B, Eigen::Ref<Eigen::VectorXd> lo, Eigen::Ref<Eigen::VectorXd> hi )
{
    lo = B.lo;
    hi = B.hi;
}
inline void ref_box( const BallRef& B, Eigen::Ref<Eigen::VectorXd> lo, Eigen::Ref<Eigen::VectorXd> hi )
{
    lo = B.c.array() - B.r;
    hi = B.c.array() + B.r;
}
inline void ref_box( const EllipsoidRef& E, Eigen::Ref<Eigen::VectorXd> lo, Eigen::Ref<Eigen::VectorXd> hi )
{
    // Half-widths sqrt(sum_k Q_ik^2 lambda_k), without allocating.
    const Eigen::Index d = E.mu.size();
    for ( Eigen::Index i = 0; i < d; ++i )
    {
        double w = 0.0;
        for ( Eigen::Index k = 0; k < d; ++k )
        {
            w += E.Q(i, k) * E.Q(i, k) * std::max(E.lambda(k), 0.0);
        }
        w = std::sqrt(w);
        lo(i) = E.mu(i) - w;
        hi(i) = E.mu(i) + w;
    }
}
inline void ref_box( const SimplexRef& S, Eigen::Ref<Eigen::VectorXd> lo, Eigen::Ref<Eigen::VectorXd> hi )
{
    lo = S.V.rowwise().minCoeff();
    hi = S.V.rowwise().maxCoeff();
}

// Center of each view type (matches center() in geometry.hpp).
inline Eigen::VectorXd ref_center( const PointRef& P )     { return P.x; }
inline Eigen::VectorXd ref_center( const AABBRef& B )      { return 0.5 * (B.lo + B.hi); }
inline Eigen::VectorXd ref_center( const BallRef& B )      { return B.c; }
inline Eigen::VectorXd ref_center( const EllipsoidRef& E ) { return E.mu; }
inline Eigen::VectorXd ref_center( const SimplexRef& S )   { return S.V.rowwise().mean(); }

// The same centers written into caller storage (no allocation).
inline void ref_center_into( const PointRef& P, Eigen::Ref<Eigen::VectorXd> c )     { c = P.x; }
inline void ref_center_into( const AABBRef& B, Eigen::Ref<Eigen::VectorXd> c )      { c = 0.5 * (B.lo + B.hi); }
inline void ref_center_into( const BallRef& B, Eigen::Ref<Eigen::VectorXd> c )      { c = B.c; }
inline void ref_center_into( const EllipsoidRef& E, Eigen::Ref<Eigen::VectorXd> c ) { c = E.mu; }
inline void ref_center_into( const SimplexRef& S, Eigen::Ref<Eigen::VectorXd> c )   { c = S.V.rowwise().mean(); }

// Leaves adapter over boxes given as matrix columns (for BVH built from raw boxes).
struct BoxColumnsLeaves
{
    const Eigen::Ref<const Eigen::MatrixXd>& lo;
    const Eigen::Ref<const Eigen::MatrixXd>& hi;

    int size() const { return static_cast<int>(lo.cols()); }
    int dim() const  { return static_cast<int>(lo.rows()); }
    template <class Fn>
    auto with_leaf_ref( int e, Fn&& fn ) const
    {
        return fn(AABBRef{lo.col(e), hi.col(e)});
    }
};

} // end namespace detail


template <class Volume> class BVH;

namespace detail {

/// Per-family operations and storage; specialized for AABB, Ball and Ellipsoid.
template <class Volume> struct VolumeFamily;

/// The AABB family: the node box is the node volume; nothing else is stored.
template <>
struct VolumeFamily<AABB>
{
    struct Store
    {
        void resize( int, int ) {}
    };

    template <class Leaves>
    static void fit( BVH<AABB>&, const Leaves& ) {}

    static double measure( const BVH<AABB>& T, int b );

    template <class Fn>
    static auto with_node_ref( const BVH<AABB>& T, int b, Fn&& fn );
};

/// The Ball family: a center and radius per node (plus the node AABB).
template <>
struct VolumeFamily<Ball>
{
    struct Store
    {
        Eigen::MatrixXd center; // (dim, num_nodes)
        Eigen::VectorXd radius; // (num_nodes)
        void resize( int d, int n ) { center.resize(d, n); radius.resize(n); }
    };

    template <class Leaves>
    static void fit( BVH<Ball>& T, const Leaves& leaves );

    static double measure( const BVH<Ball>& T, int b );

    template <class Fn>
    static auto with_node_ref( const BVH<Ball>& T, int b, Fn&& fn );
};

/// The Ellipsoid family: a center and principal axes (Q, lambda) per node (plus the node AABB).
template <>
struct VolumeFamily<Ellipsoid>
{
    struct Store
    {
        Eigen::MatrixXd center; // (dim, num_nodes)
        Eigen::MatrixXd Q;      // (dim*dim, num_nodes): eigenvectors, column-major per node
        Eigen::MatrixXd lambda; // (dim, num_nodes): eigenvalues (squared semi-axes)
        void resize( int d, int n ) { center.resize(d, n); Q.resize(d * d, n); lambda.resize(d, n); }
    };

    template <class Leaves>
    static void fit( BVH<Ellipsoid>& T, const Leaves& leaves );

    static double measure( const BVH<Ellipsoid>& T, int b );

    template <class Fn>
    static auto with_node_ref( const BVH<Ellipsoid>& T, int b, Fn&& fn );
};

} // end namespace detail


/// Bounding volume hierarchy: depth-first topology, node AABBs and node volumes of
/// one family (AABB, Ball or Ellipsoid). Holds no leaf objects; the trees in
/// object_tree.hpp pair a BVH with leaf storage.
template <class Volume>
class BVH
{
public:
    /// Constructs an empty hierarchy.
    BVH() = default;

    /// Builds a hierarchy over leaf boxes given as columns of leaf_lo and leaf_hi.
    BVH( const Eigen::Ref<const Eigen::MatrixXd>& leaf_lo,
         const Eigen::Ref<const Eigen::MatrixXd>& leaf_hi,
         const BuildOptions& opts = BuildOptions() )
    {
        if ( leaf_lo.rows() != leaf_hi.rows() || leaf_lo.cols() != leaf_hi.cols() )
        {
            throw std::invalid_argument("ellipsoid_tree::BVH: leaf_lo and leaf_hi shapes differ");
        }
        build(detail::BoxColumnsLeaves{leaf_lo, leaf_hi}, opts);
    }

    /// (Re)builds topology and volumes over a leaf collection (see object_tree.hpp for the concept).
    template <class Leaves>
    void build( const Leaves& leaves, const BuildOptions& opts )
    {
        if ( opts.leaf_size < 1 )
        {
            throw std::invalid_argument("ellipsoid_tree::BuildOptions: leaf_size must be at least 1");
        }
        opts_       = opts;
        dim_        = leaves.dim();
        num_leaves_ = leaves.size();
        const int num_buckets = (num_leaves_ + opts.leaf_size - 1) / opts.leaf_size;
        num_nodes_  = (num_leaves_ > 0) ? 2 * num_buckets - 1 : 0;
        build_topology(leaves);
        refit(leaves);
    }

    /// Recomputes node boxes and volumes for the same topology (after leaves change about their centers).
    template <class Leaves>
    void refit( const Leaves& leaves )
    {
        lo_.resize(dim_, num_nodes_);
        hi_.resize(dim_, num_nodes_);
        vol_.resize(dim_, num_nodes_);
        measure_.resize(num_nodes_);
        if ( num_nodes_ == 0 )
        {
            return;
        }

        // Leaf boxes (unions of their objects' boxes), padded; internal boxes
        // are exact unions of their children (children have larger indices
        // than their parent, so a reverse sweep sees children first).
        detail::parallel_for(0, num_nodes_, [&]( std::ptrdiff_t aa, std::ptrdiff_t bb )
        {
            Eigen::VectorXd olo(dim_), ohi(dim_);
            for ( std::ptrdiff_t b = aa; b < bb; ++b )
            {
                if ( !is_leaf(static_cast<int>(b)) )
                {
                    continue;
                }
                for ( int k = links_[b].start; k < links_[b].stop; ++k )
                {
                    leaves.with_leaf_ref(perm_[k], [&]( const auto& r ) { detail::ref_box(r, olo, ohi); });
                    if ( k == links_[b].start )
                    {
                        lo_.col(b) = olo;
                        hi_.col(b) = ohi;
                    }
                    else
                    {
                        lo_.col(b) = lo_.col(b).cwiseMin(olo);
                        hi_.col(b) = hi_.col(b).cwiseMax(ohi);
                    }
                }
                detail::pad_box(lo_.col(b), hi_.col(b), opts_.relative_padding);
            }
        }, opts_.num_threads);
        for ( int b = num_nodes_ - 1; b >= 0; --b )
        {
            if ( !is_leaf(b) )
            {
                lo_.col(b) = lo_.col(left_child(b)).cwiseMin(lo_.col(right_child(b)));
                hi_.col(b) = hi_.col(left_child(b)).cwiseMax(hi_.col(right_child(b)));
            }
        }

        detail::VolumeFamily<Volume>::fit(*this, leaves);

        for ( int b = 0; b < num_nodes_; ++b )
        {
            measure_(b) = detail::VolumeFamily<Volume>::measure(*this, b);
        }
    }

    /// Spatial dimension.
    int  dim() const        { return dim_; }
    /// Number of leaf objects (external objects).
    int  num_leaves() const { return num_leaves_; }
    /// Total number of nodes (2 * number of leaf nodes - 1, or 0 when empty).
    int  num_nodes() const  { return num_nodes_; }
    /// True when the hierarchy contains no nodes.
    bool empty() const      { return num_nodes_ == 0; }
    /// The options this hierarchy was built with.
    const BuildOptions& options() const { return opts_; }

    /// True when node is a leaf node (has no children; holds 1 to leaf_size objects).
    bool is_leaf( int node ) const        { return links_[node].right == 0; }
    /// Index of node's left child (depth-first numbering: node + 1).
    int  left_child( int node ) const     { return node + 1; }
    /// Index of node's right child: after the left subtree, whose m leaf
    /// nodes take 2m - 1 node indices.
    int  right_child( int node ) const    { return links_[node].right; }
    /// External index of the object at tree-order position k (permutation()[k]).
    int  object_at( int k ) const         { return perm_[k]; }
    /// External index of a leaf node's object when it holds exactly one, else -1.
    int  external_index( int node ) const
    {
        return (is_leaf(node) && links_[node].stop - links_[node].start == 1) ? perm_[links_[node].start] : -1;
    }
    /// Smallest external index of the objects under a node (lets searches that
    /// break ties by index prune subtrees that cannot win a tie).
    int  min_external_index( int node ) const { return links_[node].min_ext; }
    /// Tree-order positions [first, second) of the objects under node: their
    /// external indices are permutation()[k] for k in the range.
    std::pair<int, int> leaf_range( int node ) const { return std::make_pair(links_[node].start, links_[node].stop); }
    /// Leaf order: permutation()[k] is the external index of the k-th leaf in tree order.
    const std::vector<int>& permutation() const { return perm_; }

    /// Lower corner of node's (padded) bounding box.
    Eigen::Ref<const Eigen::VectorXd> node_lo( int node ) const { return lo_.col(node); }
    /// Upper corner of node's (padded) bounding box.
    Eigen::Ref<const Eigen::VectorXd> node_hi( int node ) const { return hi_.col(node); }
    /// All node lower corners as a (dim, num_nodes) matrix.
    const Eigen::MatrixXd& node_lo_matrix() const { return lo_; }
    /// All node upper corners as a (dim, num_nodes) matrix.
    const Eigen::MatrixXd& node_hi_matrix() const { return hi_; }
    /// Mean-width size measure of node (comparable across families).
    double node_measure( int node ) const { return measure_(node); }

    /// Calls fn with a view of node's family volume (AABBRef, BallRef or EllipsoidRef).
    template <class Fn>
    auto with_node_volume( int node, Fn&& fn ) const
    {
        return detail::VolumeFamily<Volume>::with_node_ref(*this, node, std::forward<Fn>(fn));
    }

    /// Depth-first traversal. might_hit(node) decides whether to descend into
    /// a node; on_leaf(external_index) is called for each object of a reached
    /// leaf node and stops the whole traversal by returning false. Returns
    /// false iff the traversal was stopped early.
    template <class NodePredicate, class LeafCallback>
    bool visit( NodePredicate&& might_hit, LeafCallback&& on_leaf ) const
    {
        if ( num_nodes_ == 0 )
        {
            return true;
        }
        std::vector<int> stack;
        stack.reserve(64);
        stack.push_back(0);
        while ( !stack.empty() )
        {
            const int node = stack.back();
            stack.pop_back();
            if ( !might_hit(node) )
            {
                continue;
            }
            if ( is_leaf(node) )
            {
                for ( int k = links_[node].start; k < links_[node].stop; ++k )
                {
                    if ( !on_leaf(perm_[k]) )
                    {
                        return false;
                    }
                }
            }
            else
            {
                stack.push_back(right_child(node));
                stack.push_back(left_child(node)); // visited first: adjacent in memory
            }
        }
        return true;
    }

    /// Family storage (implementation detail of the volume families).
    typename detail::VolumeFamily<Volume>::Store& volume_store()             { return vol_; }
    /// Family storage (implementation detail of the volume families).
    const typename detail::VolumeFamily<Volume>::Store& volume_store() const { return vol_; }

private:
    template <class Leaves>
    void build_topology( const Leaves& leaves )
    {
        links_.assign(static_cast<std::size_t>(num_nodes_), Links{});
        perm_.resize(num_leaves_);
        std::iota(perm_.begin(), perm_.end(), 0);
        if ( num_nodes_ == 0 )
        {
            return;
        }

        Eigen::MatrixXd keys(dim_, num_leaves_);
        detail::parallel_for(0, num_leaves_, [&]( std::ptrdiff_t aa, std::ptrdiff_t bb )
        {
            for ( std::ptrdiff_t e = aa; e < bb; ++e )
            {
                leaves.with_leaf_ref(static_cast<int>(e), [&]( const auto& r ) { keys.col(e) = detail::ref_center(r); });
            }
        }, opts_.num_threads);

        // The leaf nodes form a complete binary tree (every level full except
        // the last, filled left to right) and share the objects evenly, so
        // each holds between leaf_size / 2 and leaf_size of them. Depth-first
        // numbering: a subtree with m leaf nodes takes 2m - 1 consecutive
        // indices, so node b's children are b + 1 and b + 2 * (left leaf
        // nodes). Ranges are split in any order (a work stack of (node,
        // leaf-node count)).
        const int B = opts_.leaf_size;
        links_[0].start = 0;
        links_[0].stop  = num_leaves_;
        Eigen::VectorXd kmin(dim_), kmax(dim_);
        std::vector<std::pair<int, int>> todo{{0, (num_nodes_ + 1) / 2}};
        while ( !todo.empty() )
        {
            const int node = todo.back().first;
            const int m    = todo.back().second;
            todo.pop_back();
            const int s0 = links_[node].start;
            const int s1 = links_[node].stop;
            if ( m == 1 )
            {
                continue; // a leaf node
            }
            // Objects for the left subtree: its share of the leaf nodes,
            // clamped so every leaf node gets 1 to B objects.
            const int n  = s1 - s0;
            const int mL = detail::heap_left_size(m);
            const int mR = m - mL;
            const long long share = (static_cast<long long>(n) * mL + m / 2) / m;
            const int nL = static_cast<int>(std::min<long long>(std::min<long long>(static_cast<long long>(mL) * B, n - mR),
                                                                std::max<long long>(std::max<long long>(mL, n - static_cast<long long>(mR) * B), share)));
            kmin = keys.col(perm_[s0]);
            kmax = kmin;
            for ( int ii = s0 + 1; ii < s1; ++ii )
            {
                kmin = kmin.cwiseMin(keys.col(perm_[ii]));
                kmax = kmax.cwiseMax(keys.col(perm_[ii]));
            }
            int axis = 0;
            if ( dim_ > 0 )
            {
                (kmax - kmin).maxCoeff(&axis);
            }
            // Partition, not sort: the (key, index) order is a strict total
            // order, so the set on each side of mid is unique. O(N log N) total.
            const int mid = s0 + nL;
            std::nth_element(perm_.begin() + s0, perm_.begin() + mid, perm_.begin() + s1,
                             [&]( int aa, int bb )
                             {
                                 const double ka = keys(axis, aa);
                                 const double kb = keys(axis, bb);
                                 return (ka < kb) || (ka == kb && aa < bb); // index tie-break: deterministic
                             });
            const int left  = node + 1;
            const int right = node + 2 * mL;
            links_[node].right  = right;
            links_[left].start  = s0;  links_[left].stop  = mid;
            links_[right].start = mid; links_[right].stop = s1;
            todo.emplace_back(right, mR);
            todo.emplace_back(left, mL);
        }
        for ( int node = num_nodes_ - 1; node >= 0; --node )
        {
            if ( is_leaf(node) )
            {
                links_[node].min_ext = *std::min_element(perm_.begin() + links_[node].start, perm_.begin() + links_[node].stop);
            }
            else
            {
                links_[node].min_ext = std::min(links_[left_child(node)].min_ext, links_[right_child(node)].min_ext);
            }
        }
    }

    int              dim_        = 0;
    int              num_leaves_ = 0;
    int              num_nodes_  = 0;
    BuildOptions     opts_;
    Eigen::MatrixXd  lo_;      // (dim, num_nodes), padded
    Eigen::MatrixXd  hi_;      // (dim, num_nodes), padded
    // Topology of one node, together so that a traversal step loads one record.
    struct Links
    {
        int right   = 0; // right child; 0 for leaf nodes
        int start   = 0; // first position in perm_
        int stop    = 0; // one past the last position in perm_
        int min_ext = 0; // smallest external index under the node
    };
    std::vector<Links> links_;
    std::vector<int> perm_;    // tree-order position -> external index
    Eigen::VectorXd  measure_; // node -> mean-width measure
    typename detail::VolumeFamily<Volume>::Store vol_;
};


namespace detail {

inline double VolumeFamily<AABB>::measure( const BVH<AABB>& T, int b )
{
    return mean_width_box_factor(T.dim()) * (T.node_hi(b) - T.node_lo(b)).sum();
}

template <class Fn>
inline auto VolumeFamily<AABB>::with_node_ref( const BVH<AABB>& T, int b, Fn&& fn )
{
    return fn(AABBRef{T.node_lo(b), T.node_hi(b)});
}

// ---- Ball family ----

// Smallest ball containing balls (c1, r1) and (c2, r2), written to (c, r).
inline void merge_balls( const Eigen::Ref<const Eigen::VectorXd>& c1, double r1,
                         const Eigen::Ref<const Eigen::VectorXd>& c2, double r2,
                         Eigen::Ref<Eigen::VectorXd> c, double& r )
{
    const Eigen::VectorXd dv = c2 - c1;
    const double dist = dv.norm();
    if ( dist + r2 <= r1 )
    {
        c = c1;
        r = r1;
    }
    else if ( dist + r1 <= r2 )
    {
        c = c2;
        r = r2;
    }
    else
    {
        r = 0.5 * (dist + r1 + r2);
        c = c1 + ((r - r1) / dist) * dv;
    }
}

// Radius enlarged by relative padding.
inline double padded_radius( const Eigen::Ref<const Eigen::VectorXd>& c, double r, double relative_padding )
{
    const double cinf = (c.size() > 0) ? c.cwiseAbs().maxCoeff() : 0.0;
    return r + padding_delta(relative_padding, cinf, r);
}

// The items a node volume is fitted around: the leaves under the node, or
// its two children's volumes (weighted by their leaf counts).
template <class Leaves>
struct LeafRangeItems
{
    const Leaves&           leaves;
    const std::vector<int>& perm;
    int                     start;
    int                     stop;

    int size() const { return stop - start; }
    template <class Fn>
    auto with_item( int k, Fn&& fn ) const
    {
        return leaves.with_leaf_ref(perm[start + k], [&]( const auto& r ) { return fn(r, 1.0); });
    }
};

template <class Volume>
struct ChildItems
{
    const BVH<Volume>& T;
    int                node;

    int size() const { return 2; }
    template <class Fn>
    auto with_item( int k, Fn&& fn ) const
    {
        const int child = (k == 0) ? T.left_child(node) : T.right_child(node);
        const std::pair<int, int> range = T.leaf_range(child);
        return VolumeFamily<Volume>::with_node_ref(T, child, [&]( const auto& r )
        {
            return fn(r, static_cast<double>(range.second - range.first));
        });
    }
};

// Item maximizing exact(item) (a FarthestPoint), evaluating exact() only for
// items whose cheap upper bound can beat the best value found so far (the
// item of largest bound is evaluated first).
template <class Items, class Cheap, class Exact>
inline FarthestPoint argmax_items( const Items& items, Cheap&& cheap, Exact&& exact,
                                   std::vector<double>& bounds )
{
    const int n = items.size();
    bounds.resize(n);
    int first = 0;
    for ( int k = 0; k < n; ++k )
    {
        bounds[k] = items.with_item(k, [&]( const auto& r, double ) { return cheap(r); });
        if ( bounds[k] > bounds[first] )
        {
            first = k;
        }
    }
    FarthestPoint best = items.with_item(first, [&]( const auto& r, double ) { return exact(r); });
    for ( int k = 0; k < n; ++k )
    {
        if ( k != first && bounds[k] > best.value )
        {
            FarthestPoint fp = items.with_item(k, [&]( const auto& r, double ) { return exact(r); });
            if ( fp.value > best.value )
            {
                best = std::move(fp);
            }
        }
    }
    return best;
}

// A discrete probability measure sum_j w_j delta_{x_j}, for the Frank-Wolfe
// fits with away steps.
struct AtomMeasure
{
    std::vector<Eigen::VectorXd> x;
    std::vector<double>          w;

    void add( const Eigen::VectorXd& p, double weight )
    {
        for ( std::size_t j = 0; j < x.size(); ++j )
        {
            if ( x[j] == p )
            {
                w[j] += weight;
                return;
            }
        }
        x.push_back(p);
        w.push_back(weight);
    }
    void scale( double f )
    {
        for ( double& wj : w )
        {
            wj *= f;
        }
    }
    // w <- (1 + beta) w - beta e_j; the atom is dropped when beta reaches cap = w_j / (1 - w_j).
    void away( int j, double beta, double cap )
    {
        scale(1.0 + beta);
        if ( beta >= cap )
        {
            x.erase(x.begin() + j);
            w.erase(w.begin() + j);
            double sum = 0.0;
            for ( double wj : w )
            {
                sum += wj;
            }
            scale(1.0 / sum);
        }
        else
        {
            w[j] -= beta;
        }
    }
    void first_moment( int d, Eigen::VectorXd& m1 ) const
    {
        m1.setZero(d);
        for ( std::size_t j = 0; j < x.size(); ++j )
        {
            m1 += w[j] * x[j];
        }
    }
    void second_moment( int d, Eigen::MatrixXd& m2 ) const
    {
        m2.setZero(d, d);
        for ( std::size_t j = 0; j < x.size(); ++j )
        {
            m2.selfadjointView<Eigen::Lower>().rankUpdate(x[j], w[j]);
        }
        m2 = m2.selfadjointView<Eigen::Lower>();
    }
};

// Relative optimality tolerance at which the shape refinements stop early.
constexpr double kShapeTolerance = 1e-3;

// Ball fit around items. Baseline: centered at the node box center. With
// shape_iterations > 0, Frank-Wolfe with away steps on the dual of the
// minimum enclosing ball problem (Yildirim 2008, Algorithm 2) refines the
// center. The dual variable is a discrete measure on points of the items
// (started at the point farthest from the box center); each step either
// moves weight toward the farthest point of the items (exact farthest-point
// oracle, so ball and ellipsoid items count as whole sets) or away from the
// nearest atom, with exact line searches. It converges to the smallest
// enclosing ball. The best center found is kept (never worse than the
// baseline) and its radius certified by the exact oracle.
template <class Items>
inline void fit_ball( int d, const BuildOptions& opts, const Items& items,
                      const Eigen::Ref<const Eigen::VectorXd>& box_center,
                      Eigen::Ref<Eigen::VectorXd> c_out, double& r_out )
{
    auto certified_r2 = [&]( const Eigen::VectorXd& c )
    {
        double r2 = 0.0;
        for ( int k = 0; k < items.size(); ++k )
        {
            r2 = std::max(r2, items.with_item(k, [&]( const auto& r, double ) { return farthest_squared(r, c); }));
        }
        return r2;
    };
    Eigen::VectorXd best_c  = box_center;
    double          best_r2 = certified_r2(best_c);

    if ( opts.shape_iterations > 0 && items.size() > 1 )
    {
        // Discrete measure: points x_j (relative to ref) with weights w_j,
        // started at the point farthest from the box center.
        const Eigen::VectorXd ref = box_center;
        std::vector<double> bounds;
        auto farthest_from = [&]( const Eigen::VectorXd& c )
        {
            return argmax_items(items,
                [&]( const auto& r ) { return farthest_squared_cheap(r, c); },
                [&]( const auto& r ) { return farthest_point(r, c); }, bounds);
        };
        AtomMeasure mu;
        mu.add(farthest_from(ref).x - ref, 1.0);

        Eigen::VectorXd m1;
        Eigen::VectorXd fw_c;
        double fw_D = std::numeric_limits<double>::infinity();
        for ( int it = 0; it < opts.shape_iterations; ++it )
        {
            double s2 = 0.0;
            mu.first_moment(d, m1);
            for ( std::size_t j = 0; j < mu.x.size(); ++j )
            {
                s2 += mu.w[j] * mu.x[j].squaredNorm();
            }
            const double phi = std::max(s2 - m1.squaredNorm(), 0.0); // dual value: a lower bound on r*^2
            const Eigen::VectorXd c = ref + m1;
            const FarthestPoint fp = farthest_from(c);
            const double D = fp.value;
            if ( D < fw_D )
            {
                fw_D = D;
                fw_c = c;
            }
            if ( !(D > phi * (1.0 + kShapeTolerance)) )
            {
                break; // optimal to tolerance
            }
            // Toward step on the farthest point, or away step on the nearest atom
            // (Yildirim 2008, Algorithm 2): exact line searches on the dual.
            int    jmin  = -1;
            double dmin  = std::numeric_limits<double>::infinity();
            for ( std::size_t j = 0; j < mu.x.size(); ++j )
            {
                const double dj = (mu.x[j] - m1).squaredNorm();
                if ( dj < dmin )
                {
                    dmin = dj;
                    jmin = static_cast<int>(j);
                }
            }
            const double gap_toward = (phi > 0.0) ? D / phi - 1.0 : std::numeric_limits<double>::infinity();
            const double gap_away   = (phi > 0.0) ? 1.0 - dmin / phi : 0.0;
            if ( gap_toward >= gap_away || mu.x.size() < 2 )
            {
                const double alpha = 0.5 * (1.0 - phi / D);
                mu.scale(1.0 - alpha);
                mu.add(fp.x - ref, alpha);
            }
            else
            {
                const double cap  = mu.w[jmin] / (1.0 - mu.w[jmin]);
                const double beta = (dmin > 0.0) ? std::min((phi - dmin) / (2.0 * dmin), cap) : cap;
                mu.away(jmin, beta, cap);
            }
        }
        if ( fw_c.size() > 0 && fw_D < best_r2 )
        {
            const double r2 = certified_r2(fw_c);
            if ( r2 < best_r2 )
            {
                best_r2 = r2;
                best_c  = fw_c;
            }
        }
    }
    c_out = best_c;
    r_out = padded_radius(best_c, std::sqrt(best_r2), opts.relative_padding);
}

template <class Leaves>
inline void VolumeFamily<Ball>::fit( BVH<Ball>& T, const Leaves& leaves )
{
    const int nn = T.num_nodes();
    if ( nn == 0 )
    {
        return;
    }
    Store& st = T.volume_store();
    const BuildOptions& opts = T.options();

    // In 1D every ball is an interval, so the (padded) node box is the
    // smallest enclosing ball: no fitting needed.
    if ( T.dim() == 1 )
    {
        for ( int b = 0; b < nn; ++b )
        {
            st.center(0, b) = 0.5 * (T.node_lo(b)(0) + T.node_hi(b)(0));
            st.radius(b)    = 0.5 * (T.node_hi(b)(0) - T.node_lo(b)(0));
        }
        return;
    }

    auto fit_node = [&]( int b )
    {
        const std::pair<int, int> range = T.leaf_range(b);
        const LeafRangeItems<Leaves> items{leaves, T.permutation(), range.first, range.second};
        const Eigen::VectorXd box_center = 0.5 * (T.node_lo(b) + T.node_hi(b));
        double r = 0.0;
        fit_ball(T.dim(), opts, items, box_center, st.center.col(b), r);
        st.radius(b) = r;
    };

    // From leaves: every node. From children: the leaves here, internal nodes below.
    const bool all_nodes = (opts.fit == FitMode::from_leaves);
    parallel_for(0, nn, [&]( std::ptrdiff_t aa, std::ptrdiff_t bb )
    {
        for ( std::ptrdiff_t b = aa; b < bb; ++b )
        {
            if ( all_nodes || T.is_leaf(static_cast<int>(b)) )
            {
                fit_node(static_cast<int>(b));
            }
        }
    }, opts.num_threads);

    if ( opts.fit == FitMode::from_children )
    {
        // The smallest ball around two balls is closed form (and optimal).
        for ( int b = nn - 1; b >= 0; --b )
        {
            if ( T.is_leaf(b) )
            {
                continue;
            }
            const int L = T.left_child(b), R = T.right_child(b);
            double r = 0.0;
            merge_balls(st.center.col(L), st.radius(L), st.center.col(R), st.radius(R), st.center.col(b), r);
            st.radius(b) = padded_radius(st.center.col(b), r, opts.relative_padding);
        }
    }
}

inline double VolumeFamily<Ball>::measure( const BVH<Ball>& T, int b )
{
    const double box = mean_width_box_factor(T.dim()) * (T.node_hi(b) - T.node_lo(b)).sum();
    return std::min(2.0 * T.volume_store().radius(b), box);
}

template <class Fn>
inline auto VolumeFamily<Ball>::with_node_ref( const BVH<Ball>& T, int b, Fn&& fn )
{
    return fn(BallRef{T.volume_store().center.col(b), T.volume_store().radius(b)});
}

// ---- Ellipsoid family ----

// Center c and regularized shape C = Q diag(gamma) Q^T of a measure with
// first moment ref + m1 and second moment m2 (both relative to ref).
inline void measure_shape( int d, const BuildOptions& opts, const Eigen::VectorXd& ref,
                           const Eigen::VectorXd& m1, const Eigen::MatrixXd& m2,
                           Eigen::VectorXd& c, Eigen::MatrixXd& Q, Eigen::VectorXd& gamma )
{
    c = ref + m1;
    with_small_dim(d, [&]( auto N_ )
    {
        constexpr int N = decltype(N_)::value;
        using Mat = Eigen::Matrix<double, N, N>;
        Mat C = m2 - m1 * m1.transpose();
        C = 0.5 * (C + C.transpose());
        const double tr = C.trace();
        if ( !(tr > 0.0) )
        {
            C.setIdentity(d, d);
        }
        else
        {
            C.diagonal().array() += opts.shape_regularization * tr / d;
        }
        Eigen::SelfAdjointEigenSolver<Mat> es(C);
        Q     = es.eigenvectors();
        gamma = es.eigenvalues();
        return 0;
    });
    gamma = gamma.cwiseMax(1e-12 * gamma.maxCoeff()); // guards a user-set zero regularization
}

// Fits an ellipsoid around weighted items.
//  1. Moment matching: start from the uniform measure on the items; its
//     mean and covariance (regularized by shape_regularization * tr(C)/d)
//     give the center and shape.
//  2. With shape_iterations > 0, Khachiyan's algorithm with away steps (Todd
//     & Yildirim 2007; Frank-Wolfe on the dual of the minimum-volume
//     enclosing ellipsoid problem) refines the shape. The dual variable is a
//     discrete measure on points of the items, started at their 2d extreme
//     points along the moment-matched axes (Kumar & Yildirim 2005). Each step
//     moves weight toward the point of the items farthest in the current
//     metric — the exact farthest-point oracle, so ellipsoid and ball items
//     count as whole sets, not samples — or away from the nearest atom. It
//     converges to the Lowner-John ellipsoid of the items (the optimum of the
//     SDP in Boyd & Vandenberghe, Convex Optimization, 8.4.1). The shape of
//     smallest scaled volume is kept, moment matching included, so refining
//     never makes a node larger.
//  3. Scale: s^2 = certified max over the items of (x - c)^T C^{-1} (x - c);
//     lambda = s^2 gamma, so the items are contained exactly.
//  4. Pad (outer bound of the Minkowski sum with a ball of radius delta, so
//     it stays an ellipsoid with the same axes) and floor lambda above zero.
template <class Items>
inline void fit_ellipsoid( int d, const BuildOptions& opts, const Items& items,
                           Eigen::Ref<Eigen::VectorXd> c_out, Eigen::Ref<Eigen::VectorXd> Q_out,
                           Eigen::Ref<Eigen::VectorXd> lambda_out )
{
    // Moments of the uniform measure, relative to the first item's mean to avoid cancellation.
    Eigen::VectorXd ref, m;
    Eigen::VectorXd m1 = Eigen::VectorXd::Zero(d);
    Eigen::MatrixXd m2 = Eigen::MatrixXd::Zero(d, d);
    Eigen::MatrixXd S;
    double wsum = 0.0;
    for ( int k = 0; k < items.size(); ++k )
    {
        items.with_item(k, [&]( const auto& r, double w )
        {
            moments(r, m, S);
            if ( ref.size() == 0 )
            {
                ref = m;
            }
            const Eigen::VectorXd dm = m - ref;
            m1   += w * dm;
            m2   += w * (S + dm * dm.transpose());
            wsum += w;
            return 0;
        });
    }
    m1 /= wsum;
    m2 /= wsum;

    Eigen::VectorXd c, gamma;
    Eigen::MatrixXd Q;
    measure_shape(d, opts, ref, m1, m2, c, Q, gamma);

    // A single item's moment-matched ellipsoid is already its Lowner-John
    // ellipsoid (point, box, ball, ellipsoid, simplex): refine only groups.
    if ( opts.shape_iterations > 0 && items.size() > 1 )
    {
        std::vector<double> bounds;
        auto farthest_in = [&]( const Whitening& W )
        {
            return argmax_items(items,
                [&]( const auto& r ) { return farthest_metric_cheap(r, W); },
                [&]( const auto& r ) { return farthest_point_metric(r, W); }, bounds);
        };
        // log volume of the ellipsoid (c, Q, gamma) scaled to contain the items
        auto log_volume = [&]( double val, const Eigen::VectorXd& g )
        {
            return d * std::log(std::max(val, 1e-300)) + g.array().log().sum();
        };

        // Candidate 0: the moment-matched shape.
        Eigen::VectorXd best_c = c, best_gamma = gamma;
        Eigen::MatrixXd best_Q = Q;
        double best_logvol = log_volume(farthest_in(Whitening{c, Q, gamma.cwiseSqrt().cwiseInverse()}).value, gamma);

        // Discrete measure started at the 2d extreme points of the items along
        // the moment-matched principal axes (Kumar & Yildirim 2005).
        AtomMeasure mu;
        for ( int kk = 0; kk < d; ++kk )
        {
            for ( double sign : {1.0, -1.0} )
            {
                const Eigen::VectorXd u = sign * Q.col(kk);
                Eigen::VectorXd xbest;
                double vbest = -std::numeric_limits<double>::infinity();
                for ( int k = 0; k < items.size(); ++k )
                {
                    items.with_item(k, [&]( const auto& r, double )
                    {
                        Eigen::VectorXd x = support_point(r, u);
                        const double v = u.dot(x);
                        if ( v > vbest )
                        {
                            vbest = v;
                            xbest = std::move(x);
                        }
                        return 0;
                    });
                }
                mu.add(xbest - ref, 1.0);
            }
        }
        mu.scale(1.0 / (2.0 * d));

        // Khachiyan's algorithm with away steps (Todd & Yildirim 2007) in the
        // lifted coordinates q = (x, 1), where M(x) = q^T Lambda^{-1} q
        // = 1 + (x - c)^T C^{-1} (x - c); optimal when max M = d + 1.
        const double n = d + 1.0;
        for ( int it = 0; it < opts.shape_iterations; ++it )
        {
            mu.first_moment(d, m1);
            mu.second_moment(d, m2);
            measure_shape(d, opts, ref, m1, m2, c, Q, gamma);
            const Whitening W{c, Q, gamma.cwiseSqrt().cwiseInverse()};
            const FarthestPoint fp = farthest_in(W);
            const double logvol = log_volume(fp.value, gamma);
            if ( logvol < best_logvol )
            {
                best_logvol = logvol;
                best_c      = c;
                best_Q      = Q;
                best_gamma  = gamma;
            }
            const double Mplus = 1.0 + fp.value;
            const double gap_toward = Mplus / n - 1.0;
            if ( !(gap_toward > kShapeTolerance) )
            {
                break; // optimal to tolerance
            }
            int    jmin  = 0;
            double Mmin  = std::numeric_limits<double>::infinity();
            for ( std::size_t j = 0; j < mu.x.size(); ++j )
            {
                const double Mj = 1.0 + W.metric(mu.x[j] + ref);
                if ( Mj < Mmin )
                {
                    Mmin = Mj;
                    jmin = static_cast<int>(j);
                }
            }
            const double gap_away = 1.0 - Mmin / n;
            if ( gap_toward >= gap_away || mu.x.size() < 2 )
            {
                const double alpha = (Mplus - n) / (n * (Mplus - 1.0));
                mu.scale(1.0 - alpha);
                mu.add(fp.x - ref, alpha);
            }
            else
            {
                const double cap  = mu.w[jmin] / (1.0 - mu.w[jmin]);
                const double beta = (Mmin > 1.0) ? std::min((n - Mmin) / (n * (Mmin - 1.0)), cap) : cap;
                mu.away(jmin, beta, cap);
            }
        }
        c     = best_c;
        Q     = best_Q;
        gamma = best_gamma;
    }

    const Whitening W{c, Q, gamma.cwiseSqrt().cwiseInverse()};
    double s2 = 0.0;
    for ( int k = 0; k < items.size(); ++k )
    {
        s2 = std::max(s2, items.with_item(k, [&]( const auto& r, double ) { return farthest_metric(r, W); }));
    }

    Eigen::VectorXd lambda = s2 * gamma;
    const double cinf  = (d > 0) ? c.cwiseAbs().maxCoeff() : 0.0;
    const double lmax  = lambda.maxCoeff();
    const double delta = padding_delta(opts.relative_padding, cinf, std::sqrt(lmax));
    if ( delta > 0.0 )
    {
        if ( lmax > 0.0 )
        {
            const double p = delta / std::sqrt(lmax);
            lambda = (1.0 + p) * lambda + Eigen::VectorXd::Constant(d, (1.0 + 1.0 / p) * delta * delta);
        }
        else
        {
            lambda.setConstant(delta * delta);
        }
    }
    // Strictly positive axes (a zero-size node around coincident points at the origin)
    double floor = std::numeric_limits<double>::epsilon() * (cinf + std::sqrt(lambda.maxCoeff()));
    floor = (floor > 0.0) ? floor * floor : 1e-300;
    lambda = lambda.cwiseMax(floor);

    c_out      = c;
    Q_out      = Eigen::Map<const Eigen::VectorXd>(Q.data(), d * d);
    lambda_out = lambda;
}

template <class Leaves>
inline void VolumeFamily<Ellipsoid>::fit( BVH<Ellipsoid>& T, const Leaves& leaves )
{
    const int nn = T.num_nodes();
    if ( nn == 0 )
    {
        return;
    }
    Store& st = T.volume_store();
    const BuildOptions& opts = T.options();
    const int d = T.dim();

    // In 1D every ellipsoid is an interval, so the (padded) node box is the
    // minimum-volume enclosing ellipsoid: no fitting needed.
    if ( d == 1 )
    {
        for ( int b = 0; b < nn; ++b )
        {
            const double lo = T.node_lo(b)(0), hi = T.node_hi(b)(0);
            const double half = 0.5 * (hi - lo);
            double floor = std::numeric_limits<double>::epsilon() * (std::abs(0.5 * (lo + hi)) + half);
            floor = (floor > 0.0) ? floor * floor : 1e-300;
            st.center(0, b) = 0.5 * (lo + hi);
            st.Q(0, b)      = 1.0;
            st.lambda(0, b) = std::max(half * half, floor);
        }
        return;
    }

    auto fit_node = [&]( int b )
    {
        const std::pair<int, int> range = T.leaf_range(b);
        const LeafRangeItems<Leaves> items{leaves, T.permutation(), range.first, range.second};
        fit_ellipsoid(d, opts, items, st.center.col(b), st.Q.col(b), st.lambda.col(b));
    };

    // From leaves: every node. From children: the leaves here, internal nodes below.
    const bool all_nodes = (opts.fit == FitMode::from_leaves);
    parallel_for(0, nn, [&]( std::ptrdiff_t aa, std::ptrdiff_t bb )
    {
        for ( std::ptrdiff_t b = aa; b < bb; ++b )
        {
            if ( all_nodes || T.is_leaf(static_cast<int>(b)) )
            {
                fit_node(static_cast<int>(b));
            }
        }
    }, opts.num_threads);

    if ( opts.fit == FitMode::from_children )
    {
        for ( int b = nn - 1; b >= 0; --b )
        {
            if ( !T.is_leaf(b) )
            {
                fit_ellipsoid(d, opts, ChildItems<Ellipsoid>{T, b}, st.center.col(b), st.Q.col(b), st.lambda.col(b));
            }
        }
    }
}

inline double VolumeFamily<Ellipsoid>::measure( const BVH<Ellipsoid>& T, int b )
{
    const double box = mean_width_box_factor(T.dim()) * (T.node_hi(b) - T.node_lo(b)).sum();
    const double ell = 2.0 * std::sqrt(T.volume_store().lambda.col(b).sum() / T.dim());
    return std::min(ell, box);
}

template <class Fn>
inline auto VolumeFamily<Ellipsoid>::with_node_ref( const BVH<Ellipsoid>& T, int b, Fn&& fn )
{
    const int d = T.dim();
    const Store& st = T.volume_store();
    Eigen::Map<const Eigen::MatrixXd> Q(st.Q.col(b).data(), d, d);
    return fn(EllipsoidRef{st.center.col(b), Q, st.lambda.col(b)});
}

} // end namespace detail


namespace detail {

// Passes every object pair of two leaf nodes (of one, if diag: each
// unordered pair once) to on_pair(ia, ib); stops when it returns false.
// Trees can supply their own, e.g. one that screens the pairs first.
struct AllLeafPairs
{
    template <class VA, class VB, class OnPair>
    bool operator()( const BVH<VA>& A, int a, const BVH<VB>& B, int b, bool diag, OnPair& on_pair ) const
    {
        const std::pair<int, int> ra = A.leaf_range(a);
        const std::pair<int, int> rb = B.leaf_range(b);
        for ( int i = ra.first; i < ra.second; ++i )
        {
            for ( int j = (diag ? i + 1 : rb.first); j < rb.second; ++j )
            {
                if ( !on_pair(A.object_at(i), B.object_at(j)) )
                {
                    return false;
                }
            }
        }
        return true;
    }
};

// One step of the simultaneous descent: tests (a, b) and either reports the
// object pairs of two leaf nodes (through block) or pushes the children of
// the larger node.
// For Self (one tree), a diagonal pair (n, n) expands into (L,L), (R,R),
// (L,R), never (R,L), and a diagonal leaf node reports each pair of its
// objects once, so each unordered pair of distinct objects is visited at
// most once.
template <bool Self, class VA, class VB, class PairPredicate, class Push, class LeafPair, class Block>
inline bool descend_pair_step( const BVH<VA>& A, const BVH<VB>& B, int a, int b,
                               PairPredicate& might_hit, Push&& push, LeafPair& on_leaf_pair, const Block& block )
{
    if ( Self && a == b )
    {
        if ( !A.is_leaf(a) )
        {
            push(A.left_child(a),  A.left_child(a));
            push(A.right_child(a), A.right_child(a));
            push(A.left_child(a),  A.right_child(a));
            return true;
        }
        return block(A, a, B, b, true, on_leaf_pair);
    }
    if ( !might_hit(a, b) )
    {
        return true;
    }
    const bool a_leaf = A.is_leaf(a);
    const bool b_leaf = B.is_leaf(b);
    if ( a_leaf && b_leaf )
    {
        return block(A, a, B, b, false, on_leaf_pair);
    }
    const double size_a = a_leaf ? -1.0 : A.node_measure(a);
    const double size_b = b_leaf ? -1.0 : B.node_measure(b);
    if ( size_a >= size_b )
    {
        push(A.left_child(a), b);
        push(A.right_child(a), b);
    }
    else
    {
        push(a, B.left_child(b));
        push(a, B.right_child(b));
    }
    return true;
}

// Depth-first descent from the node pair (a0, b0).
template <bool Self, class VA, class VB, class PairPredicate, class LeafPair, class Block = AllLeafPairs>
inline bool descend_pairs_from( const BVH<VA>& A, const BVH<VB>& B, int a0, int b0,
                                PairPredicate& might_hit, LeafPair& on_leaf_pair, const Block& block = Block() )
{
    std::vector<std::pair<int, int>> stack;
    stack.reserve(128);
    stack.emplace_back(a0, b0);
    auto push = [&]( int a, int b ) { stack.emplace_back(a, b); };
    while ( !stack.empty() )
    {
        const std::pair<int, int> top = stack.back();
        stack.pop_back();
        if ( !descend_pair_step<Self>(A, B, top.first, top.second, might_hit, push, on_leaf_pair, block) )
        {
            return false;
        }
    }
    return true;
}

// Parallel simultaneous descent. The pair tree is expanded breadth-first
// until there are about 32 node pairs per thread; those subtrees are then
// descended in parallel. on_leaf_pair(ia, ib, sink) appends results to a
// per-subtree vector; the vectors are concatenated (in frontier order).
// block hands the object pairs of two leaf nodes to on_leaf_pair.
template <bool Self, class Out, class VA, class VB, class PairPredicate, class LeafPair, class Block = AllLeafPairs>
inline std::vector<Out> collect_pairs_parallel( const BVH<VA>& A, const BVH<VB>& B,
                                                PairPredicate&& might_hit, LeafPair&& on_leaf_pair,
                                                int num_threads, const Block& block = Block() )
{
    std::vector<Out> out;
    if ( A.empty() || B.empty() )
    {
        return out;
    }
    int nt = (num_threads > 0) ? num_threads : hardware_thread_count();
#ifdef ELLIPSOID_TREE_NO_THREADS
    nt = 1;
#endif
    auto leaf_into = [&]( std::vector<Out>& sink )
    {
        return [&on_leaf_pair, &sink]( int ia, int ib ) { on_leaf_pair(ia, ib, sink); return true; };
    };
    if ( nt <= 1 )
    {
        auto cb = leaf_into(out);
        descend_pairs_from<Self>(A, B, 0, 0, might_hit, cb, block);
        return out;
    }
    std::vector<std::pair<int, int>> frontier{{0, 0}}, next;
    const std::size_t target = static_cast<std::size_t>(32) * static_cast<std::size_t>(nt);
    auto cb_out = leaf_into(out);
    while ( !frontier.empty() && frontier.size() < target )
    {
        next.clear();
        auto push = [&]( int a, int b ) { next.emplace_back(a, b); };
        for ( const std::pair<int, int>& ab : frontier )
        {
            descend_pair_step<Self>(A, B, ab.first, ab.second, might_hit, push, cb_out, block);
        }
        frontier.swap(next);
    }
    std::vector<std::vector<Out>> parts(frontier.size());
    parallel_for(0, static_cast<std::ptrdiff_t>(frontier.size()), [&]( std::ptrdiff_t aa, std::ptrdiff_t bb )
    {
        for ( std::ptrdiff_t ii = aa; ii < bb; ++ii )
        {
            auto cb = leaf_into(parts[ii]);
            descend_pairs_from<Self>(A, B, frontier[ii].first, frontier[ii].second, might_hit, cb, block);
        }
    }, nt, 1);
    std::size_t total = out.size();
    for ( const std::vector<Out>& part : parts )
    {
        total += part.size();
    }
    out.reserve(total);
    for ( std::vector<Out>& part : parts )
    {
        out.insert(out.end(), part.begin(), part.end());
    }
    return out;
}

} // end namespace detail

/// Simultaneous depth-first descent of two hierarchies. might_hit(a, b) is
/// the node-pair test; on_leaf_pair(ia, ib) receives the external indices of
/// every object pair of two leaf nodes that pass it (so with leaf_size > 1
/// the callback does its own test) and returns false to stop. Returns false
/// if stopped early.
template <class VA, class VB, class PairPredicate, class LeafPairCallback>
bool visit_pairs( const BVH<VA>& A, const BVH<VB>& B,
                  PairPredicate&& might_hit, LeafPairCallback&& on_leaf_pair )
{
    if ( A.empty() || B.empty() )
    {
        return true;
    }
    return detail::descend_pairs_from<false>(A, B, 0, 0, might_hit, on_leaf_pair);
}

/// Self-collision variant: visits each unordered pair of distinct objects at
/// most once. Expanding a diagonal pair (n, n) into (L,L), (R,R), (L,R) — and
/// never (R,L) — and taking each pair inside a diagonal leaf node once is
/// what guarantees the once-only property.
template <class V, class PairPredicate, class LeafPairCallback>
bool visit_self_pairs( const BVH<V>& T,
                       PairPredicate&& might_hit, LeafPairCallback&& on_leaf_pair )
{
    if ( T.empty() )
    {
        return true;
    }
    return detail::descend_pairs_from<true>(T, T, 0, 0, might_hit, on_leaf_pair);
}

} // end namespace ellipsoid_tree
