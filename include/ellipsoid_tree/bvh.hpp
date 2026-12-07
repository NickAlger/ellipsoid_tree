#pragma once
// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree

/// @file
/// @brief Bounding volume hierarchy core: a heap-layout topology shared by
/// every tree type, per-node volumes from one family (AABB, Ball or
/// Ellipsoid), build options, and visitor-based single- and dual-tree traversal.
///
/// A BVH over n leaf objects is a topology plus a volume assignment.
///
/// Topology: a full binary tree in implicit heap layout (node b has children
/// 2b+1 and 2b+2; 2n-1 nodes; every level full except the last, which fills
/// left to right) and a permutation from leaf nodes to object indices; node b
/// owns a contiguous range of the permuted objects. The partition depends only
/// on the objects' center points: each node's range is sorted along the axis
/// where its centers spread the most and split at heap_left_size. So every
/// node family, and every rescaling of the objects about their centers, gets
/// the same topology from the same input.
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
/// query meet node b?") and a leaf callback; visit_pairs() and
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
    int    num_threads = 0;              ///< Threads for precomputation and fitting (0: all hardware threads).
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
    const Eigen::VectorXd w = ellipsoid_half_widths(E);
    lo = E.mu - w;
    hi = E.mu + w;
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


/// Bounding volume hierarchy: heap topology, node AABBs and node volumes of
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
        opts_       = opts;
        dim_        = leaves.dim();
        num_leaves_ = leaves.size();
        num_nodes_  = (num_leaves_ > 0) ? 2 * num_leaves_ - 1 : 0;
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

        // Leaf boxes, padded; internal boxes are exact unions of their children.
        const int first_leaf = num_leaves_ - 1;
        detail::parallel_for(first_leaf, num_nodes_, [&]( std::ptrdiff_t aa, std::ptrdiff_t bb )
        {
            for ( std::ptrdiff_t b = aa; b < bb; ++b )
            {
                const int e = i2e_(b);
                leaves.with_leaf_ref(e, [&]( const auto& r ) { detail::ref_box(r, lo_.col(b), hi_.col(b)); });
                detail::pad_box(lo_.col(b), hi_.col(b), opts_.relative_padding);
            }
        }, opts_.num_threads);
        for ( int b = first_leaf - 1; b >= 0; --b )
        {
            lo_.col(b) = lo_.col(2 * b + 1).cwiseMin(lo_.col(2 * b + 2));
            hi_.col(b) = hi_.col(2 * b + 1).cwiseMax(hi_.col(2 * b + 2));
        }

        detail::VolumeFamily<Volume>::fit(*this, leaves);

        for ( int b = 0; b < num_nodes_; ++b )
        {
            measure_(b) = detail::VolumeFamily<Volume>::measure(*this, b);
        }
    }

    /// Spatial dimension.
    int  dim() const        { return dim_; }
    /// Number of leaves (external objects).
    int  num_leaves() const { return num_leaves_; }
    /// Total number of nodes (2 * num_leaves - 1, or 0 when empty).
    int  num_nodes() const  { return num_nodes_; }
    /// True when the hierarchy contains no nodes.
    bool empty() const      { return num_nodes_ == 0; }
    /// The options this hierarchy was built with.
    const BuildOptions& options() const { return opts_; }

    /// True when node is a leaf (has no children in the heap layout).
    bool is_leaf( int node ) const        { return 2 * node + 1 >= num_nodes_; }
    /// Heap index of node's left child.
    int  left_child( int node ) const     { return 2 * node + 1; }
    /// Heap index of node's right child.
    int  right_child( int node ) const    { return 2 * node + 2; }
    /// External object index stored at a leaf node (-1 for internal nodes).
    int  external_index( int node ) const { return i2e_(node); }
    /// External indices of the leaves under node, as a contiguous range of permutation().
    std::pair<int, int> leaf_range( int node ) const { return std::make_pair(start_(node), stop_(node)); }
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
    /// a node; on_leaf(external_index) is called for each reached leaf and
    /// stops the whole traversal by returning false. Returns false iff the
    /// traversal was stopped early.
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
                if ( !on_leaf(i2e_(node)) )
                {
                    return false;
                }
            }
            else
            {
                stack.push_back(2 * node + 1);
                stack.push_back(2 * node + 2);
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
        i2e_ = Eigen::VectorXi::Constant(num_nodes_, -1);
        start_.resize(num_nodes_);
        stop_.resize(num_nodes_);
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

        // BFS over leaf ranges; children are appended in order, so the list
        // index of each range is its heap node id.
        start_(0) = 0;
        stop_(0)  = num_leaves_;
        int next = 1;
        for ( int node = 0; node < num_nodes_; ++node )
        {
            const int s0 = start_(node);
            const int s1 = stop_(node);
            if ( s1 - s0 == 1 )
            {
                i2e_(node) = perm_[s0];
                continue;
            }
            Eigen::VectorXd kmin = keys.col(perm_[s0]);
            Eigen::VectorXd kmax = kmin;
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
            std::sort(perm_.begin() + s0, perm_.begin() + s1,
                      [&]( int aa, int bb )
                      {
                          const double ka = keys(axis, aa);
                          const double kb = keys(axis, bb);
                          return (ka < kb) || (ka == kb && aa < bb); // index tie-break: deterministic
                      });
            const int mid = s0 + detail::heap_left_size(s1 - s0);
            start_(next) = s0;  stop_(next) = mid;  ++next;
            start_(next) = mid; stop_(next) = s1;   ++next;
        }
    }

    int              dim_        = 0;
    int              num_leaves_ = 0;
    int              num_nodes_  = 0;
    BuildOptions     opts_;
    Eigen::MatrixXd  lo_;      // (dim, num_nodes), padded
    Eigen::MatrixXd  hi_;      // (dim, num_nodes), padded
    Eigen::VectorXi  i2e_;     // leaf node -> external object index; -1 for internal
    Eigen::VectorXi  start_;   // node -> first position in perm_
    Eigen::VectorXi  stop_;    // node -> one past the last position in perm_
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

    // Center at the node box center; radius = farthest leaf point from it.
    auto fit_node = [&]( int b )
    {
        const Eigen::VectorXd c = 0.5 * (T.node_lo(b) + T.node_hi(b));
        double r2 = 0.0;
        const std::pair<int, int> range = T.leaf_range(b);
        for ( int k = range.first; k < range.second; ++k )
        {
            const double f2 = leaves.with_leaf_ref(T.permutation()[k],
                                                   [&]( const auto& r ) { return farthest_squared(r, c); });
            r2 = std::max(r2, f2);
        }
        st.center.col(b) = c;
        st.radius(b)     = padded_radius(c, std::sqrt(r2), opts.relative_padding);
    };

    const int first_leaf = T.num_leaves() - 1;
    const int fit_begin  = (opts.fit == FitMode::from_leaves) ? 0 : first_leaf;
    parallel_for(fit_begin, nn, [&]( std::ptrdiff_t aa, std::ptrdiff_t bb )
    {
        for ( std::ptrdiff_t b = aa; b < bb; ++b )
        {
            fit_node(static_cast<int>(b));
        }
    }, opts.num_threads);

    if ( opts.fit == FitMode::from_children )
    {
        for ( int b = first_leaf - 1; b >= 0; --b )
        {
            double r = 0.0;
            merge_balls(st.center.col(2 * b + 1), st.radius(2 * b + 1),
                        st.center.col(2 * b + 2), st.radius(2 * b + 2), st.center.col(b), r);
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

// Fits an ellipsoid around weighted items. for_each_item(visit) must call
// visit(ref, weight) once per item (any view type).
//  1. Center and shape by moment matching: c = weighted mean of the items'
//     means, C = weighted mean of (covariance + (m - c)(m - c)^T).
//  2. Regularize: C <- C + reg tr(C)/d I (C = I if all items are one point).
//  3. Eigendecompose C = Q diag(gamma) Q^T: the node's axes.
//  4. Scale: s^2 = max over item points of (x - c)^T C^{-1} (x - c); lambda = s^2 gamma.
//  5. Pad (outer bound of the Minkowski sum with a ball of radius delta, so
//     it stays an ellipsoid with the same axes) and floor lambda above zero.
template <class ForEachItem>
inline void fit_ellipsoid( int d, const BuildOptions& opts, ForEachItem&& for_each_item,
                           Eigen::Ref<Eigen::VectorXd> c_out, Eigen::Ref<Eigen::VectorXd> Q_out,
                           Eigen::Ref<Eigen::VectorXd> lambda_out )
{
    // Moments, accumulated relative to the first item's mean to avoid cancellation.
    Eigen::VectorXd ref;
    Eigen::VectorXd m_acc = Eigen::VectorXd::Zero(d);
    Eigen::MatrixXd S_acc = Eigen::MatrixXd::Zero(d, d);
    double w_acc = 0.0;
    Eigen::VectorXd m;
    Eigen::MatrixXd S;
    for_each_item([&]( const auto& item, double weight )
    {
        moments(item, m, S);
        if ( ref.size() == 0 )
        {
            ref = m;
        }
        const Eigen::VectorXd dm = m - ref;
        m_acc += weight * dm;
        S_acc += weight * (S + dm * dm.transpose());
        w_acc += weight;
    });
    const Eigen::VectorXd shift = m_acc / w_acc;
    const Eigen::VectorXd c = ref + shift;
    Eigen::MatrixXd C = S_acc / w_acc - shift * shift.transpose();
    C = 0.5 * (C + C.transpose());

    const double tr = C.trace();
    if ( !(tr > 0.0) )
    {
        C = Eigen::MatrixXd::Identity(d, d);
    }
    else
    {
        C.diagonal().array() += opts.shape_regularization * tr / d;
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(C);
    Eigen::VectorXd gamma = es.eigenvalues();
    const double gmax = gamma.maxCoeff();
    gamma = gamma.cwiseMax(1e-12 * gmax); // guards a user-set zero regularization
    const Whitening W{c, es.eigenvectors(), gamma.cwiseSqrt().cwiseInverse()};

    double s2 = 0.0;
    for_each_item([&]( const auto& item, double ) { s2 = std::max(s2, farthest_metric(item, W)); });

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
    Q_out      = Eigen::Map<const Eigen::VectorXd>(es.eigenvectors().data(), d * d);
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

    auto fit_node = [&]( int b )
    {
        const std::pair<int, int> range = T.leaf_range(b);
        fit_ellipsoid(d, opts,
            [&]( auto&& visit )
            {
                for ( int k = range.first; k < range.second; ++k )
                {
                    leaves.with_leaf_ref(T.permutation()[k], [&]( const auto& r ) { visit(r, 1.0); return 0; });
                }
            },
            st.center.col(b), st.Q.col(b), st.lambda.col(b));
    };

    const int first_leaf = T.num_leaves() - 1;
    const int fit_begin  = (opts.fit == FitMode::from_leaves) ? 0 : first_leaf;
    parallel_for(fit_begin, nn, [&]( std::ptrdiff_t aa, std::ptrdiff_t bb )
    {
        for ( std::ptrdiff_t b = aa; b < bb; ++b )
        {
            fit_node(static_cast<int>(b));
        }
    }, opts.num_threads);

    if ( opts.fit == FitMode::from_children )
    {
        for ( int b = first_leaf - 1; b >= 0; --b )
        {
            fit_ellipsoid(d, opts,
                [&]( auto&& visit )
                {
                    for ( int child : {2 * b + 1, 2 * b + 2} )
                    {
                        const std::pair<int, int> range = T.leaf_range(child);
                        with_node_ref(T, child, [&]( const auto& r ) { visit(r, range.second - range.first); return 0; });
                    }
                },
                st.center.col(b), st.Q.col(b), st.lambda.col(b));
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


/// Dual-tree simultaneous descent over two hierarchies (of any families):
/// might_hit(a, b) prunes node pairs; on_leaf_pair(ext_a, ext_b) is called for
/// surviving leaf pairs and stops everything by returning false. The node with
/// the larger measure is split first. A far-apart pair of clusters costs a
/// single node test instead of one traversal per element.
template <class VA, class VB, class PairPredicate, class LeafPairCallback>
bool visit_pairs( const BVH<VA>& A, const BVH<VB>& B,
                  PairPredicate&& might_hit, LeafPairCallback&& on_leaf_pair )
{
    if ( A.empty() || B.empty() )
    {
        return true;
    }
    std::vector<std::pair<int, int>> stack;
    stack.reserve(128);
    stack.emplace_back(0, 0);
    while ( !stack.empty() )
    {
        const int a = stack.back().first;
        const int b = stack.back().second;
        stack.pop_back();

        if ( !might_hit(a, b) )
        {
            continue;
        }
        const bool a_leaf = A.is_leaf(a);
        const bool b_leaf = B.is_leaf(b);
        if ( a_leaf && b_leaf )
        {
            if ( !on_leaf_pair(A.external_index(a), B.external_index(b)) )
            {
                return false;
            }
        }
        else
        {
            const double size_a = a_leaf ? -1.0 : A.node_measure(a);
            const double size_b = b_leaf ? -1.0 : B.node_measure(b);
            if ( size_a >= size_b )
            {
                stack.emplace_back(A.left_child(a), b);
                stack.emplace_back(A.right_child(a), b);
            }
            else
            {
                stack.emplace_back(a, B.left_child(b));
                stack.emplace_back(a, B.right_child(b));
            }
        }
    }
    return true;
}

/// Self-collision variant: visits each unordered pair of distinct leaves at
/// most once. Expanding a diagonal pair (n, n) into (L,L), (R,R), (L,R) — and
/// never (R,L) — is what guarantees the once-only property.
template <class V, class PairPredicate, class LeafPairCallback>
bool visit_self_pairs( const BVH<V>& T,
                       PairPredicate&& might_hit, LeafPairCallback&& on_leaf_pair )
{
    if ( T.empty() )
    {
        return true;
    }
    std::vector<std::pair<int, int>> stack;
    stack.reserve(128);
    stack.emplace_back(0, 0);
    while ( !stack.empty() )
    {
        const int a = stack.back().first;
        const int b = stack.back().second;
        stack.pop_back();

        if ( a == b )
        {
            if ( !T.is_leaf(a) )
            {
                stack.emplace_back(T.left_child(a),  T.left_child(a));
                stack.emplace_back(T.right_child(a), T.right_child(a));
                stack.emplace_back(T.left_child(a),  T.right_child(a));
            }
            continue;
        }

        if ( !might_hit(a, b) )
        {
            continue;
        }
        const bool a_leaf = T.is_leaf(a);
        const bool b_leaf = T.is_leaf(b);
        if ( a_leaf && b_leaf )
        {
            if ( !on_leaf_pair(T.external_index(a), T.external_index(b)) )
            {
                return false;
            }
        }
        else
        {
            const double size_a = a_leaf ? -1.0 : T.node_measure(a);
            const double size_b = b_leaf ? -1.0 : T.node_measure(b);
            if ( size_a >= size_b )
            {
                stack.emplace_back(T.left_child(a), b);
                stack.emplace_back(T.right_child(a), b);
            }
            else
            {
                stack.emplace_back(a, T.left_child(b));
                stack.emplace_back(a, T.right_child(b));
            }
        }
    }
    return true;
}

} // end namespace ellipsoid_tree
