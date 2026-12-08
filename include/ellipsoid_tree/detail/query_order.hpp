#pragma once
// SPDX-License-Identifier: MIT
// Part of ellipsoid_tree — https://github.com/NickAlger/ellipsoid_tree

/// @file
/// @brief Processing order of batch queries (spatial ordering for cache reuse).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <numeric>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "ellipsoid_tree/geometry.hpp"

namespace ellipsoid_tree {

/// Order in which a batch query processes its queries. Results always come
/// back in the input order; this only affects speed. Spatial order runs
/// nearby queries together, so they reuse the same tree nodes in cache.
enum class QueryOrder
{
    automatic, ///< spatial for batches of at least 1024 queries, otherwise as given
    spatial,   ///< Morton (Z-order) order of the query centers
    as_given   ///< the caller's order (for queries that are already spatially sorted)
};

namespace detail {

inline constexpr std::size_t kSpatialOrderMinBatch = 1024;

inline bool use_spatial_order( QueryOrder order, std::size_t n )
{
    return order == QueryOrder::spatial || (order == QueryOrder::automatic && n >= kSpatialOrderMinBatch);
}

// A representative center of each query type (none for halfspaces).
inline Eigen::VectorXd query_center( const Point& p )     { return p.x; }
inline Eigen::VectorXd query_center( const AABB& b )      { return 0.5 * (b.lo + b.hi); }
inline Eigen::VectorXd query_center( const Ball& b )      { return b.center; }
inline Eigen::VectorXd query_center( const Ellipsoid& e ) { return e.mu; }
inline Eigen::VectorXd query_center( const Simplex& s )   { return s.V.rowwise().mean(); }

template <class Q, class = void>
struct has_query_center : std::false_type {};
template <class Q>
struct has_query_center<Q, std::void_t<decltype(query_center(std::declval<const Q&>()))>> : std::true_type {};

// Permutation putting the columns of C (one center per column) in Morton
// order of their quantized coordinates. Non-finite coordinates quantize to 0.
inline std::vector<int> morton_order( const Eigen::Ref<const Eigen::MatrixXd>& C )
{
    const int d = static_cast<int>(C.rows());
    const int n = static_cast<int>(C.cols());
    std::vector<int> perm(static_cast<std::size_t>(n));
    std::iota(perm.begin(), perm.end(), 0);
    if ( n < 2 || d == 0 )
    {
        return perm;
    }
    const int used = std::min(d, 63);           // coordinates that get bits
    const int bits = std::max(1, 63 / used);     // bits per coordinate (21 in 3D)
    const double cells = std::ldexp(1.0, bits);  // 2^bits
    Eigen::VectorXd lo = Eigen::VectorXd::Constant(used, std::numeric_limits<double>::infinity());
    Eigen::VectorXd hi = Eigen::VectorXd::Constant(used, -std::numeric_limits<double>::infinity());
    for ( int j = 0; j < n; ++j )
    {
        for ( int k = 0; k < used; ++k )
        {
            const double x = C(k, j);
            if ( std::isfinite(x) )
            {
                lo(k) = std::min(lo(k), x);
                hi(k) = std::max(hi(k), x);
            }
        }
    }
    std::vector<std::pair<std::uint64_t, int>> keyed(static_cast<std::size_t>(n));
    std::vector<std::uint64_t> q(static_cast<std::size_t>(used));
    for ( int j = 0; j < n; ++j )
    {
        for ( int k = 0; k < used; ++k )
        {
            const double x = C(k, j);
            const double w = hi(k) - lo(k);
            double t = (std::isfinite(x) && w > 0.0) ? (x - lo(k)) / w * cells : 0.0;
            t = std::min(std::max(t, 0.0), cells - 1.0);
            q[k] = static_cast<std::uint64_t>(t);
        }
        std::uint64_t key = 0;
        for ( int b = bits - 1; b >= 0; --b )
        {
            for ( int k = 0; k < used; ++k )
            {
                key = (key << 1) | ((q[k] >> b) & 1u);
            }
        }
        keyed[static_cast<std::size_t>(j)] = {key, j};
    }
    std::sort(keyed.begin(), keyed.end());
    for ( int j = 0; j < n; ++j )
    {
        perm[static_cast<std::size_t>(j)] = keyed[static_cast<std::size_t>(j)].second;
    }
    return perm;
}

// Processing order for a batch of n queries; empty means the given order.
template <class Query>
inline std::vector<int> batch_order( const std::vector<Query>& queries, QueryOrder order )
{
    if constexpr ( has_query_center<Query>::value )
    {
        if ( use_spatial_order(order, queries.size()) && !queries.empty() )
        {
            const Eigen::VectorXd c0 = query_center(queries.front());
            Eigen::MatrixXd C(c0.size(), static_cast<Eigen::Index>(queries.size()));
            for ( std::size_t j = 0; j < queries.size(); ++j )
            {
                C.col(static_cast<Eigen::Index>(j)) = query_center(queries[j]);
            }
            return morton_order(C);
        }
    }
    (void)queries;
    (void)order;
    return {};
}

inline std::vector<int> batch_order_points( const Eigen::Ref<const Eigen::MatrixXd>& points, QueryOrder order )
{
    if ( use_spatial_order(order, static_cast<std::size_t>(points.cols())) )
    {
        return morton_order(points);
    }
    return {};
}

} // end namespace detail
} // end namespace ellipsoid_tree
