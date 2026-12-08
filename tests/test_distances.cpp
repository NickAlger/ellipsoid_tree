// SPDX-License-Identifier: MIT
#include "doctest/doctest.h"
#include "ellipsoid_tree/ellipsoid_tree.hpp"
#include "distance_reference_data.hpp"

#include <cmath>
#include <random>
#include <string>

using namespace ellipsoid_tree;

namespace {

const char* const kTypeNames[] = {"Point", "AABB", "Ball", "Ellipsoid", "Simplex", "Segment", "Halfspace"};

// Calls fn(object) with the object of the given type decoded from data.
template <class Fn>
auto with_object( int type, int d, const std::vector<double>& data, Fn&& fn )
{
    auto vec = [&]( int offset, int n ) { return Eigen::Map<const Eigen::VectorXd>(data.data() + offset, n).eval(); };
    switch ( type )
    {
        case 0: return fn(Point{vec(0, d)});
        case 1: return fn(AABB{vec(0, d), vec(d, d)});
        case 2: return fn(Ball{vec(0, d), data[d]});
        case 3: return fn(Ellipsoid{vec(0, d), Eigen::Map<const Eigen::MatrixXd>(data.data() + d, d, d).eval()});
        case 4:
        {
            const int K = static_cast<int>(data[0]);
            return fn(Simplex{Eigen::Map<const Eigen::MatrixXd>(data.data() + 1, d, K).eval()});
        }
        case 5: return fn(Segment{vec(0, d), vec(d, d)});
        default: return fn(Halfspace{vec(0, d), data[d]});
    }
}

template <class T> struct is_halfspace : std::false_type {};
template <> struct is_halfspace<Halfspace> : std::true_type {};

// Distance from x to the object (0 inside): the closed-form point routines,
// independent of the GJK path being tested.
template <class T>
double distance_to( const Eigen::VectorXd& x, const T& obj )
{
    return closest_points(Point{x}, obj).distance;
}

template <class A, class B>
double pair_scale( const A& a, const B& b )
{
    return detail::with_ref(a, 1.0, [&]( const auto& ra )
    {
        return detail::with_ref(b, 1.0, [&]( const auto& rb ) { return std::max(detail::ref_scale(ra), detail::ref_scale(rb)); });
    });
}

} // end anonymous namespace

TEST_CASE("closest_points matches the SOCP reference for every pair of types")
{
    int checked = 0;
    for ( const DistanceReferenceCase& c : distance_reference_cases() )
    {
        with_object(c.type_a, c.dim, c.data_a, [&]( const auto& a )
        {
            return with_object(c.type_b, c.dim, c.data_b, [&]( const auto& b )
            {
                using A = std::decay_t<decltype(a)>;
                using B = std::decay_t<decltype(b)>;
                if constexpr ( !detail::is_distance_pair<A, B>::value )
                {
                    return 0; // two halfspaces: not generated
                }
                else
                {
                CAPTURE(std::string(kTypeNames[c.type_a]) + "-" + kTypeNames[c.type_b]);
                CAPTURE(c.dim);
                CAPTURE(c.distance);
                const DistanceResult r = closest_points(a, b);
                CAPTURE(r.distance);
                CAPTURE(r.bound);
                const double s   = 1.0 + pair_scale(a, b);
                const double tol = 1e-7 * s; // the reference solver's accuracy

                // The reference lies in the certified bracket.
                CHECK(r.bound <= r.distance);
                CHECK(r.bound <= c.distance + tol);
                CHECK(c.distance <= r.distance + tol);
                // The bracket is tight.
                CHECK(r.distance - r.bound <= 1e-9 * s);
                // The points lie in their objects and realize the distance.
                CHECK(distance_to(r.a_point, a) <= 1e-9 * s);
                CHECK(distance_to(r.b_point, b) <= 1e-9 * s);
                if ( r.distance > 0.0 )
                {
                    CHECK((r.a_point - r.b_point).norm() == doctest::Approx(r.distance).epsilon(1e-12));
                }
                else
                {
                    CHECK((r.a_point - r.b_point).norm() <= 1e-9 * s);
                }
                // Exactly 0 when the objects intersect, positive otherwise.
                if constexpr ( detail::is_shape_pair<A, B>::value )
                {
                    CHECK((r.distance == 0.0) == intersects(a, b));
                }
                // Symmetric.
                const DistanceResult rs = closest_points(b, a);
                CHECK(rs.distance == doctest::Approx(r.distance).epsilon(1e-9).scale(s));
                ++checked;
                return 0;
                }
            });
        });
    }
    CHECK(checked == static_cast<int>(distance_reference_cases().size()));
}

TEST_CASE("closest distances at exact tangency are 0, and just apart are positive")
{
    // Powers of two: every tangency below is exact in floating point.
    const Ellipsoid E{Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(4.0, 1.0).asDiagonal()}; // semi-axes 2, 1
    const Ball      B{Eigen::Vector2d(3.0, 0.0), 1.0};
    const AABB      X{Eigen::Vector2d(2.0, -0.5), Eigen::Vector2d(3.0, 0.5)};
    const Segment   S{Eigen::Vector2d(-1.0, 1.0), Eigen::Vector2d(1.0, 1.0)};
    CHECK(closest_distance(E, B) == 0.0);
    CHECK(closest_distance(E, X) == 0.0);
    CHECK(closest_distance(E, S) == 0.0);

    const double gap = std::ldexp(1.0, -20);
    const Ball      B2{Eigen::Vector2d(3.0 + gap, 0.0), 1.0};
    const AABB      X2{Eigen::Vector2d(2.0 + gap, -0.5), Eigen::Vector2d(3.0, 0.5)};
    const Segment   S2{Eigen::Vector2d(-1.0, 1.0 + gap), Eigen::Vector2d(1.0, 1.0 + gap)};
    CHECK(closest_distance(E, B2) == doctest::Approx(gap).epsilon(1e-6));
    CHECK(closest_distance(E, X2) == doctest::Approx(gap).epsilon(1e-6));
    CHECK(closest_distance(E, S2) == doctest::Approx(gap).epsilon(1e-6));
}

TEST_CASE("closest distances are relative-accurate far from the origin and at tiny scales")
{
    std::mt19937 gen(11);
    std::normal_distribution<double> N(0.0, 1.0);
    for ( double unit : {1e-6, 1.0, 1e6} )
    {
        for ( double offset : {0.0, 1e3} )
        {
            const Eigen::Vector3d shift = Eigen::Vector3d::Constant(offset * unit);
            Eigen::Matrix3d A;
            for ( int i = 0; i < 9; ++i )
            {
                A(i) = N(gen);
            }
            const Ellipsoid E{shift, unit * unit * (A * A.transpose() + 0.1 * Eigen::Matrix3d::Identity())};
            Eigen::MatrixXd V(3, 4);
            V << 4, 5, 4, 4,  0, 0, 1, 0,  0, 0, 0, 1;
            const Simplex S{(unit * V).colwise() + shift};
            const DistanceResult r = closest_points(E, S);
            CAPTURE(unit);
            CAPTURE(offset);
            CHECK(r.distance > 0.0);
            CHECK(r.distance - r.bound <= 1e-9 * (1.0 + offset) * unit * 10.0);
            // Same answer as the unit-scale problem, scaled.
            const Ellipsoid E1{Eigen::Vector3d::Zero(), A * A.transpose() + 0.1 * Eigen::Matrix3d::Identity()};
            const Simplex S1{V};
            CHECK(r.distance / unit == doctest::Approx(closest_distance(E1, S1)).epsilon(1e-6));
        }
    }
}

TEST_CASE("non-unique closest pairs: parallel faces give the unique separation vector")
{
    const AABB A{Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(1.0, 1.0)};
    const AABB B{Eigen::Vector2d(1.5, 0.25), Eigen::Vector2d(2.5, 0.75)};
    Eigen::MatrixXd V(2, 3);
    V << 1.5, 1.5, 3.0,  0.25, 0.75, 0.5;
    const Simplex T{V};
    for ( const DistanceResult& r : {closest_points(A, B), closest_points(A, T)} )
    {
        CHECK(r.distance == doctest::Approx(0.5));
        CHECK((r.b_point - r.a_point - Eigen::Vector2d(0.5, 0.0)).norm() <= 1e-12);
        CHECK(r.a_point(0) == doctest::Approx(1.0));
        CHECK(r.a_point(1) >= 0.25 - 1e-12);
        CHECK(r.a_point(1) <= 0.75 + 1e-12);
    }
}

TEST_CASE("polished witness points are mutual projections (independent optimality check)")
{
    // At a closest pair (x, y) of disjoint convex sets, y is the closest point of B
    // to x and x the closest point of A to y. Point-to-object projections are
    // closed forms (or a 1D Newton solve), independent of GJK and the polish.
    std::mt19937 gen(12);
    std::normal_distribution<double> N(0.0, 1.0);
    auto random_ellipsoid = [&]( int d, double spread )
    {
        Eigen::MatrixXd A(d, d);
        for ( int i = 0; i < d * d; ++i )
        {
            A(i) = N(gen);
        }
        Eigen::VectorXd mu(d);
        for ( int i = 0; i < d; ++i )
        {
            mu(i) = spread * N(gen);
        }
        return Ellipsoid{mu, A * A.transpose() + 0.01 * Eigen::MatrixXd::Identity(d, d)};
    };
    auto check = [&]( const auto& a, const auto& b )
    {
        DistanceOptions raw;
        raw.polish = false;
        const DistanceResult r = closest_points(a, b);
        const DistanceResult u = closest_points(a, b, raw);
        if ( r.distance == 0.0 )
        {
            return;
        }
        const double s = 1.0 + pair_scale(a, b);
        CHECK(r.distance <= u.distance + 1e-14 * s);  // polishing never loses accuracy
        CHECK(r.distance - r.bound <= 1e-12 * s);
        const DistanceResult pa = closest_points(Point{r.b_point}, a); // projection of y onto A
        const DistanceResult pb = closest_points(Point{r.a_point}, b); // projection of x onto B
        CHECK((pa.b_point - r.a_point).norm() <= 1e-10 * s);
        CHECK((pb.b_point - r.b_point).norm() <= 1e-10 * s);
    };
    for ( int d : {2, 3, 4} )
    {
        for ( int rep = 0; rep < 30; ++rep )
        {
            const Ellipsoid E = random_ellipsoid(d, 0.0);
            const Ellipsoid F = random_ellipsoid(d, 5.0);
            Eigen::MatrixXd V(d, d + 1);
            for ( int i = 0; i < V.size(); ++i )
            {
                V(i) = N(gen) + 4.0;
            }
            Eigen::VectorXd lo(d), w(d);
            for ( int i = 0; i < d; ++i )
            {
                lo(i) = 3.0 * N(gen);
                w(i)  = 0.2 + std::abs(N(gen));
            }
            check(E, F);
            check(E, Simplex{V});
            check(Simplex{V}, E);
            check(E, AABB{lo, lo + w});
            check(E, Segment{V.col(0), V.col(1)});
        }
    }
}

namespace {

// Points of each object: vertices, corners, and dense boundary samples of curved objects.
std::vector<Eigen::VectorXd> samples( const Point& P, std::mt19937& ) { return {P.x}; }
std::vector<Eigen::VectorXd> samples( const Segment& S, std::mt19937& ) { return {S.a, S.b}; }
std::vector<Eigen::VectorXd> samples( const Simplex& S, std::mt19937& )
{
    std::vector<Eigen::VectorXd> out;
    for ( int k = 0; k < S.V.cols(); ++k )
    {
        out.push_back(S.V.col(k));
    }
    return out;
}
std::vector<Eigen::VectorXd> samples( const AABB& B, std::mt19937& )
{
    const int d = static_cast<int>(B.lo.size());
    std::vector<Eigen::VectorXd> out;
    for ( int mask = 0; mask < (1 << d); ++mask )
    {
        Eigen::VectorXd x(d);
        for ( int k = 0; k < d; ++k )
        {
            x(k) = (mask & (1 << k)) ? B.hi(k) : B.lo(k);
        }
        out.push_back(x);
    }
    return out;
}
std::vector<Eigen::VectorXd> sphere_samples( int d, std::mt19937& gen )
{
    std::normal_distribution<double> N(0.0, 1.0);
    std::vector<Eigen::VectorXd> out;
    for ( int k = 0; k < 4000; ++k )
    {
        Eigen::VectorXd u(d);
        for ( int i = 0; i < d; ++i )
        {
            u(i) = N(gen);
        }
        out.push_back(u / u.norm());
    }
    return out;
}
std::vector<Eigen::VectorXd> samples( const Ball& B, std::mt19937& gen )
{
    std::vector<Eigen::VectorXd> out = sphere_samples(static_cast<int>(B.center.size()), gen);
    for ( Eigen::VectorXd& u : out )
    {
        u = B.center + B.radius * u;
    }
    return out;
}
std::vector<Eigen::VectorXd> samples( const Ellipsoid& E, std::mt19937& gen )
{
    const Eigen::MatrixXd L = Eigen::LLT<Eigen::MatrixXd>(E.Sigma).matrixL();
    std::vector<Eigen::VectorXd> out = sphere_samples(static_cast<int>(E.mu.size()), gen);
    for ( Eigen::VectorXd& u : out )
    {
        u = E.mu + L * u;
    }
    return out;
}

} // end anonymous namespace

TEST_CASE("farthest_points: certified, attained, and never beaten by samples")
{
    std::mt19937 gen(13);
    int checked = 0;
    for ( const DistanceReferenceCase& c : distance_reference_cases() )
    {
        if ( c.dim > 3 )
        {
            continue; // sampling is only dense enough in 2D and 3D
        }
        with_object(c.type_a, c.dim, c.data_a, [&]( const auto& a )
        {
            return with_object(c.type_b, c.dim, c.data_b, [&]( const auto& b )
            {
                using A = std::decay_t<decltype(a)>;
                using B = std::decay_t<decltype(b)>;
                if constexpr ( !detail::is_farthest_pair<A, B>::value )
                {
                    return 0;
                }
                else
                {
                    CAPTURE(std::string(kTypeNames[c.type_a]) + "-" + kTypeNames[c.type_b]);
                    const DistanceResult r = farthest_points(a, b);
                    const double s = 1.0 + pair_scale(a, b);
                    CHECK(r.bound >= r.distance);
                    CHECK(r.bound - r.distance <= 1e-12 * s);
                    CHECK((r.a_point - r.b_point).norm() == doctest::Approx(r.distance).epsilon(1e-14));
                    CHECK(distance_to(r.a_point, a) <= 1e-12 * s);
                    CHECK(distance_to(r.b_point, b) <= 1e-12 * s);
                    double sampled = 0.0;
                    const std::vector<Eigen::VectorXd> sa = samples(a, gen), sb = samples(b, gen);
                    for ( const Eigen::VectorXd& x : sa )
                    {
                        for ( const Eigen::VectorXd& y : sb )
                        {
                            sampled = std::max(sampled, (x - y).norm());
                        }
                        if ( sb.size() > 100 && sa.size() > 100 )
                        {
                            break; // ball-ball style pairs: enough with one side sampled per point
                        }
                    }
                    CHECK(sampled <= r.distance * (1.0 + 1e-12) + 1e-12 * s);
                    // Polytope-polytope pairs are exact: the sampled vertices attain it.
                    if ( sa.size() <= 16 && sb.size() <= 16 )
                    {
                        CHECK(sampled == doctest::Approx(r.distance).epsilon(1e-14));
                    }
                    CHECK(farthest_points(b, a).distance == doctest::Approx(r.distance).epsilon(1e-12));
                    ++checked;
                    return 0;
                }
            });
        });
    }
    CHECK(checked > 100);
}

TEST_CASE("farthest point from a point to an ellipsoid is a critical point (normal alignment)")
{
    std::mt19937 gen(14);
    std::normal_distribution<double> N(0.0, 1.0);
    for ( int rep = 0; rep < 200; ++rep )
    {
        const int d = 2 + rep % 3;
        Eigen::MatrixXd A(d, d);
        Eigen::VectorXd mu(d), p(d);
        for ( int i = 0; i < d * d; ++i )
        {
            A(i) = N(gen);
        }
        for ( int i = 0; i < d; ++i )
        {
            mu(i) = N(gen);
            p(i)  = 3.0 * N(gen);
        }
        const Ellipsoid E{mu, A * A.transpose() + 0.01 * Eigen::MatrixXd::Identity(d, d)};
        const DistanceResult r = farthest_points(Point{p}, E);
        const Eigen::VectorXd x = r.b_point;
        const Eigen::VectorXd normal = E.Sigma.ldlt().solve(x - mu);
        const Eigen::VectorXd dir = (x - p) / (x - p).norm();
        CHECK(std::abs(dir.dot(normal / normal.norm())) == doctest::Approx(1.0).epsilon(1e-12));
        CHECK((x - mu).dot(E.Sigma.ldlt().solve(x - mu)) == doctest::Approx(1.0).epsilon(1e-12));
    }
}

TEST_CASE("unsupported farthest pairs are excluded at compile time")
{
    static_assert(!detail::is_farthest_pair<AABB, Ellipsoid>::value, "");
    static_assert(!detail::is_farthest_pair<Ellipsoid, AABB>::value, "");
    static_assert(!detail::is_farthest_pair<Ellipsoid, Ellipsoid>::value, "");
    static_assert(!detail::is_farthest_pair<Halfspace, Point>::value, "");
    static_assert(detail::is_farthest_pair<Ellipsoid, Simplex>::value, "");
    static_assert(detail::is_farthest_pair<AABB, Ball>::value, "");
    static_assert(!detail::is_distance_pair<Halfspace, Halfspace>::value, "");
    static_assert(detail::is_distance_pair<Segment, Segment>::value, "");
    CHECK(true);
}
