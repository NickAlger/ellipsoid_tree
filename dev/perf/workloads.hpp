#pragma once
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
#include <algorithm>
#include <numeric>
#include "ellipsoid_tree/ellipsoid_tree.hpp"
using namespace ellipsoid_tree;

struct Timer {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    double s() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
};

inline double spacing(int N, int d) { return std::pow(double(N), -1.0 / d); }

inline Eigen::MatrixXd random_rotation(int d, std::mt19937& g) {
    std::normal_distribution<double> n01;
    Eigen::MatrixXd A(d, d);
    for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j) A(i, j) = n01(g);
    Eigen::HouseholderQR<Eigen::MatrixXd> qr(A);
    return qr.householderQ();
}

inline Eigen::MatrixXd uniform_points(int d, int N, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<double> u(0, 1);
    Eigen::MatrixXd X(d, N);
    for (int j = 0; j < N; ++j) for (int i = 0; i < d; ++i) X(i, j) = u(g);
    return X;
}

// Ellipsoids with centers uniform in [0,1]^d, random orientation, semi-axes
// scale * h * U[0.4, 1.6] (aspect up to 4), h = N^{-1/d}: O(1) overlaps each.
inline std::vector<Ellipsoid> random_ellipsoids(int d, int N, unsigned seed, double scale = 1.0) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<double> u(0, 1), ax(0.4, 1.6);
    const double h = spacing(N, d) * scale;
    std::vector<Ellipsoid> out; out.reserve(N);
    for (int j = 0; j < N; ++j) {
        Eigen::VectorXd mu(d); for (int i = 0; i < d; ++i) mu(i) = u(g);
        Eigen::MatrixXd R = random_rotation(d, g);
        Eigen::VectorXd s(d); for (int i = 0; i < d; ++i) { double a = h * ax(g); s(i) = a * a; }
        out.push_back(Ellipsoid{mu, R * s.asDiagonal() * R.transpose()});
    }
    return out;
}

inline std::vector<Ball> random_balls(int d, int N, unsigned seed, double scale = 1.0) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<double> u(0, 1), ax(0.4, 1.6);
    const double h = spacing(N, d) * scale;
    std::vector<Ball> out; out.reserve(N);
    for (int j = 0; j < N; ++j) {
        Eigen::VectorXd c(d); for (int i = 0; i < d; ++i) c(i) = u(g);
        out.push_back(Ball{c, h * ax(g)});
    }
    return out;
}

inline std::vector<Point> random_point_objs(int d, int N, unsigned seed) {
    Eigen::MatrixXd X = uniform_points(d, N, seed);
    std::vector<Point> out; out.reserve(N);
    for (int j = 0; j < N; ++j) out.push_back(Point{X.col(j)});
    return out;
}

// Kuhn triangulation of a jittered m^d grid on [0,1]^d: about N d-simplices.
inline std::vector<Simplex> kuhn_mesh(int d, int N, unsigned seed) {
    int fact = 1; for (int k = 2; k <= d; ++k) fact *= k;
    int m = std::max(1, int(std::round(std::pow(double(N) / fact, 1.0 / d))));
    std::mt19937 g(seed);
    std::uniform_real_distribution<double> u(-0.2, 0.2);
    int nv = 1; for (int k = 0; k < d; ++k) nv *= (m + 1);
    Eigen::MatrixXd V(d, nv);
    for (int v = 0; v < nv; ++v) {
        int r = v;
        for (int k = 0; k < d; ++k) {
            int ik = r % (m + 1); r /= (m + 1);
            double j = (ik > 0 && ik < m) ? u(g) : 0.0;
            V(k, v) = (ik + j) / m;
        }
    }
    std::vector<int> perm(d); std::iota(perm.begin(), perm.end(), 0);
    std::vector<std::vector<int>> perms;
    do { perms.push_back(perm); } while (std::next_permutation(perm.begin(), perm.end()));
    int ncell = 1; for (int k = 0; k < d; ++k) ncell *= m;
    std::vector<Simplex> out; out.reserve(size_t(ncell) * fact);
    for (int c = 0; c < ncell; ++c) {
        std::vector<int> base(d); int r = c;
        for (int k = 0; k < d; ++k) { base[k] = r % m; r /= m; }
        for (auto& p : perms) {
            Eigen::MatrixXd S(d, d + 1);
            std::vector<int> idx = base;
            auto vid = [&]() { int v = 0, st = 1; for (int k = 0; k < d; ++k) { v += idx[k] * st; st *= (m + 1); } return v; };
            S.col(0) = V.col(vid());
            for (int k = 0; k < d; ++k) { idx[p[k]] += 1; S.col(k + 1) = V.col(vid()); }
            out.push_back(Simplex{S});
        }
    }
    return out;
}

// Boxes: centers uniform, half-widths scale * h * U[0.4, 1.6] per axis.
inline std::vector<AABB> random_boxes(int d, int N, unsigned seed, double scale = 1.0) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<double> u(0, 1), ax(0.4, 1.6);
    const double h = spacing(N, d) * scale;
    std::vector<AABB> out; out.reserve(N);
    for (int j = 0; j < N; ++j) {
        Eigen::VectorXd c(d), w(d);
        for (int i = 0; i < d; ++i) { c(i) = u(g); w(i) = h * ax(g); }
        out.push_back(AABB{c - w, c + w});
    }
    return out;
}

// Free-standing simplices (queries): d+1 vertices within scale * h of a uniform center.
inline std::vector<Simplex> random_simplices(int d, int N, unsigned seed, double scale = 1.0) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<double> u(0, 1), v(-1.6, 1.6);
    const double h = spacing(N, d) * scale;
    std::vector<Simplex> out; out.reserve(N);
    for (int j = 0; j < N; ++j) {
        Eigen::VectorXd c(d); for (int i = 0; i < d; ++i) c(i) = u(g);
        Eigen::MatrixXd V(d, d + 1);
        for (int k = 0; k <= d; ++k) for (int i = 0; i < d; ++i) V(i, k) = c(i) + h * v(g);
        out.push_back(Simplex{V});
    }
    return out;
}

// Queries of each kind, sized like leaves of a tree of N objects (M queries).
template <class Q> std::vector<Q> make_queries(int d, int M, int N, unsigned seed);
template <> inline std::vector<Point> make_queries<Point>(int d, int M, int, unsigned s) { return random_point_objs(d, M, s); }
template <> inline std::vector<AABB> make_queries<AABB>(int d, int M, int N, unsigned s) { return random_boxes(d, M, s, std::pow(double(M) / N, 1.0 / d)); }
template <> inline std::vector<Ball> make_queries<Ball>(int d, int M, int N, unsigned s) { return random_balls(d, M, s, std::pow(double(M) / N, 1.0 / d)); }
template <> inline std::vector<Ellipsoid> make_queries<Ellipsoid>(int d, int M, int N, unsigned s) { return random_ellipsoids(d, M, s, std::pow(double(M) / N, 1.0 / d)); }
template <> inline std::vector<Simplex> make_queries<Simplex>(int d, int M, int N, unsigned s) { return random_simplices(d, M, s, std::pow(double(M) / N, 1.0 / d)); }

template <class Leaf> std::vector<Leaf> make_leaves(int d, int N, unsigned seed);
template <> inline std::vector<AABB> make_leaves<AABB>(int d, int N, unsigned s) { return random_boxes(d, N, s); }
template <> inline std::vector<Ellipsoid> make_leaves<Ellipsoid>(int d, int N, unsigned s) { return random_ellipsoids(d, N, s); }
template <> inline std::vector<Ball> make_leaves<Ball>(int d, int N, unsigned s) { return random_balls(d, N, s); }
template <> inline std::vector<Point> make_leaves<Point>(int d, int N, unsigned s) { return random_point_objs(d, N, s); }
template <> inline std::vector<Simplex> make_leaves<Simplex>(int d, int N, unsigned s) { return kuhn_mesh(d, N, s); }
