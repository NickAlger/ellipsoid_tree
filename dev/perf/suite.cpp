// One tree type per binary (FAMILY, LEAF); runs the whole benchmark suite on
// one built tree and prints one line per measurement:
//   op=<name> family=<F> leaf=<L> d=<d> N=<n> value=<v> unit=<u> [extra]
// Usage: s_<F>_<L> d N M [threads=1]
//   M: number of queries per query kind (pairs use a second tree of N objects).
#include "workloads.hpp"
#include <malloc.h>
#ifndef FAMILY
#define FAMILY AABB
#endif
#ifndef LEAF
#define LEAF Ellipsoid
#endif
#define STR2(x) #x
#define STR(x) STR2(x)
using Tree = ObjectTree<LEAF, FAMILY>;

static size_t heap_bytes() { struct mallinfo2 m = mallinfo2(); return m.uordblks + m.hblkhd; }
static int g_d, g_N;
static void emit(const char* op, double v, const char* unit, const std::string& extra = "") {
    std::printf("op=%s family=%s leaf=%s d=%d N=%d value=%.6g unit=%s%s%s\n", op, STR(FAMILY), STR(LEAF), g_d, g_N,
                v, unit, extra.empty() ? "" : " ", extra.c_str());
    std::fflush(stdout);
}

template <class Q> const char* kind_name();
template <> const char* kind_name<Point>() { return "point"; }
template <> const char* kind_name<AABB>() { return "box"; }
template <> const char* kind_name<Ball>() { return "ball"; }
template <> const char* kind_name<Ellipsoid>() { return "ellipsoid"; }
template <> const char* kind_name<Simplex>() { return "simplex"; }

template <class Q>
void collisions_with(const Tree& T, int M, int threads) {
    auto Q_ = make_queries<Q>(g_d, M, g_N, 11);
    Timer t; auto r = T.collisions_batch(Q_, threads); double s = t.s();
    size_t hits = 0; for (auto& v : r) hits += v.size();
    std::string op = std::string("collide_") + kind_name<Q>();
    emit(op.c_str(), 1e6 * s / M, "us/query", "hits=" + std::to_string(double(hits) / M));
}

template <class L2>
void pairs_with(const Tree& T, const BuildOptions& bo, int threads) {
    using T2 = ObjectTree<L2, FAMILY>;
    T2 B(make_leaves<L2>(g_d, g_N, 23), bo);
    Timer t; auto r = collision_pairs(T, B, threads); double s = t.s();
    std::string op = std::string("pairs_") + kind_name<L2>();
    emit(op.c_str(), s, "s", "pairs=" + std::to_string(r.size()));
}

int main(int argc, char** argv) {
    g_d = std::atoi(argv[1]); int N = std::atoi(argv[2]); int M = std::atoi(argv[3]);
    int threads = argc > 4 ? std::atoi(argv[4]) : 1;
    BuildOptions bo; bo.num_threads = threads;
    DistanceOptions dop; dop.num_threads = threads;

    auto leaves = make_leaves<LEAF>(g_d, N, 1);
    g_N = int(leaves.size());
    size_t h0 = heap_bytes();
    Timer tb; Tree T(std::move(leaves), bo); double tbuild = tb.s();
    decltype(leaves)().swap(leaves);
    emit("build", tbuild, "s");
    emit("memory", double(heap_bytes() - h0) / g_N, "B/object");

    collisions_with<Point>(T, M, threads);
    collisions_with<AABB>(T, M, threads);
    collisions_with<Ball>(T, M, threads);
    collisions_with<Ellipsoid>(T, M, threads);
    collisions_with<Simplex>(T, M, threads);

    { Timer t; auto r = T.self_collision_pairs(threads); emit("self_pairs", t.s(), "s", "pairs=" + std::to_string(r.size())); }
    pairs_with<Point>(T, bo, threads);
    pairs_with<AABB>(T, bo, threads);
    pairs_with<Ball>(T, bo, threads);
    pairs_with<Ellipsoid>(T, bo, threads);
    pairs_with<Simplex>(T, bo, threads);

    {   Eigen::MatrixXd X = uniform_points(g_d, M, 7);
        Timer t; auto r = T.point_closest_batch(X, dop); emit("closest_point", 1e6 * t.s() / M, "us/query"); }
    {   auto Q_ = make_queries<Ellipsoid>(g_d, M / 4, g_N, 13);
        Timer t; auto r = T.closest_batch(Q_, dop); emit("closest_ellipsoid", 1e6 * t.s() / (M / 4), "us/query"); }
    {   Eigen::MatrixXd X = uniform_points(g_d, M / 4, 17); const int k = 10;
        std::vector<std::vector<ObjectDistance>> r(M / 4);
        Timer t;
        detail::parallel_for(0, M / 4, [&](std::ptrdiff_t a, std::ptrdiff_t b) { for (auto i = a; i < b; ++i) r[i] = T.closest_k(Eigen::VectorXd(X.col(i)), k, dop); }, threads);
        emit("knn10", 1e6 * t.s() / (M / 4), "us/query"); }
    {
        Tree B(make_leaves<LEAF>(g_d, g_N, 29), bo);
        Timer t; auto r = closest_pair(T, B, dop); emit("closest_pair", t.s(), "s"); }
}
