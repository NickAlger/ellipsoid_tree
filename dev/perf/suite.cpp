// One tree type per binary (FAMILY, LEAF); runs the whole benchmark suite on
// one built tree and prints one line per measurement:
//   op=<name> family=<F> leaf=<L> d=<d> N=<n> value=<v> unit=<u> [extra]
// Usage: s_<F>_<L> d N M [threads=1] [reps=3]
//   M: number of queries per query kind; the pair benchmarks build a second
//      tree of M objects of each kind (sized like queries) and report the
//      time per object of that tree, so pairs_<kind> is the dual-tree
//      counterpart of collide_<kind>.
//   reps: every timing is the minimum over at least this many runs (and
//      over as many as fit in 50 ms, for very short ones). The minimum
//      filters out interference from other work on the machine.
// Environment: ET_LEAF_SIZE=B sets BuildOptions::leaf_size (in versions
// that have it) for every tree built; the output lines then carry B=<B>.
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

// Sets opts.leaf_size where BuildOptions has it; a no-op for older versions.
template <class O> static auto set_leaf_size(O& o, int b, int) -> decltype(o.leaf_size = b, void()) { o.leaf_size = b; }
template <class O> static void set_leaf_size(O&, int, long) {}
static std::string g_tag;

static size_t heap_bytes() { struct mallinfo2 m = mallinfo2(); return m.uordblks + m.hblkhd; }
static int g_d, g_N, g_reps = 3;
static void emit(const char* op, double v, const char* unit, const std::string& extra = "") {
    std::printf("op=%s family=%s leaf=%s d=%d N=%d value=%.6g unit=%s%s%s%s\n", op, STR(FAMILY), STR(LEAF), g_d, g_N,
                v, unit, g_tag.c_str(), extra.empty() ? "" : " ", extra.c_str());
    std::fflush(stdout);
}

// Minimum time of fn() over at least g_reps runs, and over as many runs as
// fit in 50 ms of total time.
template <class Fn>
static double best_time(Fn&& fn) {
    double best = 1e300, total = 0.0;
    for (int r = 0; r < g_reps || (total < 0.05 && r < 1000); ++r) {
        Timer t; fn(); const double s = t.s();
        best = std::min(best, s); total += s;
    }
    return best;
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
    size_t hits = 0;
    const double s = best_time([&] { auto r = T.collisions_batch(Q_, threads); hits = 0; for (auto& v : r) hits += v.size(); });
    std::string op = std::string("collide_") + kind_name<Q>();
    emit(op.c_str(), 1e6 * s / M, "us/query", "hits=" + std::to_string(double(hits) / M));
}

template <class L2>
void pairs_with(const Tree& T, int M, const BuildOptions& bo, int threads) {
    using T2 = ObjectTree<L2, FAMILY>;
    T2 B(make_queries<L2>(g_d, M, g_N, 23), bo);
    size_t np = 0;
    const double s = best_time([&] { np = collision_pairs(T, B, threads).size(); });
    std::string op = std::string("pairs_") + kind_name<L2>();
    emit(op.c_str(), 1e6 * s / M, "us/object", "pairs=" + std::to_string(double(np) / M));
}

int main(int argc, char** argv) {
    g_d = std::atoi(argv[1]); int N = std::atoi(argv[2]); int M = std::atoi(argv[3]);
    int threads = argc > 4 ? std::atoi(argv[4]) : 1;
    g_reps = argc > 5 ? std::atoi(argv[5]) : 3;
    BuildOptions bo; bo.num_threads = threads;
    if (const char* ls = std::getenv("ET_LEAF_SIZE")) {
        set_leaf_size(bo, std::atoi(ls), 0);
        g_tag = std::string(" B=") + ls;
    }
    DistanceOptions dop; dop.num_threads = threads;

    const size_t h_before = heap_bytes(); // the tree frees its input, so measure from before it
    auto leaves = make_leaves<LEAF>(g_d, N, 1);
    g_N = int(leaves.size());
    double tbuild = 1e300;
    for (int r = 0; r + 1 < g_reps; ++r) { // extra builds for the minimum
        auto copy = leaves;
        Timer tb; Tree Tr(std::move(copy), bo); tbuild = std::min(tbuild, tb.s());
    }
    Timer tb; Tree T(std::move(leaves), bo); tbuild = std::min(tbuild, tb.s());
    decltype(leaves)().swap(leaves);
    emit("build", tbuild, "s");
    emit("memory", (double(heap_bytes()) - double(h_before)) / g_N, "B/object");

    collisions_with<Point>(T, M, threads);
    collisions_with<AABB>(T, M, threads);
    collisions_with<Ball>(T, M, threads);
    collisions_with<Ellipsoid>(T, M, threads);
    collisions_with<Simplex>(T, M, threads);

    {   size_t np = 0;
        const double s = best_time([&] { np = T.self_collision_pairs(threads).size(); });
        emit("self_pairs", s, "s", "pairs=" + std::to_string(np)); }
    pairs_with<Point>(T, M, bo, threads);
    pairs_with<AABB>(T, M, bo, threads);
    pairs_with<Ball>(T, M, bo, threads);
    pairs_with<Ellipsoid>(T, M, bo, threads);
    pairs_with<Simplex>(T, M, bo, threads);

    {   Eigen::MatrixXd X = uniform_points(g_d, M, 7);
        const double s = best_time([&] { auto r = T.point_closest_batch(X, dop); });
        emit("closest_point", 1e6 * s / M, "us/query"); }
    {   auto Q_ = make_queries<Ellipsoid>(g_d, M / 4, g_N, 13);
        const double s = best_time([&] { auto r = T.closest_batch(Q_, dop); });
        emit("closest_ellipsoid", 1e6 * s / (M / 4), "us/query"); }
    {   Eigen::MatrixXd X = uniform_points(g_d, M / 4, 17); const int k = 10;
        std::vector<std::vector<ObjectDistance>> r(M / 4);
        const double s = best_time([&] {
            detail::parallel_for(0, M / 4, [&](std::ptrdiff_t a, std::ptrdiff_t b) {
                for (auto i = a; i < b; ++i) r[i] = T.closest_k(Eigen::VectorXd(X.col(i)), k, dop); }, threads); });
        emit("knn10", 1e6 * s / (M / 4), "us/query"); }
    {   Tree B(make_leaves<LEAF>(g_d, g_N, 29), bo);
        const double s = best_time([&] { auto r = closest_pair(T, B, dop); });
        emit("closest_pair", 1e6 * s, "us"); }
}
