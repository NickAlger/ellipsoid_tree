#include "workloads.hpp"
#include <cstring>
#include <fstream>
#ifndef FAMILY
#define FAMILY Ellipsoid
#endif
#ifndef LEAF
#define LEAF Ellipsoid
#endif
using Tree = ObjectTree<LEAF, FAMILY>;
#define STR2(x) #x
#define STR(x) STR2(x)

static double rss_mb() {
    std::ifstream f("/proc/self/statm"); long a, b; f >> a >> b; return b * 4096.0 / 1e6;
}

template <class L> void kd_compare(const std::vector<L>&, const Eigen::MatrixXd&, int, int) {}
void kd_compare(const std::vector<Point>& leaves, const Eigen::MatrixXd& X, int k, int threads) {
    int d = X.rows(), N = leaves.size(), M = X.cols();
    Eigen::MatrixXd P(d, N); for (int i = 0; i < N; ++i) P.col(i) = leaves[i].x;
    Timer tk; KDTree kd(P); double tkb = tk.s();
    Timer tk2; auto res = kd.query(X, k, threads); double tkq = tk2.s();
    std::printf(" kd_build=%.4f kd_us_per_q=%.3f", tkb, 1e6 * tkq / M);
}
int main(int argc, char** argv) {
    std::string sc = argv[1];
    int d = std::atoi(argv[2]);
    int N = std::atoi(argv[3]);
    int M = argc > 4 ? std::atoi(argv[4]) : 0;
    int threads = argc > 5 ? std::atoi(argv[5]) : 1;
    int iters = argc > 6 ? std::atoi(argv[6]) : 20;
    int from_children = argc > 7 ? std::atoi(argv[7]) : 0;
    BuildOptions bo; bo.num_threads = threads; bo.shape_iterations = iters;
    if (from_children) bo.fit = FitMode::from_children;
    auto leaves = make_leaves<LEAF>(d, N, 1);
    N = int(leaves.size());
    double m0 = rss_mb();
    Timer tb;
    Tree T(leaves, bo);
    double tbuild = tb.s();
    double m1 = rss_mb();
    std::printf("family=%s leaf=%s d=%d N=%d sc=%s threads=%d iters=%d fc=%d build=%.4f mem_mb=%.1f",
                STR(FAMILY), STR(LEAF), d, N, sc.c_str(), threads, iters, from_children, tbuild, m1 - m0);
    DistanceOptions dop; dop.num_threads = threads;
    if (sc == "build") {
    } else if (sc == "pointloc") {
        Eigen::MatrixXd X = uniform_points(d, M, 7);
        Timer t; auto r = T.point_collisions_batch(X, threads); double tq = t.s();
        size_t hits = 0; for (auto& v : r) hits += v.size();
        std::printf(" M=%d query=%.4f us_per_q=%.3f hits_per_q=%.2f", M, tq, 1e6 * tq / M, double(hits) / M);
    } else if (sc == "firsthit") {
        Eigen::MatrixXd X = uniform_points(d, M, 7);
        Timer t; long s = 0; for (int i = 0; i < M; ++i) s += T.first_collision(Eigen::VectorXd(X.col(i))) >= 0; double tq = t.s();
        std::printf(" M=%d query=%.4f us_per_q=%.3f found=%ld", M, tq, 1e6 * tq / M, s);
    } else if (sc == "range") {
        auto Q = random_ellipsoids(d, M, 9, std::pow(double(M) / N, 1.0 / d)); // same size as leaves
        Timer t; auto r = T.collisions_batch(Q, threads); double tq = t.s();
        size_t hits = 0; for (auto& v : r) hits += v.size();
        std::printf(" M=%d query=%.4f us_per_q=%.3f hits_per_q=%.2f", M, tq, 1e6 * tq / M, double(hits) / M);
    } else if (sc == "selfpairs") {
        Timer t; auto r = T.self_collision_pairs(); double tq = t.s();
        std::printf(" query=%.4f pairs=%zu ns_per_obj=%.1f", tq, r.size(), 1e9 * tq / N);
    } else if (sc == "pairs") {
        auto L2 = make_leaves<LEAF>(d, N, 2);
        Tree T2(L2, bo);
        Timer t; auto r = collision_pairs(T, T2); double tq = t.s();
        std::printf(" query=%.4f pairs=%zu", tq, r.size());
    } else if (sc == "closest" || sc == "closest_nopolish") {
        if (sc == "closest_nopolish") dop.polish = false;
        Eigen::MatrixXd X = uniform_points(d, M, 7);
        Timer t; auto r = T.point_closest_batch(X, dop); double tq = t.s();
        double s = 0; for (auto& o : r) s += o.distance;
        std::printf(" M=%d query=%.4f us_per_q=%.3f mean_dist=%.3g", M, tq, 1e6 * tq / M, s / M);
    } else if (sc == "closest_ell") {
        auto Q = random_ellipsoids(d, M, 9, std::pow(double(M) / N, 1.0 / d));
        Timer t; auto r = T.closest_batch(Q, dop); double tq = t.s();
        std::printf(" M=%d query=%.4f us_per_q=%.3f", M, tq, 1e6 * tq / M);
    } else if (sc == "farthest") {
        Eigen::MatrixXd X = uniform_points(d, M, 7);
        Timer t; auto r = T.point_farthest_batch(X, dop); double tq = t.s();
        std::printf(" M=%d query=%.4f us_per_q=%.3f", M, tq, 1e6 * tq / M);
    } else if (sc == "knn") {
        Eigen::MatrixXd X = uniform_points(d, M, 7);
        int k = 10;
        Timer t;
        std::vector<std::vector<ObjectDistance>> r(M);
        detail::parallel_for(0, M, [&](std::ptrdiff_t a, std::ptrdiff_t b) { for (auto i = a; i < b; ++i) r[i] = T.closest_k(Eigen::VectorXd(X.col(i)), k, dop); }, threads);
        double tq = t.s();
        kd_compare(leaves, X, k, threads);
        std::printf(" M=%d query=%.4f us_per_q=%.3f", M, tq, 1e6 * tq / M);
    } else if (sc == "selfclosest") {
        Timer t; auto r = self_closest_pair(T, dop); double tq = t.s();
        std::printf(" query=%.4f dist=%.3g", tq, r.distance);
    } else if (sc == "closestpair") {
        auto L2 = make_leaves<LEAF>(d, N, 2);
        Tree T2(L2, bo);
        Timer t; auto r = closest_pair(T, T2, dop); double tq = t.s();
        std::printf(" query=%.4f dist=%.3g", tq, r.distance);
    }
    std::printf("\n");
}
