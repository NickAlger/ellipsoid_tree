#include "workloads.hpp"
using namespace ellipsoid_tree::detail;
template <class Tree> void run(const char* name, const Tree& T, int d, int k) {
    int M = 5000; Eigen::MatrixXd X = uniform_points(d, M, 7);
    for (auto& c : g_cnt) c = 0;
    DistanceOptions o;
    for (int i = 0; i < M; ++i) T.closest_k(Eigen::VectorXd(X.col(i)), k, o);
    std::printf("%-22s d=%d N=%d k=%d: node bounds/q %.1f  leaf evals/q %.2f  (zero-distance %.2f, rejected after full eval %.2f)\n",
        name, d, T.size(), k, g_cnt[0] / double(M), g_cnt[1] / double(M), g_cnt[2] / double(M), g_cnt[3] / double(M));
}
int main() {
    for (int d : {2, 3}) {
        int N = 100000;
        AABBTree<Simplex> TS(kuhn_mesh(d, N, 1)); run("AABB<Simplex> point", TS, d, 1);
        AABBTree<Ellipsoid> TE(random_ellipsoids(d, N, 1)); run("AABB<Ellipsoid> point", TE, d, 1);
        AABBTree<Ellipsoid> TE2(random_ellipsoids(d, N, 1, 0.3)); run("AABB<Ellipsoid,sparse>", TE2, d, 1);
        AABBTree<Point> TP(uniform_points(d, N, 1)); run("AABB<Point> point", TP, d, 10);
    }
}
